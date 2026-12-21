"""Task 41: read-only, filtered and paged audit access for DevTools."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from ayris.core.audit import AuditFilter, AuditReader
from ayris.core.database import Database
from ayris.core.models import AuditEntry, ExecutionResult, utc_now
from ayris.core.repositories import AuditRepository
from ayris.utils.logger import SECRET_PLACEHOLDER, forget_secret, guard_secret

pytestmark = pytest.mark.unit


def test_filtered_pages_and_aggregates(tmp_path: Path) -> None:
    database = Database.open(tmp_path / "audit.db")
    repository = AuditRepository(database)
    now = utc_now()
    repository.add(AuditEntry(command_name="volume.set", ts=now, result=ExecutionResult.OK))
    repository.add(
        AuditEntry(
            command_name="system.shutdown",
            ts=now - timedelta(minutes=1),
            result=ExecutionResult.DENIED,
            require_admin=True,
            elevated=True,
            confirmed=True,
        )
    )
    repository.add(AuditEntry(command_name="volume.set", ts=now - timedelta(days=30)))
    reader = AuditReader(repository)

    page = reader.page(
        AuditFilter(
            since=now - timedelta(days=1),
            command="shutdown",
            result=ExecutionResult.DENIED,
            require_admin=True,
            elevated=True,
            confirmed=True,
        ),
        page_size=1,
    )
    assert page.total == 1
    assert page.items[0].command_name == "system.shutdown"
    assert reader.top_commands(limit=1) == (("volume.set", 2),)
    database.close()


def test_repository_redacts_pattern_secrets(tmp_path: Path) -> None:
    database = Database.open(tmp_path / "audit-redaction.db")
    repository = AuditRepository(database)
    api_key = "sk-" + "abcdefghijklmnopqrstuvwxyz"
    repository.add(AuditEntry(command_name="probe", params={"note": api_key}))

    entry = repository.recent(1)[0]
    assert api_key not in str(entry.params)
    assert entry.params["note"] == "[скрыто]"
    database.close()


def test_repository_keeps_nested_file_params_when_stat_matches_luhn(tmp_path: Path) -> None:
    database = Database.open(tmp_path / "audit-file-stat.db")
    repository = AuditRepository(database)
    path = str(tmp_path / "выбранный.txt")
    # Первое 19-значное время проходит Luhn, соседнее — нет.
    matched_time = 1_770_000_000_000_000_007
    plain_time = matched_time + 1
    file_item = {
        "path": path,
        "device": 1,
        "inode": 8192,
        "mode": 33188,
        "size": 21,
        "mtime_ns": matched_time,
        "ctime_ns": plain_time,
    }
    selection = {
        "hwnd": 10,
        "pid": 100,
        "view_hwnd": 1010,
        "folder": str(tmp_path),
        "items": [file_item],
    }
    params = {"path": path, "expected_selection": selection}
    expected = {
        **params,
        "expected_selection": {
            **selection,
            "items": [{**file_item, "mtime_ns": SECRET_PLACEHOLDER}],
        },
    }
    try:
        written = repository.add(AuditEntry(command_name="FileInfo", params=params))
        row = database.query_one("SELECT params_json FROM audit WHERE id = ?", (written.id,))
        assert row is not None
        decoded = json.loads(row["params_json"])
        assert decoded == expected
        assert repository.recent(1)[0].params == expected
        assert isinstance(decoded["expected_selection"]["items"][0]["ctime_ns"], int)
        assert file_item["mtime_ns"] == matched_time
        assert params["expected_selection"] is selection
    finally:
        database.close()


def test_repository_masks_keys_strings_and_numeric_secrets_without_losing_json(
    tmp_path: Path,
) -> None:
    database = Database.open(tmp_path / "audit-json-secrets.db")
    repository = AuditRepository(database)
    secret = 'секрет "в кавычках" \\ путь'
    secret_key = "private-audit-field-ключ"
    numeric_secret = "83017265"
    guarded = (secret, secret_key, numeric_secret)
    for value in guarded:
        guard_secret(value)
    params = {
        secret_key: "значение поля",
        "nested": (
            {
                "password": f"до {secret} после",
                "api_key": "sk-" + "abcdefghijklmnopqrstuvwxyz",
                "card_number": 4_111_111_111_111_111,
                "card_text": "4111 1111 1111 1111",
                "numeric_secret": int(numeric_secret),
                "float_secret": float(numeric_secret) + 0.5,
                "values": [42, 1.25, True, False, None],
            },
        ),
        "count": 2,
    }
    expected = {
        SECRET_PLACEHOLDER: "значение поля",
        "nested": [
            {
                "password": f"до {SECRET_PLACEHOLDER} после",
                "api_key": SECRET_PLACEHOLDER,
                "card_number": SECRET_PLACEHOLDER,
                "card_text": SECRET_PLACEHOLDER,
                "numeric_secret": SECRET_PLACEHOLDER,
                "float_secret": SECRET_PLACEHOLDER,
                "values": [42, 1.25, True, False, None],
            },
        ],
        "count": 2,
    }
    try:
        written = repository.add(AuditEntry(command_name="probe", params=params))
        row = database.query_one("SELECT params_json FROM audit WHERE id = ?", (written.id,))
        assert row is not None
        decoded = json.loads(row["params_json"])
        assert decoded == expected
        assert repository.recent(1)[0].params == expected
        safe_values = decoded["nested"][0]["values"]
        assert type(safe_values[0]) is int
        assert type(safe_values[1]) is float
        assert safe_values[2] is True and safe_values[3] is False and safe_values[4] is None
        assert params["nested"][0]["numeric_secret"] == int(numeric_secret)
        assert secret_key in params
    finally:
        for value in guarded:
            forget_secret(value)
        database.close()
