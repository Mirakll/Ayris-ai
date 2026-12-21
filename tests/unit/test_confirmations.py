"""Confirmation policy and adapters for dangerous actions."""

from __future__ import annotations

import ctypes
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from ayris.actions.base import Action, ActionCategory, ActionMeta, ActionParams
from ayris.actions.registry import ActionRegistry, ConfirmationRequest
from ayris.actions.result import ActionResult
from ayris.core.config import FilesActionsConfig, PrivacyConfig
from ayris.core.database import Database, reset_database
from ayris.core.errors import ActionError, ActionNotConfirmed
from ayris.core.migrations import apply_migrations
from ayris.core.models import ExecutionResult
from ayris.core.repositories import Repositories
from ayris.core.request_scope import RequestLifetime, RequestScope, bind_lifetime
from ayris.security import confirmation
from ayris.security.confirmation import ConfirmationManager
from ayris.security.hello import WindowsHello
from ayris.security.pin import PinManager
from ayris.security.policy import ConfirmationMethod, ConfirmationPolicy

pytestmark = pytest.mark.unit


class MemoryStore:
    def __init__(self) -> None:
        self.value: str | None = None

    def get_password(self, _service: str, _account: str) -> str | None:
        return self.value

    def set_password(self, _service: str, _account: str, value: str) -> None:
        self.value = value

    def delete_password(self, _service: str, _account: str) -> None:
        self.value = None


class Dangerous(Action):
    meta = ActionMeta(
        name="Dangerous",
        category=ActionCategory.SYSTEM,
        title_ru="Опасное действие",
        is_dangerous=True,
    )

    def __init__(self) -> None:
        self.calls = 0

    def run(self, params: ActionParams) -> ActionResult[int]:
        self.calls += 1
        return ActionResult.done(value=self.calls)


class Ordinary(Action):
    meta = ActionMeta(name="Ordinary", category=ActionCategory.LOGIC, title_ru="Обычное действие")

    def __init__(self) -> None:
        self.calls = 0

    def run(self, params: ActionParams) -> ActionResult[int]:
        self.calls += 1
        return ActionResult.done(value=self.calls)


REQUEST = ConfirmationRequest(action="Dangerous", title_ru="Опасное действие")


def privacy(**changes: Any) -> PrivacyConfig:
    return PrivacyConfig.model_validate(changes)


@pytest.mark.parametrize(
    "force,explicit,expected",
    [
        (False, False, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_regular_window_close_reuses_consent_but_explicit_barriers_remain(
    force: bool,
    explicit: bool,
    expected: bool,
) -> None:
    prompts: list[str] = []
    manager = ConfirmationManager(
        privacy(
            confirmation_method="voice", confirmation_actions=("CloseApp",) if explicit else ()
        ),
        voice=lambda question, _timeout: prompts.append(question) or "нет",
    )
    request = ConfirmationRequest(
        action="CloseApp", title_ru="Закрыть окно", params={"force": force}
    )
    assert manager(request).confirmed is expected
    assert len(prompts) == (0 if expected else 1)


@pytest.mark.parametrize(
    "action,params",
    [("DeleteFile", {"permanent": False}), ("MoveFile", {"overwrite": False})],
)
def test_file_consent_can_be_granted_and_revoked_live(action: str, params: dict) -> None:
    config = FilesActionsConfig()
    prompts: list[str] = []
    manager = ConfirmationManager(
        privacy(confirmation_method="voice"),
        files=lambda: config,
        voice=lambda question, _timeout: prompts.append(question) or "нет",
    )
    request = ConfirmationRequest(action=action, title_ru=action, params=params)
    assert not manager(request).confirmed
    config = config.model_copy(update={"allow_safe_without_confirmation": True})
    assert manager(request).confirmed
    assert len(prompts) == 1
    config = config.model_copy(update={"allow_safe_without_confirmation": False})
    assert not manager(request).confirmed
    assert len(prompts) == 2


@pytest.mark.parametrize(
    "action,params,files,confirmation_actions",
    [
        ("DeleteFile", {"permanent": True}, {}, ()),
        ("DeleteFile", {}, {}, ()),
        ("DeleteFile", {"permanent": 0}, {}, ()),
        ("DeleteFile", {"permanent": False}, {"delete_to_trash": False}, ()),
        ("DeleteFile", {"permanent": False}, {}, ("DeleteFile",)),
        ("MoveFile", {"overwrite": True}, {}, ()),
        ("MoveFile", {}, {}, ()),
        ("MoveFile", {"overwrite": False}, {}, ("MoveFile",)),
        ("Dangerous", {}, {}, ()),
    ],
)
def test_file_consent_does_not_skip_other_confirmations(
    action: str, params: dict, files: dict, confirmation_actions: tuple[str, ...]
) -> None:
    prompts: list[str] = []
    manager = ConfirmationManager(
        privacy(confirmation_method="voice", confirmation_actions=confirmation_actions),
        files=FilesActionsConfig.model_validate({"allow_safe_without_confirmation": True, **files}),
        voice=lambda question, _timeout: prompts.append(question) or "нет",
    )
    assert not manager(ConfirmationRequest(action=action, title_ru=action, params=params)).confirmed
    assert len(prompts) == 1


def test_voice_yes_no_timeout_and_pipeline_guard() -> None:
    events: list[str] = []

    @contextmanager
    def paused() -> Iterator[None]:
        events.append("pause")
        try:
            yield
        finally:
            events.append("resume")

    manager = ConfirmationManager(
        privacy(confirmation_method="voice"), voice=lambda _q, _t: "да", pause_pipeline=paused
    )
    assert manager(REQUEST).confirmed is True
    assert events == ["pause", "resume"]

    manager = ConfirmationManager(privacy(confirmation_method="voice"), voice=lambda _q, _t: "нет")
    assert manager(REQUEST).reason == "rejected"
    manager = ConfirmationManager(privacy(confirmation_method="voice"), voice=lambda _q, _t: None)
    assert manager(REQUEST).reason == "timeout"


def test_pin_is_salted_hashed_and_limited() -> None:
    store = MemoryStore()
    sleeps: list[float] = []
    pin = PinManager(store, attempts=3, delay_sec=0.25, sleeper=sleeps.append)
    pin.set_pin("1234")
    assert store.value is not None
    assert "1234" not in store.value
    payload = json.loads(store.value)
    assert payload["salt"] and payload["hash"]
    assert pin.verify("1234") is True
    assert pin.verify("4321") is False
    attempts: list[int] = []
    assert pin.prompt(lambda number: attempts.append(number) or "0000") is False
    assert attempts == [1, 2, 3]
    assert sleeps == [0.25, 0.25]


class Value:
    def __init__(self, value: object) -> None:
        self.value = value
        self.cancelled = False

    def get(self) -> object:
        return self.value

    def cancel(self) -> None:
        self.cancelled = True


class HelloBackend:
    def __init__(self, availability: object, result: object = "verified") -> None:
        self.availability = availability
        self.result = result

    def check_availability_async(self) -> Value:
        return Value(self.availability)

    def request_verification_async(self, _message: str) -> Value:
        return Value(self.result)


class Availability(Enum):
    AVAILABLE = 0
    DEVICE_NOT_PRESENT = 1


class Verification(Enum):
    VERIFIED = 0
    CANCELED = 6


def test_windows_hello_verifies_and_unavailable_falls_back() -> None:
    hello = WindowsHello(HelloBackend(Availability.AVAILABLE, Verification.VERIFIED))
    assert hello.verify("Подтвердите").confirmed is True

    unavailable = WindowsHello(HelloBackend(Availability.DEVICE_NOT_PRESENT))
    manager = ConfirmationManager(
        privacy(confirmation_method="hello", confirmation_fallback="voice"),
        voice=lambda _q, _t: "да",
        hello=unavailable,
    )
    assert manager(REQUEST).confirmed is True


def test_policy_uses_metadata_and_package_category() -> None:
    settings = privacy(
        confirmation_method="dialog",
        confirmation_by_category={"admin": "pin", "power": "hello"},
    )
    admin = Dangerous()
    admin.meta = ActionMeta(
        name="Dangerous",
        category=ActionCategory.SYSTEM,
        title_ru="Опасное действие",
        require_admin=True,
        is_dangerous=True,
    )
    assert ConfirmationPolicy(settings).method_for(admin) is ConfirmationMethod.PIN


def test_editable_action_list_uses_the_registry_barrier() -> None:
    settings = privacy(confirmation_method="voice", confirmation_actions=("Ordinary",))
    registry = ActionRegistry(audit_enabled=lambda: False)
    registry.add(Ordinary)
    registry.set_confirmation(ConfirmationManager(settings, voice=lambda _q, _t: "нет"))
    try:
        with pytest.raises(ActionNotConfirmed):
            registry.execute("Ordinary")
        assert isinstance(registry.get("Ordinary"), Ordinary)
        assert registry.get("Ordinary").calls == 0
    finally:
        registry.shutdown()


def test_registry_end_to_end_yes_executes_and_no_is_audited(tmp_path: Any) -> None:
    db = Database.open(tmp_path / "confirmations.db")
    apply_migrations(db)
    repos = Repositories(db)
    registry = ActionRegistry(audit=repos.audit, audit_enabled=lambda: True)
    registry.add(Dangerous)
    settings = privacy(confirmation_method="voice")
    try:
        registry.set_confirmation(ConfirmationManager(settings, voice=lambda _q, _t: "да"))
        assert registry.execute("Dangerous").value == 1
        registry.set_confirmation(ConfirmationManager(settings, voice=lambda _q, _t: "нет"))
        with pytest.raises(ActionNotConfirmed):
            registry.execute("Dangerous")
        action = registry.get("Dangerous")
        assert isinstance(action, Dangerous)
        assert action.calls == 1
        entries = repos.audit.recent(10)
        assert len(entries) == 2
        assert entries[0].confirmed is False
        assert entries[0].result is ExecutionResult.CANCELLED
        assert entries[1].confirmed is True
    finally:
        registry.shutdown()
        db.close()
        reset_database()


def test_cancel_while_confirming_ignores_late_yes_and_audits_once(tmp_path: Any) -> None:
    entered, release, answered = (threading.Event() for _ in range(3))
    lifetime = RequestLifetime(RequestScope("confirmation-A", 4))
    errors: list[ActionError] = []

    def voice(_question: str, _timeout: float) -> str:
        entered.set()
        assert release.wait(5)
        answered.set()
        return "да"

    with Database.open(tmp_path / "cancel-confirm.db") as db:
        audit = Repositories(db).audit
        registry = ActionRegistry(audit=audit, audit_enabled=lambda: True)
        registry.add(Dangerous)
        registry.set_confirmation(
            ConfirmationManager(privacy(confirmation_method="voice"), voice=voice)
        )

        def execute() -> None:
            with bind_lifetime(lifetime):
                try:
                    registry.execute("Dangerous", request_id=lifetime.scope.session_id)
                except ActionError as exc:
                    errors.append(exc)

        worker = threading.Thread(target=execute)
        worker.start()
        try:
            assert entered.wait(3)
            assert lifetime.cancel()
            worker.join(3)
            assert not worker.is_alive()
            assert len(errors) == 1
            action = registry.get("Dangerous")
            assert isinstance(action, Dangerous)
            assert action.calls == 0
            release.set()
            assert answered.wait(3)
            assert action.calls == 0
            entries = audit.recent(10)
            assert len(entries) == 1
            assert entries[0].result is ExecutionResult.CANCELLED
            assert entries[0].session_id == lifetime.scope.session_id
            assert entries[0].request_generation == lifetime.scope.generation
        finally:
            release.set()
            worker.join(3)
            registry.shutdown()


def test_native_confirmation_dismisses_only_owned_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_threads: list[int] = []
    titles = {
        1: "Чужое окно",
        2: "Другой диалог",
        3: "Подтверждение Ayris",
        4: "Подтверждение Ayris",
    }
    labels = {103: "Другая операция?", 104: "Закрыть приложение?"}

    def enum_windows(owner: int, callback: Any, param: int) -> bool:
        seen_threads.append(owner)
        for hwnd in titles:
            callback(hwnd, param)
        return True

    def get_class(hwnd: int, buffer: Any, _size: int) -> int:
        buffer.value = "Application" if hwnd == 1 else "#32770"
        return len(buffer.value)

    def get_text(hwnd: int, buffer: Any, _size: int) -> int:
        buffer.value = titles.get(hwnd, labels.get(hwnd, ""))
        return len(buffer.value)

    api = SimpleNamespace(
        EnumThreadWindows=Mock(side_effect=enum_windows),
        GetWindowTextW=Mock(side_effect=get_text),
        GetClassNameW=Mock(side_effect=get_class),
        GetDlgItem=Mock(side_effect=lambda hwnd, _item: hwnd + 100),
        PostMessageW=Mock(),
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: api, raising=False)
    monkeypatch.setattr(
        ctypes, "WINFUNCTYPE", lambda *_args: lambda callback: callback, raising=False
    )
    confirmation._dismiss_confirmation_dialog(37, "Закрыть приложение?")
    assert seen_threads == [37]
    api.PostMessageW.assert_called_once_with(4, 0x0111, 7, 0)


def test_native_confirmation_cancel_rejects_late_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled, dismissed = threading.Event(), threading.Event()
    owner = threading.get_native_id()
    calls: list[tuple[int, str]] = []

    def native(*args: object) -> int:
        cancelled.set()
        assert dismissed.wait(3)
        return 6

    def dismiss(thread_id: int, question: str) -> None:
        calls.append((thread_id, question))
        dismissed.set()

    monkeypatch.setattr(confirmation.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: object(), raising=False)
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", lambda *_args: lambda _export: native, raising=False)
    monkeypatch.setattr(confirmation, "_dismiss_confirmation_dialog", dismiss)
    request = ConfirmationRequest(action="Dangerous", title_ru="Выполнить", cancel=cancelled.is_set)
    assert confirmation.windows_dialog_prompt(request, 5) is None
    assert calls and all(call == (owner, request.question_ru) for call in calls)
