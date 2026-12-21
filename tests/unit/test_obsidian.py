"""Unit tests for the Obsidian 2c interface server and bridge."""

from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from uuid import uuid4

import pytest

from ayris.core.config import ConfigManager
from ayris.core.database import Database
from ayris.core.models import HistoryEntry, utc_now
from ayris.core.pipeline_trace import PipelineTrace
from ayris.core.repositories import Repositories
from ayris.gui.obsidian.server import ObsidianServer, ensure_obsidian_server


class _MockWindow:
    def __init__(self) -> None:
        self._manager = ConfigManager()
        self._current_state = "idle"
        self._current_mode_name = "hybrid"
        self._current_profile_name = "По умолчанию"
        self._profiles = lambda: []


def _fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read().decode("utf-8"))


def _post_json(url: str, data: dict[str, Any]) -> dict[str, Any]:
    payload = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read().decode("utf-8"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows SO_REUSEADDR semantics")
def test_obsidian_does_not_share_a_listening_port(qtbot: Any) -> None:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with pytest.raises(OSError), ObsidianServer(listener.getsockname()):
            pass


def test_measurements_endpoint_exports_only_numeric_trace(qtbot: Any) -> None:
    trace = PipelineTrace("a" * 12, stt_raw="личная фраза", answer="личный ответ")
    trace.slots = {"path": "личный путь"}
    trace.finish()
    pipeline = SimpleNamespace(measurements=lambda: (trace.measurement(),))
    services = SimpleNamespace(pipeline=pipeline)
    server = ensure_obsidian_server(window=_MockWindow(), port=0)  # type: ignore[arg-type]
    with patch("ayris.gui.tabs.devtools.active_devtools_services", return_value=services):
        port = server.server_address[1]
        result = _fetch_json(f"http://127.0.0.1:{port}/api/devtools/measurements")
    assert result["schema"] == 1
    assert result["measurements"][0]["request_id"] == trace.session_id
    assert "личн" not in json.dumps(result, ensure_ascii=False)
    assert result["measurements"][0]["marks"][-1]["name"] == "request_finished"


def test_obsidian_server_endpoints(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    # Ping endpoint
    ping_res = _fetch_json(f"{base_url}/api/ping")
    assert ping_res == {"status": "ok"}

    # Status endpoint
    status_res = _fetch_json(f"{base_url}/api/status")
    assert status_res["state"] == "idle"
    assert status_res["mode"] == "hybrid"
    assert status_res["profile"] == "По умолчанию"

    # Settings endpoint
    settings_res = _fetch_json(f"{base_url}/api/settings")
    assert "general" in settings_res
    assert "voice" in settings_res
    assert "ai" in settings_res


@pytest.mark.parametrize("tag", ["1.0.0", "0.0.1", None, "offline"])
def test_obsidian_checks_real_release_result(qtbot: Any, tag: str | None) -> None:
    from ayris.gui.tabs.updates import ReleaseInfo

    server = ensure_obsidian_server(window=_MockWindow(), port=0)  # type: ignore[arg-type]
    url = f"http://127.0.0.1:{server.server_port}/api/updates/check"
    if tag == "offline":
        with (
            patch("ayris.gui.tabs.updates.check_github_release", side_effect=TimeoutError),
            pytest.raises(HTTPError) as error,
        ):
            _post_json(url, {})
        assert error.value.code == 502
        error.value.close()
        return
    release = (
        ReleaseInfo(tag, url="https://github.com/Mirakll/Ayris-ai/releases/tag/v" + tag)
        if tag
        else None
    )
    with patch("ayris.gui.tabs.updates.check_github_release", return_value=release):
        result = _post_json(url, {})
    if release is None:
        assert result["status"] == "no_releases"
    else:
        assert result["latest_version"] == tag
        assert result["has_update"] is (tag == "1.0.0")
        assert result["release_url"] == release.url


def test_obsidian_validates_unsaved_macro_without_dispatch(qtbot: Any) -> None:
    from PySide6.QtCore import Qt

    from ayris.actions.registry import ActionRegistry

    server = ensure_obsidian_server(window=_MockWindow(), port=0)  # type: ignore[arg-type]
    url = f"http://127.0.0.1:{server.server_port}/api/commands/test"
    dispatched: list[str] = []

    def slot(text: str, _key: str) -> None:
        dispatched.append(text)

    server.signals.command_requested.connect(slot, Qt.ConnectionType.DirectConnection)
    services = SimpleNamespace(repl_namespace={"registry": ActionRegistry()})
    snapshot = {
        "name": "Черновик",
        "triggers": [],
        "actions": [{"type": "Sleep", "params": {"ms": 50}}],
    }
    try:
        with patch("ayris.gui.tabs.devtools.active_devtools_services", return_value=services):
            result = _post_json(url, snapshot)
            assert result["status"] == "ok"
            snapshot["actions"][0]["type"] = "UnknownAction"
            result = _post_json(url, snapshot)
            assert result["status"] == "invalid"
            assert any(problem["path"] == "actions[0]" for problem in result["problems"])
    finally:
        server.signals.command_requested.disconnect(slot)
    assert not dispatched


def test_obsidian_saves_graph_atomically(qtbot: Any, tmp_path: Path) -> None:
    window = _MockWindow()
    server = ensure_obsidian_server(window=window, port=0)  # type: ignore[arg-type]
    url = f"http://127.0.0.1:{server.server_port}/api/commands/save"
    snapshot = {
        "id": None,
        "name": "Расписание",
        "triggers": [{"type": "timer", "payload": {"cron": "0 9 * * *"}}],
        "actions": [{"type": "Sleep", "params": {"ms": 50}}],
    }
    with Database.open(tmp_path / "commands.db") as database:
        repos = Repositories(database)
        profile = repos.profiles.create("Тестовый профиль", activate=True)
        profile_manager = SimpleNamespace(repositories=repos, active=profile)
        with patch.object(window, "_profile_manager", profile_manager, create=True):
            with pytest.raises(HTTPError) as invalid:
                _post_json(url, {**snapshot, "triggers": [{"type": "unknown"}]})
            with invalid.value:
                assert invalid.value.code == 400
            assert repos.commands.count() == 0

            cmd_id = _post_json(url, snapshot)["id"]
            assert repos.triggers.list_for_command(cmd_id)[0].payload == {"cron": "0 9 * * *"}
            with pytest.raises(HTTPError) as invalid:
                _post_json(url, {**snapshot, "id": cmd_id, "name": "Сбой", "triggers": [None]})
            with invalid.value:
                assert invalid.value.code == 400
            saved = repos.commands.get(cmd_id)
            assert saved is not None and saved.name == "Расписание"
            assert len(repos.triggers.list_for_command(cmd_id)) == 1


def test_obsidian_bridge_signals(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    signals = server.signals

    received: list[str] = []

    request_id = str(uuid4())

    def on_command(cmd: str, received_id: str) -> None:
        received.append(f"cmd:{cmd}:{received_id}")

    def on_voice() -> None:
        received.append("voice")

    def on_mode(mode: str) -> None:
        received.append(f"mode:{mode}")

    def on_profile(prof: str) -> None:
        received.append(f"profile:{prof}")

    def on_action(act: str) -> None:
        received.append(f"action:{act}")

    from PySide6.QtCore import Qt

    signals.command_requested.connect(on_command, Qt.ConnectionType.DirectConnection)
    signals.cancel_requested.connect(
        lambda: received.append("cancel"), Qt.ConnectionType.DirectConnection
    )
    signals.voice_toggled.connect(on_voice, Qt.ConnectionType.DirectConnection)
    signals.mode_requested.connect(on_mode, Qt.ConnectionType.DirectConnection)
    signals.profile_requested.connect(on_profile, Qt.ConnectionType.DirectConnection)
    signals.window_action_requested.connect(on_action, Qt.ConnectionType.DirectConnection)

    assert _post_json(f"{base_url}/api/command", {"text": "привет"}) == {"status": "ok"}
    assert _post_json(f"{base_url}/api/command", {"text": "из чата", "request_id": request_id}) == {
        "status": "ok"
    }
    assert _post_json(f"{base_url}/api/cancel", {}) == {"status": "ok"}
    assert _post_json(f"{base_url}/api/toggle-mic", {}) == {"status": "ok"}
    assert _post_json(f"{base_url}/api/set-mode", {"mode": "chat"}) == {"status": "ok"}
    assert _post_json(f"{base_url}/api/switch-profile", {"name": "Рабочий"}) == {"status": "ok"}
    assert _post_json(f"{base_url}/api/window-action", {"action": "minimize"}) == {"status": "ok"}

    qtbot.waitUntil(lambda: len(received) == 7, timeout=2000)

    assert "cmd:привет:" in received
    assert f"cmd:из чата:{request_id}" in received
    assert "cancel" in received
    assert "voice" in received
    assert "mode:chat" in received
    assert "profile:Рабочий" in received
    assert "action:minimize" in received


def test_endpoint_profiles_use_runtime_rules(qtbot: Any) -> None:
    from ayris.audio.endpointing import PROFILES

    server = ensure_obsidian_server(window=_MockWindow(), port=0)  # type: ignore[arg-type]
    result = _fetch_json(f"http://127.0.0.1:{server.server_address[1]}/api/voice/endpoint-profiles")
    assert result == {key: asdict(rules) for key, rules in PROFILES.items()}


@pytest.mark.parametrize("state", ["ready", "acceptance", "offline", "error", "missing"])
def test_barge_status_http_reads_existing_worker(qtbot: Any, tmp_path: Path, state: str) -> None:
    from ayris.audio.barge_in import capability

    manager = ConfigManager(tmp_path / "barge.toml")
    manager.load()
    saved = (tmp_path / "barge.toml").read_bytes()
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    expected = capability(
        {
            "physical_acceptance": state != "acceptance",
            "backend": "speexdsp-1.2.1",
            "driver_aec": "off",
            "state": "active",
            "sources": {"tts": {"unknown": False}, "ym": {"unknown": False}},
        },
        capture_ready=True,
        wake_ready=True,
        verifier_ready=True,
    )
    calls = []

    def call(worker: str, method: str, params: object, **kwargs: object) -> dict[str, Any]:
        calls.append((worker, method, params, kwargs))
        if state == "error":
            raise RuntimeError("worker stopped")
        return {"running": state != "offline", "barge_in": expected}

    control = (
        None if state == "missing" else SimpleNamespace(is_ready=lambda _: True, call_sync=call)
    )

    def registered_hotkey(action: str) -> SimpleNamespace | None:
        if action == "cancel" and state == "ready":
            return SimpleNamespace(label_ru="Ctrl+Esc")
        return None

    hotkeys = SimpleNamespace(registered_hotkey=registered_hotkey)
    with (
        patch("ayris.gui.widgets.active_worker_control", return_value=control),
        patch("ayris.utils.hotkey_manager.active_hotkey_manager", return_value=hotkeys),
    ):
        status = _fetch_json(
            f"http://127.0.0.1:{server.server_address[1]}/api/voice/barge-in-status"
        )
    assert status.pop("cancel_hotkey") == ("Ctrl+Esc" if state == "ready" else "")
    if state in {"ready", "acceptance"}:
        expected["message"] = expected["message"].removesuffix(" Используйте PTT.")
        assert status == expected
    assert status["available"] is (state == "ready")
    assert status["fallback"] == "ptt" and status["requires_address"] is True
    assert "PTT" not in status["message"]
    if state == "missing":
        assert calls == []
    else:
        assert calls == [("audio", "status", {}, {"timeout": 2.0, "autostart": False})]
    assert (tmp_path / "barge.toml").read_bytes() == saved


def test_endpoint_http_confirms_disk_then_runtime(qtbot: Any, tmp_path: Path) -> None:
    from ayris.audio.endpoint_runtime import endpoint_values

    manager = ConfigManager(tmp_path / "endpoint.toml")
    manager.load()
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    result = _post_json(
        f"{base}/api/update-setting",
        {"path": "voice.audio_input.endpoint_profile", "value": "dictation"},
    )
    assert result["status"] == "ok" and result["saved"]["endpoint_profile"] == "dictation"
    restored = ConfigManager(tmp_path / "endpoint.toml")
    restored.load()
    assert restored.settings.voice.audio_input.endpoint_profile == "dictation"
    assert manager.pending_restarts == frozenset()
    calls = []

    def call(worker: str, method: str, params: object, **kwargs: object) -> dict[str, Any]:
        calls.append((worker, method, params, kwargs))
        actual = asdict(manager.settings.voice.audio_input.endpoint_rules)
        return {"running": True, "actual": actual, "pending": None}

    control = SimpleNamespace(is_ready=lambda _: True, call_sync=call)
    with patch("ayris.gui.widgets.active_worker_control", return_value=control):
        status = _fetch_json(f"{base}/api/voice/endpoint-status")
        assert status["state"] == "applied"
        assert _post_json(f"{base}/api/voice/endpoint-retry", {})["state"] == "applied"
    assert calls[0][2] == {}
    assert calls[1][2] == endpoint_values(manager.settings.voice.audio_input)
    assert all(call[3]["autostart"] is False for call in calls)


@pytest.mark.parametrize("failure", ["validation", "write"])
def test_endpoint_http_rejects_failed_save(qtbot: Any, tmp_path: Path, failure: str) -> None:
    from ayris.core.errors import ConfigError

    manager = ConfigManager(tmp_path / "endpoint.toml")
    manager.load()
    previous = manager.settings
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    with (
        patch(
            "ayris.core.config.save_settings",
            side_effect=ConfigError("disk full", user_message="Нет места"),
        ),
        pytest.raises(urllib.error.HTTPError) as failure_response,
    ):
        _post_json(
            f"{base}/api/update-setting",
            {
                "path": "voice.audio_input.endpoint_profile",
                "value": "invalid" if failure == "validation" else "dictation",
            },
        )
    assert failure_response.value.code == 400
    body = json.loads(failure_response.value.read())
    assert body["status"] == "error"
    assert body["saved"]["endpoint_profile"] == previous.voice.audio_input.endpoint_profile
    assert manager.settings is previous
    assert manager.pending_restarts == frozenset()


@pytest.mark.parametrize("profile", ["command", "normal", "dictation", "custom"])
def test_worker_calibration_respects_endpoint_profile(
    qtbot: Any, tmp_path: Path, profile: str
) -> None:
    from ayris.audio.calibration import CalibrationReport, Recommendation, Verdict
    from ayris.audio.denoise import DenoiseMode

    manager = ConfigManager(tmp_path / "calibration.toml")
    manager.load()
    manager.apply(
        {"voice.audio_input.endpoint_profile": profile, "voice.audio_input.silence_ms": 1120}
    )
    window = SimpleNamespace(_manager=manager)
    server = ensure_obsidian_server(window=window, port=0)  # type: ignore[arg-type]
    report = CalibrationReport(
        verdict=Verdict.GOOD,
        recommended=Recommendation(
            gain=1.5,
            vad_threshold=0.6,
            noise_floor_db=-42.0,
            silence_ms=900,
            denoise=DenoiseMode.SPECTRAL,
        ),
    )
    with (
        patch("ayris.audio.worker_source.worker_calibration_source", return_value=lambda: object()),
        patch("ayris.audio.calibration.run_calibration", return_value=report),
    ):
        result = _post_json(f"http://127.0.0.1:{server.server_address[1]}/api/voice/calibrate", {})
    assert result["status"] == "ok"
    audio = manager.settings.voice.audio_input
    assert audio.endpoint_profile == profile
    assert audio.silence_ms == (900 if profile == "custom" else 1120)
    assert audio.gain == pytest.approx(1.5)


def test_obsidian_update_setting(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    updated: list[tuple[str, Any]] = []
    from PySide6.QtCore import Qt

    server.signals.setting_update_requested.connect(
        lambda p, v: updated.append((p, v)), Qt.ConnectionType.DirectConnection
    )

    res = _post_json(
        f"{base_url}/api/update-setting",
        {"path": "general.start_minimized", "value": True},
    )
    assert res["status"] == "ok"
    assert "pending_restarts" in res

    qtbot.waitUntil(lambda: len(updated) == 1, timeout=2000)
    assert updated[0] == ("general.start_minimized", True)


def test_stt_settings_saved_before_http_response(qtbot: Any, tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    manager = ConfigManager(config_path)
    manager.load()
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"

    for field, value in {
        "cloud_enabled": True,
        "mode": "online",
        "online_folder_id": "test-folder",
        "online_model": "general",
        "credential_ref": "test-speechkit",
    }.items():
        result = _post_json(
            f"{base}/api/update-setting", {"path": f"voice.stt.{field}", "value": value}
        )
        assert result["status"] == "ok"
        assert result["value"] == value

    restored = ConfigManager(config_path)
    restored.load()
    assert restored.settings.voice.stt == manager.settings.voice.stt
    assert restored.settings.voice.stt.active_mode == "online"
    assert _fetch_json(f"{base}/api/settings")["voice"]["stt"]["online_folder_id"] == "test-folder"


def test_llm_settings_saved_before_http_response(qtbot: Any, tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    manager = ConfigManager(config_path)
    manager.load()
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    settings = {
        "provider": "custom",
        "host": "https://llm.example/v1",
        "model": "gpt://test-folder/aliceai-llm-flash/latest",
        "credential_ref": "yandex",
    }
    for field, value in settings.items():
        response = _post_json(f"{base}/api/update-setting", {"path": f"ai.{field}", "value": value})
        assert response["status"] == "ok"
        assert response["value"] == value
        assert getattr(ConfigManager(config_path).load().ai, field) == value

    with pytest.raises(HTTPError) as failure:
        _post_json(
            f"{base}/api/update-setting",
            {"path": "ai.credential_ref", "value": "invalid name"},
        )
    assert failure.value.code == 400
    restored = ConfigManager(config_path).load()
    assert {field: getattr(restored.ai, field) for field in settings} == settings


def test_saved_cloud_connections_survive_restart(qtbot: Any, tmp_path: Path) -> None:
    from ayris.core.errors import ConfigError
    from ayris.core.secrets import SecretsStore
    from ayris.workers.registry import plan_workers

    path = tmp_path / "config.toml"
    manager = ConfigManager(path)
    manager.load()
    window = SimpleNamespace(_manager=manager)
    server = ensure_obsidian_server(window=window, port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}/api"
    vault: dict[tuple[str, str], str] = {}
    backend = Mock()
    backend.get_password.side_effect = lambda service, ref: vault.get((service, ref))
    backend.set_password.side_effect = lambda service, ref, value: vault.update(
        {(service, ref): value}
    )
    backend.delete_password.side_effect = lambda service, ref: vault.pop((service, ref))
    store = SecretsStore("test-connections", backend=backend)
    alice = "gpt://sample-folder/aliceai-llm-flash/latest"
    gemini = "gemini-flash-latest"
    gemini_host = "https://gemini.example/v1"
    alice_host = "https://ai.api.cloud.yandex.net/v1"
    store.save("gemini", "test-first-value")
    manager.apply(
        {
            "ai.provider": "gemini",
            "ai.host": gemini_host,
            "ai.credential_ref": "legacy-missing",
            "ai.model": gemini,
        }
    )

    def edit(field: str, value: str) -> dict[str, Any]:
        return _post_json(f"{base}/update-setting", {"path": f"ai.{field}", "value": value})["ai"]

    with patch("ayris.core.secrets.get_secrets", return_value=store):
        legacy = _fetch_json(f"{base}/settings")["ai"]["connection_options"]
        assert len(legacy) == 1 and legacy[0]["active"]
        assert legacy[0]["credential_ref"] == "gemini"
        state = edit("provider", "custom")
        assert state["host"] == "" and state["credential_ref"] == "custom"
        edit("host", alice_host)
        edit("model", "my-first-model")
        edit("model", alice)
        state = edit("model", alice)
        assert state["model_history"]["custom"] == [alice, "my-first-model"]
        assert [item["model"] for item in state["connection_options"]] == [gemini]
        edit("credential_ref", "yandex")
        result = _post_json(
            f"{base}/secret/save", {"use_for": "ai", "ref": "yandex", "value": "test-second-value"}
        )
        assert result["ref"] == "yandex"

        restored = ConfigManager(path)
        restored.load()
        window._manager = restored
        options = _fetch_json(f"{base}/settings")["ai"]["connection_options"]
        assert len(options) == 2
        assert [item["model"] for item in options if item["active"]] == [alice]
        notifications = []
        restored.subscribe(notifications.append)
        for name, provider, host, ref in (
            (gemini, "gemini", gemini_host, "gemini"),
            (alice, "custom", alice_host, "yandex"),
        ):
            entry = next(item for item in options if item["model"] == name)
            notifications.clear()
            _post_json(f"{base}/ai/activate-connection", {"id": entry["id"]})
            assert len(notifications) == 1
            settings = ConfigManager(path).load()
            params = next(w.spec.params for w in plan_workers(settings) if w.spec.name == "llm")
            assert [params[k] for k in ("provider", "model", "host", "credential_ref")] == [
                provider,
                name,
                host,
                ref,
            ]
        store.delete("gemini")
        unavailable = next(
            item
            for item in _fetch_json(f"{base}/settings")["ai"]["connection_options"]
            if item["model"] == gemini
        )
        assert not unavailable["available"]
        with pytest.raises(HTTPError):
            _post_json(f"{base}/ai/activate-connection", {"id": unavailable["id"]})
        assert restored.settings.ai.model == alice
        rotated = _post_json(
            f"{base}/secret/save", {"use_for": "ai", "ref": "yandex", "value": "test-third-value"}
        )
        assert rotated["ref"] != "yandex"
        assert store.get("yandex") == "test-second-value"
        assert store.get(rotated["ref"]) == "test-third-value"
        prior = restored.settings
        disk_failure = ConfigError("test write failure")
        with (
            patch("ayris.core.config.save_settings", side_effect=disk_failure),
            pytest.raises(HTTPError),
        ):
            _post_json(
                f"{base}/secret/save",
                {"use_for": "ai", "ref": "yandex", "value": "unsaved-test-value"},
            )
        assert "unsaved-test-value" not in vault.values()
        assert restored.settings is prior
        output = path.read_text(encoding="utf-8") + json.dumps(rotated)
        assert all(value not in output for value in vault.values())
        _post_json(f"{base}/secret/clear-all", {})
        assert not vault


def test_custom_model_history_survives_without_any_key(qtbot: Any, tmp_path: Path) -> None:
    from ayris.core.secrets import SecretsStore

    path = tmp_path / "config.toml"
    manager = ConfigManager(path)
    manager.load()
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}/api"
    store = Mock(spec=SecretsStore)
    store.has.return_value = False
    with patch("ayris.core.secrets.get_secrets", return_value=store):
        for field, value in (
            ("provider", "custom"),
            ("model", 'my-"custom"-model'),
            ("model", "custom"),
            ("provider", "gemini"),
            ("model", "gemini-flash-latest"),
            ("provider", "custom"),
        ):
            _post_json(f"{base}/update-setting", {"path": f"ai.{field}", "value": value})
        ai = ConfigManager(path).load().ai
        assert ai.model == "custom"
        assert ai.model_history["custom"] == ["custom", 'my-"custom"-model']
        assert ai.model_history["gemini"] == ["gemini-flash-latest"]
        assert not ai.saved_connections


def test_agent_switch_and_vad_slider_are_restored_from_disk(qtbot: Any, tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    manager = ConfigManager(config_path)
    manager.load()
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"

    for path, value in (
        ("ai.agent_mode", True),
        ("ai.agent_max_steps", 17),
        ("ai.credential_ref", "yandex"),
        ("voice.audio_input.vad_threshold", 0.73),
    ):
        response = _post_json(f"{base}/api/update-setting", {"path": path, "value": value})
        assert response["status"] == "ok"
        assert response["value"] == value

    restored = ConfigManager(config_path).load()
    assert restored.ai.agent_mode is True
    assert restored.ai.agent_max_steps == 17
    assert restored.voice.audio_input.vad_threshold == 0.73
    settings = _fetch_json(f"{base}/api/settings")
    assert settings["ai"]["agent_mode"] is True
    assert settings["ai"]["agent_max_steps"] == 17
    assert settings["voice"]["audio_input"]["vad_threshold"] == 0.73


def test_voice_output_device_is_saved_and_restored(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayris.audio.devices import RawDevice, SoundDeviceBackend

    rescans: list[None] = []
    monkeypatch.setattr(SoundDeviceBackend, "refresh", lambda _backend: rescans.append(None))
    monkeypatch.setattr(
        SoundDeviceBackend,
        "raw_devices",
        lambda _backend: (
            RawDevice(index=0, name="Microphone", host_api="WASAPI", max_input_channels=1),
            RawDevice(index=1, name="Speakers", host_api="WASAPI", max_output_channels=2),
            RawDevice(index=2, name="Headphones", host_api="WASAPI", max_output_channels=2),
        ),
    )
    config_path = tmp_path / "config.toml"
    manager = ConfigManager(config_path)
    manager.load()
    window = SimpleNamespace(_manager=manager)
    server = ensure_obsidian_server(window=window, port=0)
    base = f"http://127.0.0.1:{server.server_port}"
    devices_url = f"{base}/api/voice/devices"
    settings_url = f"{base}/api/update-setting"
    payload = _fetch_json(devices_url)
    assert [device["id"] for device in payload["devices"]] == ["input:wasapi:microphone"]
    assert [device["id"] for device in payload["output_devices"]] == [
        "output:wasapi:speakers",
        "output:wasapi:headphones",
    ]
    path = "voice.tts.output_device"
    for choice in ("output:wasapi:headphones", ""):
        saved = _post_json(settings_url, {"path": path, "value": choice})
        assert saved == {"status": "ok", "value": choice, "pending_restarts": []}
        window._manager = ConfigManager(config_path)
        assert window._manager.load().voice.tts.output_device == choice
        assert _fetch_json(devices_url)["selected_output"] == choice
        assert _fetch_json(devices_url)["selected"] == ""
    assert not rescans


def test_voice_devices_lists_live_hotplugged_bluetooth_without_rescan(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayris.audio.devices import UNSCANNED_DEVICE_INDEX, RawDevice, SoundDeviceBackend

    rescans: list[None] = []
    monkeypatch.setattr(SoundDeviceBackend, "refresh", lambda _backend: rescans.append(None))
    monkeypatch.setattr(
        SoundDeviceBackend,
        "live_raw_devices",
        lambda _backend: (
            RawDevice(
                index=0,
                name="Микрофон (fifine Microphone)",
                host_api="Windows WASAPI",
                max_input_channels=1,
            ),
            RawDevice(
                index=1,
                name="Динамики (USB Audio Device)",
                host_api="Windows WASAPI",
                max_output_channels=2,
            ),
            RawDevice(
                index=UNSCANNED_DEVICE_INDEX,
                name="Наушники (BTSP4)",
                host_api="Windows WASAPI",
                max_output_channels=2,
                host_default_output=True,
            ),
        ),
    )
    config_path = tmp_path / "config.toml"
    manager = ConfigManager(config_path)
    manager.load()
    manager.apply({"voice.audio_input.aec": "webrtc"})
    manager = ConfigManager(config_path)
    manager.load()
    window = SimpleNamespace(_manager=manager)
    server = ensure_obsidian_server(window=window, port=0)
    base = f"http://127.0.0.1:{server.server_port}"
    payload = _fetch_json(f"{base}/api/voice/devices")
    bt_id = "output:windows wasapi:наушники (btsp4)"
    assert bt_id in [device["id"] for device in payload["output_devices"]]
    saved = _post_json(
        f"{base}/api/update-setting", {"path": "voice.tts.output_device", "value": bt_id}
    )
    assert saved == {"status": "ok", "value": bt_id, "pending_restarts": []}
    assert _fetch_json(f"{base}/api/voice/devices")["selected_output"] == bt_id
    assert not rescans


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("voice.stt.cloud_enabled", True),
        ("ai.agent_mode", True),
        ("ai.agent_max_steps", 17),
        ("voice.audio_input.vad_threshold", 0.73),
    ],
)
def test_obsidian_http_reports_write_failure(
    qtbot: Any, tmp_path: Path, path: str, value: bool | float | int | str
) -> None:
    from ayris.core.errors import ConfigError

    manager = ConfigManager(tmp_path / "config.toml")
    manager.load()
    server = ensure_obsidian_server(window=SimpleNamespace(_manager=manager), port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    with (
        patch(
            "ayris.core.config.save_settings",
            side_effect=ConfigError("disk full", user_message="Нет места"),
        ),
        pytest.raises(HTTPError) as failure,
    ):
        _post_json(
            f"{base}/api/update-setting",
            {"path": path, "value": value},
        )
    assert json.loads(failure.value.read()) == {"status": "error", "error": "Нет места"}
    assert not manager.settings.voice.stt.cloud_enabled
    assert not manager.settings.ai.agent_mode
    assert manager.settings.ai.agent_max_steps == 8
    assert manager.settings.ai.credential_ref == "openai"
    assert manager.settings.voice.audio_input.vad_threshold == 0.5


def test_obsidian_exit_stops_the_tray_application() -> None:
    from PySide6.QtCore import QCoreApplication

    from ayris.gui.obsidian.view import ObsidianView

    window = Mock()
    view = SimpleNamespace(_window=window)
    with patch.object(QCoreApplication, "quit") as quit_app:
        ObsidianView._on_window_action(view, "close")
        window.close.assert_called_once()
        quit_app.assert_not_called()
        ObsidianView._on_window_action(view, "exit")
        window.exit.assert_called_once()
        quit_app.assert_called_once()


def test_obsidian_view_setting_normalization() -> None:
    from ayris.gui.obsidian.view import ObsidianView

    # Test speed scaling (200% -> 2.0)
    p, v = ObsidianView._normalize_setting("voice.tts.speed", 200)
    assert p == "voice.tts.speed"
    assert v == 2.0

    # Test pitch scaling (50% -> 0.5)
    p, v = ObsidianView._normalize_setting("voice.tts.pitch", 50)
    assert p == "voice.tts.pitch"
    assert v == 0.5

    # Test noise_scale alias and scaling (67% -> expressiveness 0.67)
    p, v = ObsidianView._normalize_setting("voice.tts.noise_scale", 67)
    assert p == "voice.tts.expressiveness"
    assert v == 0.67

    # Test pause alias and ms->s conversion (500 ms -> sentence_pause 0.5 s)
    p, v = ObsidianView._normalize_setting("voice.tts.pause_between_sentences_ms", 500)
    assert p == "voice.tts.sentence_pause"
    assert v == 0.5

    # Test volume string to int
    p, v = ObsidianView._normalize_setting("voice.tts.volume", "80")
    assert p == "voice.tts.volume"
    assert v == 80

    # Test audio gain alias and percentage (150% -> 1.5)
    p, v = ObsidianView._normalize_setting("voice.audio.gain", 150)
    assert p == "voice.audio_input.gain"
    assert v == 1.5

    # Test audio vad_threshold alias (50% -> 0.5)
    p, v = ObsidianView._normalize_setting("voice.audio.vad_threshold", 50)
    assert p == "voice.audio_input.vad_threshold"
    assert v == 0.5

    # Test denoise alias and 'disabled' -> 'off'
    p, v = ObsidianView._normalize_setting("voice.audio.noise_suppression", "disabled")
    assert p == "voice.audio_input.denoise"
    assert v == "off"


def test_obsidian_voice_endpoints(qtbot: Any) -> None:
    mock_window = _MockWindow()
    mock_window._wake_detections = 5
    mock_window._wake_false_positives = 1
    mock_window._last_wake_phrase = "айрис"
    mock_window._last_wake_confidence = 0.95

    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    signals = server.signals

    events: list[str] = []
    from PySide6.QtCore import Qt

    signals.voice_triggered.connect(
        lambda: events.append("triggered"), Qt.ConnectionType.DirectConnection
    )
    signals.pick_model_requested.connect(
        lambda: events.append("pick_model"), Qt.ConnectionType.DirectConnection
    )
    signals.wake_reset_requested.connect(
        lambda: events.append("reset_wake"), Qt.ConnectionType.DirectConnection
    )
    signals.wake_mark_false_requested.connect(
        lambda: events.append("mark_false"), Qt.ConnectionType.DirectConnection
    )

    # Test trigger-voice
    assert _post_json(f"{base_url}/api/trigger-voice", {}) == {"status": "ok"}
    # Test pick-model
    assert _post_json(f"{base_url}/api/voice/pick-model", {}) == {"status": "ok"}
    # Test reset-wake
    assert _post_json(f"{base_url}/api/voice/reset-wake", {})["status"] == "ok"
    # Test mark-false-wake
    assert _post_json(f"{base_url}/api/voice/mark-false-wake", {}) == {"status": "ok"}

    qtbot.waitUntil(lambda: len(events) == 4, timeout=2000)
    assert events == ["triggered", "pick_model", "reset_wake", "mark_false"]

    # Test wake-status
    status = _fetch_json(f"{base_url}/api/voice/wake-status")
    assert status["detections"] == 5
    assert status["false_positives"] == 1
    assert status["last_phrase"] == "айрис"
    assert status["last_confidence"] == 0.95

    # Test devices endpoint
    devs = _fetch_json(f"{base_url}/api/voice/devices")
    assert "devices" in devs
    assert isinstance(devs["devices"], list)


def test_obsidian_settings_actions(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    signals = server.signals

    events: list[str] = []
    from PySide6.QtCore import Qt

    signals.pick_color_requested.connect(
        lambda: events.append("pick_color"), Qt.ConnectionType.DirectConnection
    )
    signals.pick_gguf_requested.connect(
        lambda: events.append("pick_gguf"), Qt.ConnectionType.DirectConnection
    )
    signals.pick_folder_requested.connect(
        lambda target: events.append(f"pick_folder:{target}"), Qt.ConnectionType.DirectConnection
    )

    # System folders
    folders = _fetch_json(f"{base_url}/api/system/folders")
    assert "root" in folders
    assert "logs" in folders

    # Secret save, status, delete
    save_res = _post_json(
        f"{base_url}/api/secret/save",
        {"ref": "test_ref_key", "value": "test_val_123"},
    )
    assert save_res["status"] == "ok"

    status_res = _fetch_json(f"{base_url}/api/secret/status?ref=test_ref_key")
    assert status_res["ref"] == "test_ref_key"

    del_res = _post_json(f"{base_url}/api/secret/delete", {"ref": "test_ref_key"})
    assert del_res["status"] == "ok"

    # Pick color & gguf signals
    assert _post_json(f"{base_url}/api/overlay/pick-color", {}) == {"status": "ok"}
    assert _post_json(f"{base_url}/api/ai/pick-gguf", {}) == {"status": "ok"}
    assert _post_json(
        f"{base_url}/api/ai/pick-folder",
        {"target": "actions.files.allowed_dirs"},
    ) == {"status": "ok"}

    qtbot.waitUntil(lambda: len(events) == 3, timeout=2000)
    assert events == ["pick_color", "pick_gguf", "pick_folder:actions.files.allowed_dirs"]

    # AI reset-prompt
    prompt_res = _post_json(f"{base_url}/api/ai/reset-prompt", {})
    assert prompt_res["status"] == "ok"
    assert "prompt" in prompt_res

    # Calibration without a live source reports what is missing.
    with patch("ayris.audio.worker_source.worker_calibration_source", return_value=None):
        with pytest.raises(urllib.error.HTTPError) as failed:
            _post_json(f"{base_url}/api/voice/calibrate", {})
        with failed.value as response:
            assert response.code == 503
            assert "Проверьте микрофон" in json.load(response)["error"]

    # General rerun & reset
    mock_window._manager.apply(
        {
            "general.onboarding_completed": True,
            "general.show_onboarding": False,
            "general.onboarding_last_step": 8,
        }
    )
    assert _post_json(f"{base_url}/api/general/rerun-onboarding", {}) == {"status": "ok"}
    general = mock_window._manager.settings.general
    assert not general.onboarding_completed
    assert general.show_onboarding
    assert general.onboarding_last_step == 0
    assert _post_json(f"{base_url}/api/general/reset-defaults", {}) == {"status": "ok"}


def test_obsidian_profiles_tab_endpoints(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    # Profiles list
    profs_res = _fetch_json(f"{base_url}/api/profiles/list")
    assert "profiles" in profs_res
    assert isinstance(profs_res["profiles"], list)
    assert "data_dir" in profs_res
    assert "backups" in profs_res

    # Create profile
    created = _post_json(f"{base_url}/api/profiles/create", {"name": "ТестПрофиль"})
    assert created["status"] == "ok"
    assert created["profile"]["name"] == "ТестПрофиль"

    # Rename profile
    renamed = _post_json(
        f"{base_url}/api/profiles/rename",
        {"name": "ТестПрофиль", "new_name": "ТестПрофиль2"},
    )
    assert renamed["status"] == "ok"

    # Duplicate profile
    duplicated = _post_json(f"{base_url}/api/profiles/duplicate", {"name": "ТестПрофиль2"})
    assert duplicated["status"] == "ok"

    # Delete profiles created
    del_res1 = _post_json(f"{base_url}/api/profiles/delete", {"name": "ТестПрофиль2"})
    assert del_res1["status"] == "ok"
    if duplicated.get("profile"):
        dup_name = duplicated["profile"]["name"]
        _post_json(f"{base_url}/api/profiles/delete", {"name": dup_name})

    # Backup & Export
    bk_res = _post_json(f"{base_url}/api/profiles/backup", {})
    assert bk_res["status"] == "ok"
    assert "filename" in bk_res

    # Delete backup
    del_bk = _post_json(f"{base_url}/api/profiles/delete-backup", {"filename": bk_res["filename"]})
    assert del_bk["status"] == "ok"


def test_obsidian_devtools_and_models_endpoints(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    # Devtools state
    dt_state = _fetch_json(f"{base_url}/api/devtools/state")
    assert "common_level" in dt_state
    assert "module_levels" in dt_state

    # Module level set and reset
    set_mod = _post_json(
        f"{base_url}/api/devtools/module-level",
        {"module": "ayris.test.mod", "level": "DEBUG"},
    )
    assert set_mod["status"] == "ok"

    reset_mod = _post_json(
        f"{base_url}/api/devtools/module-reset",
        {"module": "ayris.test.mod"},
    )
    assert reset_mod["status"] == "ok"

    # REPL
    repl_res = _post_json(f"{base_url}/api/devtools/repl", {"code": "1 + 1"})
    assert repl_res["status"] == "ok"
    assert "2" in repl_res["output"]

    # Models list
    models_res = _fetch_json(f"{base_url}/api/models/list")
    assert "installed" in models_res
    assert "catalog" in models_res
    assert "disk" in models_res

    # Hotkeys reset
    hk_res = _post_json(f"{base_url}/api/hotkeys/reset", {})
    assert hk_res["status"] == "ok"

    # Commands list
    cmds_res = _fetch_json(f"{base_url}/api/commands/list")
    assert "commands" in cmds_res

    # AI preview prompt
    preview_res = _post_json(
        f"{base_url}/api/ai/preview-prompt",
        {"kind": "chat", "persona": "Тестовая персона"},
    )
    assert preview_res["status"] == "ok"
    assert "Тестовая персона" in preview_res["preview"]
    assert preview_res["tokens"] > 0

    # AI reset prompt
    reset_prompt_res = _post_json(
        f"{base_url}/api/ai/reset-prompt",
        {"kind": "chat"},
    )
    assert reset_prompt_res["status"] == "ok"
    assert "Ты Айрис" in reset_prompt_res["prompt"]
    assert reset_prompt_res["tokens"] > 0

    # AI allowed dirs
    add_dir_res = _post_json(
        f"{base_url}/api/ai/allowed-dirs",
        {"action": "add", "dir": "C:\\test_ai_dir"},
    )
    assert add_dir_res["status"] == "ok"
    assert "C:\\test_ai_dir" in add_dir_res["allowed_dirs"]

    remove_dir_res = _post_json(
        f"{base_url}/api/ai/allowed-dirs",
        {"action": "remove", "dir": "C:\\test_ai_dir"},
    )
    assert remove_dir_res["status"] == "ok"
    assert "C:\\test_ai_dir" not in remove_dir_res["allowed_dirs"]

    # AI clear history
    clear_hist_res = _post_json(f"{base_url}/api/ai/clear-history", {})
    assert clear_hist_res["status"] == "ok"


def test_obsidian_privacy_and_commands_extended(qtbot: Any, tmp_path: Path) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    # Secret check
    sec_check = _fetch_json(f"{base_url}/api/secret/check?ref=gemini")
    assert sec_check["status"] == "ok"
    assert "stored" in sec_check

    # Privacy endpoints
    with Database.open(tmp_path / "privacy.db") as database:
        repos = Repositories(database)
        repos.history.add(HistoryEntry(stt_raw="старое", ts=utc_now() - timedelta(days=40)))
        repos.history.add(HistoryEntry(stt_raw="свежее"))
        mock_window._manager = ConfigManager(tmp_path / "config.toml")
        mock_window._manager.apply({"privacy.retention_history_days": 30})
        with patch.object(
            mock_window, "_profile_manager", SimpleNamespace(repositories=repos), create=True
        ):
            clean_res = _post_json(f"{base_url}/api/privacy/cleanup", {})
            assert clean_res["status"] == "ok"
            assert clean_res["removed"] == 1
            assert repos.maintenance.statistics()["history"] == 1
            assert mock_window._manager.settings.privacy.last_cleanup_at == clean_res["at"]

    clear_hist = _post_json(f"{base_url}/api/privacy/clear-history", {})
    assert clear_hist["status"] == "ok"

    clear_clip = _post_json(f"{base_url}/api/privacy/clear-clipboard", {})
    assert clear_clip["status"] == "ok"

    clear_cache = _post_json(f"{base_url}/api/privacy/clear-cache", {})
    assert clear_cache["status"] == "ok"
    assert "removed" in clear_cache

    del_logs = _post_json(f"{base_url}/api/privacy/delete-logs", {})
    assert del_logs["status"] == "ok"
    assert "deleted" in del_logs

    reset_prof = _post_json(f"{base_url}/api/privacy/reset-profile", {})
    assert reset_prof["status"] == "ok"

    audit_export = _post_json(f"{base_url}/api/privacy/export-audit", {"format": "json"})
    assert audit_export["status"] == "ok"
    assert "records" in audit_export

    dt_clear_logs = _post_json(f"{base_url}/api/devtools/clear-logs", {})
    assert dt_clear_logs["status"] == "ok"


def test_dialog_retention_prune() -> None:
    import time

    from ayris.gui.obsidian.server import _prune_dialogs

    now = time.time() * 1000.0
    day_ms = 86400.0 * 1000.0

    data = {
        "version": 1,
        "currentId": "c_recent",
        "conversations": [
            {
                "id": "c_recent",
                "updatedAt": now - 1 * day_ms,
                "messages": [{"role": "you", "text": "hello", "at": now - 1 * day_ms}],
            },
            {
                "id": "c_medium",
                "updatedAt": now - 5 * day_ms,
                "messages": [{"role": "you", "text": "week ago", "at": now - 5 * day_ms}],
            },
            {
                "id": "c_old",
                "updatedAt": now - 10 * day_ms,
                "messages": [{"role": "you", "text": "long ago", "at": now - 10 * day_ms}],
            },
        ],
    }

    # Retention 7 days: c_old (10 days) pruned, c_recent and c_medium kept
    p7 = _prune_dialogs(dict(data), retention_days=7)
    ids7 = [c["id"] for c in p7["conversations"]]
    assert ids7 == ["c_recent", "c_medium"]

    # Retention 3 days: only c_recent (1 day) kept
    p3 = _prune_dialogs(dict(data), retention_days=3)
    ids3 = [c["id"] for c in p3["conversations"]]
    assert ids3 == ["c_recent"]

    # Retention 31 days: all kept
    p31 = _prune_dialogs(dict(data), retention_days=31)
    ids31 = [c["id"] for c in p31["conversations"]]
    assert ids31 == ["c_recent", "c_medium", "c_old"]

    # Retention 0: disabled, all kept
    p0 = _prune_dialogs(dict(data), retention_days=0)
    assert len(p0["conversations"]) == 3


def test_obsidian_system_resources(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    res = _fetch_json(f"{base_url}/api/system/resources")
    assert res["status"] == "ok"
    assert "system" in res
    assert "app" in res
    assert "rows" in res
    assert isinstance(res["rows"], list)

    keys = [r["key"] for r in res["rows"]]
    assert "main" in keys
    assert "llm" in keys

    llm_row = next(r for r in res["rows"] if r["key"] == "llm")
    assert "name" in llm_row
    assert "meta" in llm_row
    assert "is_cloud" in llm_row
    assert "value_str" in llm_row


def test_obsidian_restarts_and_interception_endpoints(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    # Interception status endpoint
    inter_res = _fetch_json(f"{base_url}/api/system/interception-status")
    assert inter_res["status"] == "ok"
    assert "ready" in inter_res
    assert "state" in inter_res
    assert "message" in inter_res

    # Restarts endpoint
    restarts_res = _fetch_json(f"{base_url}/api/system/restarts")
    assert restarts_res["status"] == "ok"
    assert "pending_restarts" in restarts_res
    assert isinstance(restarts_res["pending_restarts"], list)

    # Audio devices endpoint
    devs_res = _fetch_json(f"{base_url}/api/voice/devices")
    assert "devices" in devs_res
    assert isinstance(devs_res["devices"], list)

    # Open-url endpoint validation: reject invalid scheme
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post_json(f"{base_url}/api/system/open-url", {"url": "ftp://bad"})
    exc_info.value.close()
    assert exc_info.value.code == 400

    # Open-url valid scheme (mocked to prevent popping user browser)
    with patch("PySide6.QtGui.QDesktopServices.openUrl", return_value=True) as mock_open:
        good_url = _post_json(
            f"{base_url}/api/system/open-url",
            {"url": "https://github.com/oblitum/Interception/releases"},
        )
        assert good_url["status"] == "ok"
        assert good_url["opened"] is True
        assert mock_open.called


def test_obsidian_hotkeys_endpoints(qtbot: Any) -> None:
    mock_window = _MockWindow()
    server = ensure_obsidian_server(window=mock_window, port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    # 1. GET /api/hotkeys
    hk_res = _fetch_json(f"{base_url}/api/hotkeys")
    assert hk_res["status"] == "ok"
    assert "system" in hk_res
    assert isinstance(hk_res["system"], list)
    fields = [item["field"] for item in hk_res["system"]]
    assert "push_to_talk" in fields
    assert "toggle_wake" in fields

    # 2. POST /api/hotkeys/assign-system
    assign_res = _post_json(
        f"{base_url}/api/hotkeys/assign-system",
        {"field": "push_to_talk", "combo": "ctrl+alt+space"},
    )
    assert assign_res["status"] == "ok"
    assert assign_res["combo"] == "ctrl+alt+space"

    # Reject invalid combo
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _post_json(
            f"{base_url}/api/hotkeys/assign-system",
            {"field": "push_to_talk", "combo": "invalid+++key"},
        )
    exc_info.value.close()
    assert exc_info.value.code == 400

    # 3. POST /api/hotkeys/reset
    reset_res = _post_json(f"{base_url}/api/hotkeys/reset", {})
    assert reset_res["status"] == "ok"
    assert "values" in reset_res
    assert reset_res["values"]["hotkeys.push_to_talk"] == "ctrl+shift+space"
