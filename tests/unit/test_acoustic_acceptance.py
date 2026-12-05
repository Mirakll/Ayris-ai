"""Синтетические регрессии допуска; эти тесты не выдают акустическую приёмку."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never

import pytest

from ayris.audio.acoustic_acceptance import (
    AcousticAcceptance,
    evidence_passed,
    write_receipt,
)
from ayris.audio.acoustic_fingerprint import SCHEMA, DigestCache, snapshot
from ayris.audio.aec_route import StreamRoute
from ayris.audio.aec_webrtc import BACKEND
from ayris.audio.wasapi_route import WasapiRoute

pytestmark = pytest.mark.unit


def evidence():
    return {
        "live_human_speech": True,
        "headphones_on_desk_confirmed": True,
        "routes_stable": True,
        "negative_control_detected": True,
        "near_only_commands": 2,
        "double_talk_commands": 3,
        "complete_commands": 3,
        "followup_commands": 1,
        "false_interruptions": 0,
        "stale_playback": 0,
        "dropped_blocks": 0,
        "echo_only_seconds": 20.0,
        "stop_after_detection_ms": [80.0, 120.0, 90.0],
    }


@pytest.fixture
def admission(tmp_path):
    params = {"aec": "webrtc", "gain": 1.0}
    capture = ["a" * 64, 48000, 2, "int16", True]
    tts = ["b" * 64, 48000, 2, "int16", True]
    path = tmp_path / "synthetic-receipt.json"
    source, model = tmp_path / "voice.py", tmp_path / "model.onnx"
    source.write_bytes(b"voice-v1")
    model.write_bytes(b"model-v1")

    def resolver() -> dict[str, Path]:
        return {"source/audio/voice.py": source, "stt/model.onnx": model}

    manifest = snapshot(resolver, DigestCache(), cold=True).manifest
    write_receipt(
        path,
        params=params,
        runtime_digest="c" * 64,
        capture=capture,
        tts=tts,
        evidence=evidence(),
        report_sha256="d" * 64,
        tract_manifest=manifest,
    )
    acceptance = AcousticAcceptance(resolver=lambda _params, _root: resolver)
    acceptance.load(path, params)
    status = {"backend": BACKEND, "state": "active", "runtime_digest": "c" * 64}
    routes = {
        "problem": "",
        "capture": capture,
        "sources": {
            "tts": {"active": True, "identity": tts},
            "ym": {"active": False, "identity": None},
        },
    }
    yield acceptance, path, params, status, routes
    acceptance.close()


@pytest.mark.parametrize("state", ["active", "ended", "never_opened"])
def test_only_accepted_tts_or_known_silence_is_permitted(admission, state):
    acceptance, _, _, status, routes = admission
    if state != "active":
        routes["sources"]["tts"]["active"] = False
    if state == "never_opened":
        routes["sources"]["tts"]["identity"] = None
    assert acceptance.permits(status, routes)


@pytest.mark.parametrize(
    "change",
    [
        "runtime",
        "state",
        "backend",
        "capture",
        "tts",
        "ym",
        "unknown",
        "missing",
        "type",
    ],
)
def test_changed_or_unknown_route_closes_admission_immediately(admission, change):
    acceptance, _, _, status, routes = admission
    if change == "runtime":
        status["runtime_digest"] = "e" * 64
    elif change == "state":
        status["state"] = "awaiting_reference"
    elif change == "backend":
        status["backend"] = "speex"
    elif change == "capture":
        routes["capture"] = ["e" * 64, 48000, 2, "int16", True]
    elif change == "tts":
        routes["sources"]["tts"]["identity"] = ["e" * 64, 48000, 2, "int16", True]
    elif change == "ym":
        routes["sources"]["ym"] = {
            "active": True,
            "identity": routes["sources"]["tts"]["identity"],
        }
    elif change == "unknown":
        routes["problem"] = "render_route_unverified"
    elif change == "missing":
        routes["sources"].pop("ym")
    else:
        routes["sources"]["tts"]["active"] = 1
    assert not acceptance.permits(status, routes)


@pytest.mark.parametrize("change", ["config", "missing", "invalid_json", "revoke"])
def test_invalid_reload_does_not_keep_old_acceptance(admission, change):
    acceptance, path, params, status, routes = admission
    assert acceptance.permits(status, routes)
    if change == "config":
        params["gain"] = 2.0
    elif change == "missing":
        path.unlink()
    elif change == "invalid_json":
        path.write_text("{", encoding="utf-8")
    if change == "revoke":
        acceptance.revoke()
    else:
        acceptance.load(path, params)
    assert not acceptance.permits(status, routes)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("live_human_speech", False),
        ("negative_control_detected", False),
        ("near_only_commands", True),
        ("complete_commands", 2),
        ("false_interruptions", 1),
        ("stale_playback", 1),
        ("dropped_blocks", 1),
        ("echo_only_seconds", float("nan")),
        ("echo_only_seconds", 19.9),
        ("stop_after_detection_ms", [0, 0, 501]),
        ("stop_after_detection_ms", [0, 0, float("inf")]),
        ("stop_after_detection_ms", [0, 0, True]),
    ],
)
def test_missing_physical_evidence_cannot_write_receipt(tmp_path, key, value):
    proof = {**evidence(), key: value}
    assert not evidence_passed(proof)
    path = tmp_path / "must-not-exist.json"
    with pytest.raises(ValueError, match="приёмка не пройдена"):
        write_receipt(
            path,
            params={},
            runtime_digest="c" * 64,
            capture=["a" * 64, 48000, 2, "int16", True],
            tts=["b" * 64, 48000, 2, "int16", True],
            evidence=proof,
            report_sha256="d" * 64,
            tract_manifest={"schema": SCHEMA, "files": {"source/voice.py": "e" * 64}},
        )
    assert not path.exists()


@pytest.mark.parametrize("file", ["voice.py", "model.onnx"])
def test_same_path_voice_or_model_replacement_revokes_saved_receipt(admission, file):
    acceptance, receipt, params, status, routes = admission
    assert acceptance.permits(status, routes)
    (receipt.parent / file).write_bytes(b"replaced")
    acceptance.load(receipt, params)
    assert not acceptance.permits(status, routes)


def test_permits_does_not_read_or_hash_files(admission, monkeypatch):
    from pathlib import Path

    acceptance, _, _, status, routes = admission

    def forbidden(*_args: Any, **_kwargs: Any) -> Never:
        raise AssertionError("capture permit attempted disk IO")

    # Stop monitor through its own event while retaining a live cached verdict.
    acceptance._fingerprint._event.set()
    acceptance._fingerprint._thread.join(timeout=1.0)
    monkeypatch.setattr(Path, "stat", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    assert acceptance.permits(status, routes)


def test_legacy_receipt_is_not_reused(admission):
    import json

    acceptance, receipt, params, status, routes = admission
    value = json.loads(receipt.read_text(encoding="utf-8"))
    value["protocol"] = "headphones-functional-v1"
    receipt.write_text(json.dumps(value), encoding="utf-8")
    acceptance.load(receipt, params)
    assert not acceptance.permits(status, routes)


def test_revoke_before_guard_load_cannot_reapprove_stale_receipt(admission, monkeypatch):
    import threading

    acceptance, receipt, params, status, routes = admission
    original = acceptance._resolver
    started, resume = threading.Event(), threading.Event()

    def paused(*args: Any) -> Any:
        started.set()
        assert resume.wait(2)
        return original(*args)

    monkeypatch.setattr(acceptance, "_resolver", paused)
    thread = threading.Thread(target=lambda: acceptance.load(receipt, params))
    try:
        thread.start()
        assert started.wait(2)
        acceptance.revoke()
        resume.set()
        thread.join(2)
        assert not acceptance.permits(status, routes)
        assert not acceptance._receipt
        assert not acceptance._fingerprint.valid()
    finally:
        resume.set()
        thread.join(2)


@pytest.mark.parametrize("age", [-0.001, 0.501, 100.0])
def test_route_freshness_does_not_accept_future_or_stale_snapshot(age):
    route = StreamRoute(
        "a" * 32, "b" * 64, 0, 10.0, 48000, 2, "int16", True, "reported_effects_off"
    )
    assert StreamRoute.decode(asdict(route)) == route
    assert route.verified(10.1)
    assert not route.verified(10.0 + age)
    assert not replace(route, raw=False).verified(10.1)
    assert not replace(route, reason="host_effect_enabled").verified(10.1)


@pytest.mark.parametrize("failure", ["closed", "expired", "fault"])
def test_observer_does_not_reuse_verified_snapshot_after_failure(monkeypatch, failure):
    # raw=False avoids any real COM/device access; only snapshot lifetime is tested.
    observer = WasapiRoute(
        None, SimpleNamespace(samplerate=48000, channels=2), output=False, raw=False
    )
    observer._raw = True
    observer._value = "a" * 64
    observer._observed = 10.0
    observer._reason = "reported_effects_off"
    monkeypatch.setattr("ayris.audio.wasapi_route.time.perf_counter", lambda: 10.1)
    assert observer.snapshot().verified()
    if failure == "closed":
        observer.close()
    elif failure == "expired":
        monkeypatch.setattr("ayris.audio.wasapi_route.time.perf_counter", lambda: 10.501)
    else:
        observer._reason = "host_dsp_unverified"
        observer._value = ""
    assert not observer.snapshot().verified()
