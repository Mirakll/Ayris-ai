"""Регрессии замены испытанных bytes, без микрофона и положительной приёмки."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Never

import pytest

from ayris.audio.acoustic_fingerprint import (
    DigestCache,
    FingerprintError,
    FingerprintGuard,
    runtime_files,
    snapshot,
    source_plan,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def piper_data(tmp_path, monkeypatch):
    import ayris.audio.tts.piper_engine as engine

    package = tmp_path / "пакет"
    package.mkdir()
    data = package / "espeak-ng-data"
    data.mkdir()
    (data / "phontab").write_bytes(b"package-data")
    selected = tmp_path / "selected" / "espeak-ng-data"
    selected.mkdir(parents=True)
    (selected / "phontab").write_bytes(b"actual-data")
    alternative = tmp_path / "alternative"
    alternative.mkdir()
    module = ModuleType("piper")
    module.__file__ = str(package / "__init__.py")

    def load(_model, *, espeak_data_dir=None) -> None:
        del espeak_data_dir

    module.PiperVoice = SimpleNamespace(load=load)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "piper", module)
    original = engine.espeak_data_path
    monkeypatch.setattr(engine, "_ESPEAK_SELECTED", {})
    monkeypatch.setattr(engine, "native_path", lambda path: None if path == data else str(path))
    monkeypatch.setattr(
        engine,
        "espeak_data_path",
        lambda path, **kwargs: original(
            path,
            create=kwargs.get("create", False),
            destinations=(selected.parent, alternative),
        ),
    )
    find_spec = sys.modules["ayris.audio.acoustic_fingerprint"].importlib.util.find_spec
    monkeypatch.setattr(
        "ayris.audio.acoustic_fingerprint.importlib.util.find_spec",
        lambda name: (
            SimpleNamespace(origin=module.__file__) if name == "piper" else find_spec(name)
        ),
    )
    return data, selected, alternative, module


def test_cache_reuses_only_unchanged_model_bytes(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"old-model")

    def resolver() -> dict[str, Path]:
        return {"stt/model.onnx": model}

    cache = DigestCache()
    first = snapshot(resolver, cache)
    original = Path.open
    reads = []

    def observed(self, *args: Any, **kwargs: Any) -> Any:
        reads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observed)
    assert snapshot(resolver, cache).manifest == first.manifest
    assert reads == []
    model.write_bytes(b"new-model")
    assert snapshot(resolver, cache).manifest != first.manifest
    assert model in reads


@pytest.mark.slow
@pytest.mark.parametrize("change", ["same_mtime", "add", "delete"])
def test_monitor_latches_same_path_and_membership_changes(tmp_path, monkeypatch, change):
    monkeypatch.setattr("ayris.audio.acoustic_fingerprint.POLL_SECONDS", 0.02)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"old-model")

    def resolver() -> dict[str, Path]:
        return {f"stt/{path.name}": path for path in tmp_path.iterdir() if path.is_file()}

    baseline = snapshot(resolver, DigestCache(), cold=True)
    guard = FingerprintGuard()
    try:
        assert guard.load(resolver, baseline.manifest)
        if change == "same_mtime":
            before = model.stat()
            model.write_bytes(b"new-model")
            os.utime(model, ns=(before.st_atime_ns, before.st_mtime_ns))
        elif change == "add":
            (tmp_path / "vocab.txt").write_bytes(b"changed-model-membership")
        else:
            model.unlink()
        deadline = time.monotonic() + 2.0
        while guard.valid() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert not guard.valid()
        # Restoring disk contents does not silently reapprove an already loaded tract.
        model.write_bytes(b"old-model")
        assert not guard.valid()
    finally:
        guard.close()


def test_unrelated_ui_file_does_not_change_voice_fingerprint(tmp_path):
    source = tmp_path / "audio.py"
    ui = tmp_path / "ui.py"
    source.write_bytes(b"voice-v1")
    ui.write_bytes(b"ui-v1")

    def resolver() -> dict[str, Path]:
        return {"source/audio.py": source}

    first = snapshot(resolver, DigestCache()).manifest
    ui.write_bytes(b"ui-v2")
    assert snapshot(resolver, DigestCache()).manifest == first


def test_expired_monitor_lease_closes_permits_in_memory(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model")

    def resolver() -> dict[str, Path]:
        return {"stt/model.onnx": model}

    guard = FingerprintGuard()
    try:
        assert guard.load(resolver, snapshot(resolver, DigestCache()).manifest)
        guard._verdict = (True, time.monotonic() - 1)
        assert not guard.valid()
    finally:
        guard.close()


def test_revoke_during_cold_hash_cannot_publish_stale_load(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model")

    def resolver() -> dict[str, Path]:
        return {"stt/model.onnx": model}

    baseline = snapshot(resolver, DigestCache()).manifest
    started, resume = threading.Event(), threading.Event()
    original = DigestCache.digest

    def paused(self, *args: Any, **kwargs: Any) -> str:
        started.set()
        assert resume.wait(2)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DigestCache, "digest", paused)
    guard, result = FingerprintGuard(), []
    thread = threading.Thread(target=lambda: result.append(guard.load(resolver, baseline)))
    try:
        thread.start()
        assert started.wait(2)
        guard.revoke()
        resume.set()
        thread.join(2)
        assert result == [False]
        assert not guard.valid()
    finally:
        resume.set()
        thread.join(2)
        guard.close()


@pytest.mark.parametrize("wake_engine", ["openwakeword", "vosk"])
def test_source_plan_tracks_only_selected_enabled_wake_and_all_model_members(
    tmp_path, monkeypatch, piper_data, wake_engine
):
    wake = tmp_path / "models/wake"
    wake.mkdir(parents=True)
    for name in (
        "айрис.onnx",
        "embedding_model.onnx",
        "melspectrogram.onnx",
        "silero_vad.onnx",
        "вариант.onnx",
        "вариант.tflite",
        "выключен.onnx",
    ):
        (wake / name).write_bytes(b"model")
    verifier, stt = tmp_path / "verifier", tmp_path / "models/stt/gigaam-v3-ctc"
    for directory in (verifier, stt):
        directory.mkdir(parents=True)
    (stt / "v3_ctc.int8.onnx").write_bytes(b"gigaam")
    (verifier / "am").mkdir()
    (verifier / "am" / "final.mdl").write_bytes(b"acoustic-model")
    voice = tmp_path / "models/tts/custom/voice.onnx"
    voice.parent.mkdir(parents=True)
    voice.write_bytes(b"voice")
    Path(f"{voice}.json").write_bytes(b"{}")
    native = tmp_path / "native"
    native.mkdir()
    monkeypatch.setattr("ayris.audio.aec_webrtc.runtime_path", lambda: native / "libayris-aec3.dll")
    monkeypatch.setattr("ayris.audio.aec_native.library_path", lambda: native / "speex.dll")
    params = {
        "aec": "webrtc",
        "wake_engine": wake_engine,
        "tts_engine": "piper",
        "stt_identity": {"mode": "offline", "engine": "gigaam", "model": stt.name},
        "wake_options": {"model_path": str(verifier)},
        "tts_voice": voice.stem,
        "wake_phrases": [
            {"phrase": "айрис", "model": "айрис.onnx"},
            {"phrase": "вариант", "enabled": True},
            {"phrase": "выключен", "model": "выключен.onnx", "enabled": False},
        ],
    }
    resolver = source_plan(params, tmp_path, tmp_path, runtime=lambda: {"python": voice})
    first = resolver()
    assert first["tts/model.onnx"] == voice
    assert first["verifier/gigaam/v3_ctc.int8.onnx"] == stt / "v3_ctc.int8.onnx"
    if wake_engine == "openwakeword":
        assert first["wake/phrase-0/айрис.onnx"] == wake / "айрис.onnx"
        assert "wake/phrase-1/вариант.onnx" in first
        assert all("выключен" not in key for key in first)
        assert "wake/phrase-1/вариант.tflite" not in first
        (wake / "вариант.onnx").unlink()
        assert "wake/phrase-1/вариант.tflite" in resolver()
        (wake / "айрис.onnx").unlink()
        assert "wake/phrase-0/айрис.onnx" not in resolver()
        (wake / "вариант.tflite").unlink()
        with pytest.raises(FingerprintError, match="OpenWakeWord"):
            resolver()
        (wake / "айрис.onnx").write_bytes(b"restored")
    else:
        assert first["wake/vosk/am/final.mdl"] == verifier / "am" / "final.mdl"
        assert all(key.startswith("wake/vosk/") for key in first if key.startswith("wake/"))
        (verifier / "vocab.txt").write_bytes(b"kws-vocab")
        assert resolver()["wake/vosk/vocab.txt"] == verifier / "vocab.txt"
        (verifier / "am" / "final.mdl").unlink()
        (verifier / "am").rmdir()
        with pytest.raises(FingerprintError, match="Vosk KWS"):
            resolver()
        (verifier / "am").mkdir()
    (stt / "vocab.txt").write_bytes(b"changed")
    assert "stt/vocab.txt" in resolver()


def test_source_plan_keeps_actual_espeak_copy_and_never_switches(tmp_path, monkeypatch, piper_data):
    data, selected, alternative, _ = piper_data
    for directory in (tmp_path / "verifier/am", tmp_path / "stt"):
        directory.mkdir(parents=True)
        (directory / "model.bin").write_bytes(b"model")
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"voice")
    Path(f"{voice}.json").write_bytes(b"{}")
    monkeypatch.setattr("ayris.audio.aec_webrtc.runtime_path", lambda: tmp_path / "native/aec.dll")
    monkeypatch.setattr(
        "ayris.audio.aec_native.library_path", lambda: tmp_path / "native/speex.dll"
    )
    params = {
        "aec": "webrtc",
        "wake_engine": "vosk",
        "tts_engine": "piper",
        "stt_identity": {
            "mode": "offline",
            "engine": "gigaam",
            "model": str(tmp_path / "stt"),
        },
        "wake_options": {"model_path": str(tmp_path / "verifier")},
        "tts_voice": str(voice),
    }
    resolver = source_plan(
        params,
        tmp_path,
        tmp_path,
        runtime=lambda: {
            "python": voice,
            "piper/espeak-ng-data/phontab": data / "phontab",
        },
    )
    key = "runtime/piper/espeak-ng-data/phontab"
    assert resolver()[key] == selected / "phontab"

    def selected_resolver() -> dict[str, Path]:
        return {key: resolver()[key]}

    before = snapshot(selected_resolver, DigestCache()).manifest
    (selected / "phontab").write_bytes(b"new-actual-data")
    assert snapshot(selected_resolver, DigestCache()).manifest != before
    (selected / "new-dictionary").write_bytes(b"new-member")
    assert "runtime/piper/espeak-ng-data/new-dictionary" in resolver()
    (selected / "phontab").unlink()
    next_data = alternative / "espeak-ng-data"
    next_data.mkdir()
    (next_data / "phontab").write_bytes(b"alternative-data")
    with pytest.raises(FingerprintError, match="Piper data"):
        resolver()


def test_silero_plan_tracks_selected_package_without_piper(tmp_path, monkeypatch):
    import ayris.audio.acoustic_fingerprint as fingerprint

    verifier, stt = tmp_path / "verifier", tmp_path / "stt"
    for directory in (verifier, stt):
        directory.mkdir()
        (directory / "model.bin").write_bytes(b"model")
    (verifier / "am").mkdir()
    (verifier / "am/final.mdl").write_bytes(b"vosk")
    models = tmp_path / "models/tts"
    models.mkdir(parents=True)
    v5 = models / "v5_ru.pt"
    v5.write_bytes(b"v5-model")
    monkeypatch.setattr("ayris.audio.aec_webrtc.runtime_path", lambda: tmp_path / "native/aec.dll")
    monkeypatch.setattr(
        "ayris.audio.aec_native.library_path", lambda: tmp_path / "native/speex.dll"
    )

    def forbidden(*args: Any, **kwargs: Any) -> Never:
        pytest.fail("Silero required Piper phonemization data")

    monkeypatch.setattr(fingerprint, "_piper_data", forbidden)
    params = {
        "aec": "webrtc",
        "wake_engine": "vosk",
        "tts_engine": "silero",
        "tts_voice": "baya",
        "wake_options": {"model_path": str(verifier)},
        "stt_identity": {"mode": "offline", "engine": "gigaam", "model": str(stt)},
    }
    resolver = source_plan(params, tmp_path, tmp_path, runtime=lambda: {"python": v5})
    selected = resolver()
    assert selected["tts/model.pt"] == v5
    assert "source/audio/tts/silero_engine.py" in selected
    assert "source/audio/tts/piper_engine.py" not in selected
    assert not any(key.startswith("runtime/piper/") for key in selected)

    def voice_resolver() -> dict[str, Path]:
        return {"tts/model.pt": resolver()["tts/model.pt"]}

    cache = DigestCache()
    before = snapshot(voice_resolver, cache).manifest
    v4 = models / "v4_ru.pt"
    v4.write_bytes(b"v4-model")
    assert resolver()["tts/model.pt"] == v4
    assert snapshot(voice_resolver, cache).manifest != before
    v4.unlink()
    v5.unlink()
    with pytest.raises(FingerprintError, match="Silero"):
        resolver()
    params["tts_voice"] = "unknown"
    with pytest.raises(FingerprintError, match="голос Silero"):
        source_plan(params, tmp_path, tmp_path, runtime=lambda: {})


def test_espeak_readonly_preparation_never_writes(tmp_path, monkeypatch, piper_data):
    import ayris.audio.tts.piper_engine as engine

    data, selected, _, _ = piper_data

    def forbidden(*_args: Any, **_kwargs: Any) -> Never:
        pytest.fail("read-only preparation wrote to disk")

    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(engine.shutil, "copytree", forbidden)
    monkeypatch.setattr(engine.shutil, "rmtree", forbidden)
    assert engine.espeak_data_path(data) == selected
    (selected / "phontab").unlink()
    assert engine.espeak_data_path(data) is None


def test_old_piper_without_explicit_data_path_cannot_accept_v2(tmp_path, monkeypatch, piper_data):
    _, _, _, module = piper_data
    module.PiperVoice.load = lambda _model: None
    monkeypatch.setattr("ayris.audio.aec_webrtc.runtime_path", lambda: tmp_path / "native/aec.dll")
    params = {
        "aec": "webrtc",
        "wake_engine": "openwakeword",
        "tts_engine": "piper",
        "stt_identity": {"mode": "offline", "engine": "gigaam", "model": str(tmp_path)},
        "wake_options": {"model_path": str(tmp_path)},
        "tts_voice": str(tmp_path / "voice.onnx"),
    }
    with pytest.raises(FingerprintError, match="Piper data"):
        source_plan(params, tmp_path, tmp_path, runtime=lambda: {})


def test_monitor_does_not_renew_expired_lease(tmp_path, monkeypatch):
    monkeypatch.setattr("ayris.audio.acoustic_fingerprint.POLL_SECONDS", 0.01)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model")

    def resolver() -> dict[str, Path]:
        return {"stt/model.onnx": model}

    guard = FingerprintGuard()
    try:
        assert guard.load(resolver, snapshot(resolver, DigestCache()).manifest)
        guard._verdict = (True, time.monotonic() - 1.0)
        time.sleep(0.04)
        assert not guard.valid()
        assert guard._verdict == (False, 0.0)
    finally:
        guard.close()


def test_missing_native_runtime_is_controlled_fingerprint_error(tmp_path, monkeypatch):
    def missing() -> Never:
        raise RuntimeError("native runtime unavailable")

    monkeypatch.setattr("ayris.audio.aec_webrtc.runtime_path", missing)
    params = {
        "aec": "webrtc",
        "wake_engine": "openwakeword",
        "tts_engine": "piper",
        "stt_identity": {"mode": "offline", "engine": "gigaam", "model": str(tmp_path)},
        "wake_options": {"model_path": str(tmp_path)},
        "tts_voice": str(tmp_path / "voice.onnx"),
    }
    with pytest.raises(FingerprintError, match="runtime"):
        source_plan(params, tmp_path, tmp_path, runtime=lambda: {})


def test_broken_runtime_spec_is_controlled_fingerprint_error(monkeypatch):
    def broken(_name) -> Never:
        raise ImportError("broken runtime")

    monkeypatch.setattr("ayris.audio.acoustic_fingerprint.importlib.util.find_spec", broken)
    with pytest.raises(FingerprintError, match="runtime identity"):
        runtime_files()
