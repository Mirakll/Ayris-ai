"""Fingerprint реально испытанного voice-тракта; capture читает только память."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import os
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from inspect import signature
from pathlib import Path
from typing import Any, ClassVar

SCHEMA = "voice-tract-sha256-v1"
POLL_SECONDS = 1.0
LEASE_SECONDS = 5.0
_CHUNK = 1024 * 1024

# Только тракт, участвующий в tested wake/PCM handoff/STT/TTS/follow-up.
# Невыбранные движки, UI, музыка и установка моделей сюда не входят.
VOICE_SOURCE_FILES = (
    "__init__.py",
    "audio/__init__.py",
    "audio/acoustic_acceptance.py",
    "audio/acoustic_fingerprint.py",
    "audio/aec.py",
    "audio/aec_native.py",
    "audio/aec_route.py",
    "audio/aec_webrtc.py",
    "audio/barge_in.py",
    "audio/calibration.py",
    "audio/capture.py",
    "audio/clock.py",
    "audio/denoise.py",
    "audio/devices.py",
    "audio/endpoint_runtime.py",
    "audio/endpointing.py",
    "audio/render_reference.py",
    "audio/ring_buffer.py",
    "audio/segmenter.py",
    "audio/vad.py",
    "audio/wasapi_route.py",
    "audio/worker_source.py",
    "audio/wake_word/__init__.py",
    "audio/wake_word/base.py",
    "audio/wake_word/manager.py",
    "audio/wake_word/openwakeword.py",
    "audio/wake_word/verification.py",
    "audio/wake_word/vosk_music.py",
    "audio/wake_word/vosk_kws.py",
    "audio/stt/__init__.py",
    "audio/stt/base.py",
    "audio/stt/gigaam_engine.py",
    "audio/tts/__init__.py",
    "audio/tts/app_router.py",
    "audio/tts/base.py",
    "audio/tts/cache.py",
    "audio/tts/piper_engine.py",
    "audio/tts/player.py",
    "audio/tts/router.py",
    "audio/tts/sentence_split.py",
    "audio/tts/service.py",
    "core/events.py",
    "core/config.py",
    "core/errors.py",
    "core/models.py",
    "core/paths.py",
    "core/pipeline.py",
    "core/pipeline_app.py",
    "core/pipeline_states.py",
    "core/pipeline_trace.py",
    "core/request_scope.py",
    "core/state.py",
    "core/worker_speech.py",
    "nlu/context.py",
    "nlu/followup.py",
    "nlu/normalize.py",
    "utils/winapi.py",
    "utils/logger.py",
    "workers/audio_worker.py",
    "workers/base.py",
    "workers/manager.py",
    "workers/protocol.py",
    "workers/registry.py",
    "workers/stt_worker.py",
    "workers/tts_worker.py",
)
WAKE_FILES = (
    "embedding_model.onnx",
    "melspectrogram.onnx",
)

FileResolver = Callable[[], Mapping[str, Path]]


class FingerprintError(ValueError):
    """Неполный, изменённый или ненаблюдаемый испытанный тракт."""


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    content = json.dumps(manifest, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def valid_manifest(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {"schema", "files"}:
        return False
    if value.get("schema") != SCHEMA or not isinstance(value.get("files"), dict):
        return False
    files = value["files"]
    return bool(files) and all(
        isinstance(key, str)
        and 0 < len(key) <= 1024
        and isinstance(digest, str)
        and len(digest) == 64
        and all(char in "0123456789abcdef" for char in digest)
        for key, digest in files.items()
    )


@lru_cache(maxsize=1)
def _windows_api() -> tuple[Any, ...]:
    """Windows ChangeTime ловит same-size/same-mtime запись поверх файла.

    st_ctime_ns в Python на Windows — время создания, а не изменения.
    FileBasicInfo.ChangeTime вместе с file ID закрывает этот случай.
    """
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    class BasicInfo(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("creation", ctypes.c_int64),
            ("access", ctypes.c_int64),
            ("write", ctypes.c_int64),
            ("change", ctypes.c_int64),
            ("attributes", ctypes.c_uint32),
        ]

    class FileIdInfo(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("volume", ctypes.c_uint64),
            ("file_id", ctypes.c_ubyte * 16),
        ]

    class StandardInfo(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, Any]]] = [
            ("allocation", ctypes.c_int64),
            ("size", ctypes.c_int64),
            ("links", ctypes.c_uint32),
            ("deleted", ctypes.c_ubyte),
            ("directory", ctypes.c_ubyte),
        ]

    create = kernel.CreateFileW
    create.argtypes = (
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    )
    create.restype = ctypes.c_void_p
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    query.restype = ctypes.c_int
    close = kernel.CloseHandle
    close.argtypes = (ctypes.c_void_p,)
    close.restype = ctypes.c_int
    return create, query, close, BasicInfo, FileIdInfo, StandardInfo


def _windows_identity(path: Path) -> tuple[int, ...]:
    create, query, close, basic_type, identity_type, standard_type = _windows_api()
    handle = create(str(path), 0, 7, None, 3, 0, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_last_error(), "Fingerprint: CreateFileW")
    try:
        basic, identity, standard = basic_type(), identity_type(), standard_type()
        if not query(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
            raise OSError(ctypes.get_last_error(), "Fingerprint: FileBasicInfo")
        if not query(handle, 18, ctypes.byref(identity), ctypes.sizeof(identity)):
            raise OSError(ctypes.get_last_error(), "Fingerprint: FileIdInfo")
        if not query(handle, 1, ctypes.byref(standard), ctypes.sizeof(standard)):
            raise OSError(ctypes.get_last_error(), "Fingerprint: FileStandardInfo")
        if standard.directory or standard.deleted:
            raise FingerprintError("Fingerprint ожидает существующий обычный файл")
        return (
            standard.size,
            basic.creation,
            basic.write,
            basic.change,
            identity.volume,
            *identity.file_id,
        )
    finally:
        close(handle)


def file_signature(path: Path) -> tuple[Any, ...]:
    absolute = path.absolute()
    if os.name == "nt":
        return str(absolute), *_windows_identity(absolute)
    observed = absolute.stat()
    if not stat.S_ISREG(observed.st_mode):
        raise FingerprintError("Fingerprint ожидает обычный файл")
    return (
        str(absolute),
        observed.st_dev,
        observed.st_ino,
        observed.st_size,
        observed.st_mtime_ns,
        observed.st_ctime_ns,
    )


@dataclass(frozen=True)
class Snapshot:
    manifest: dict[str, Any]
    signatures: dict[str, tuple[Any, ...]]

    @property
    def digest(self) -> str:
        return manifest_digest(self.manifest)


class DigestCache:
    """Память одного lifecycle; SHA256 не перечитывает неизменную тяжёлую модель."""

    def __init__(self) -> None:
        self._values: dict[tuple[Any, ...], str] = {}

    def digest(self, path: Path, signature: tuple[Any, ...], *, cold: bool) -> str:
        if not cold and signature in self._values:
            return self._values[signature]
        value = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(_CHUNK):
                value.update(chunk)
        if file_signature(path) != signature:
            raise FingerprintError("Файл изменился во время SHA256")
        result = value.hexdigest()
        self._values[signature] = result
        return result


def _catalog(resolver: FileResolver) -> dict[str, Path]:
    result = dict(resolver())
    if not result or any(
        not isinstance(key, str) or not isinstance(path, Path) for key, path in result.items()
    ):
        raise FingerprintError("Пустой или некорректный состав тракта")
    return result


def snapshot(resolver: FileResolver, cache: DigestCache, *, cold: bool = False) -> Snapshot:
    files = _catalog(resolver)
    signatures = {key: file_signature(path) for key, path in files.items()}
    digests = {key: cache.digest(path, signatures[key], cold=cold) for key, path in files.items()}
    after = _catalog(resolver)
    after_signatures = {key: file_signature(path) for key, path in after.items()}
    if signatures != after_signatures:
        raise FingerprintError("Состав тракта изменился во время SHA256")
    return Snapshot({"schema": SCHEMA, "files": dict(sorted(digests.items()))}, signatures)


def _members(root: Path, include: Callable[[Path], bool]) -> dict[str, Path]:
    """scandir читает membership без Path.stat для каждого промежуточного узла."""
    files: dict[str, Path] = {}
    pending = [(root, Path())]
    while pending:
        directory, relative_root = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                relative = relative_root / entry.name
                if not include(relative):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    pending.append((Path(entry.path), relative))
                elif entry.is_file():
                    files[relative.as_posix()] = Path(entry.path)
                elif entry.is_symlink():
                    raise FingerprintError("Symlink в каталоге runtime/model не поддерживается")
    return files


def runtime_files(
    *, wake_engine: str = "openwakeword", tts_engine: str = "piper"
) -> dict[str, Path]:
    """Только Python и зависимости выбранного CPU audio-тракта; без импорта моделей.

    Не хэшируем UI/LLM/site-packages целиком. Для зависимостей нужны executable
    code/native файлы; для Piper также фактические espeak phonemization data.
    """
    files = {"python/executable": Path(sys.executable)}
    base = Path(sys.base_prefix)
    for name in (
        "python.exe",
        "python3.dll",
        f"python{sys.version_info.major}{sys.version_info.minor}.dll",
    ):
        path = base / name
        if path.is_file():
            files[f"python/{name}"] = path
    packages = (
        "sounddevice",
        "_sounddevice",
        "_sounddevice_data",
        "cffi",
        "_cffi_backend",
        "numpy",
        "openwakeword" if wake_engine == "openwakeword" else "vosk",
        "onnx_asr",
        "onnxruntime",
        *(("torch", "scipy") if tts_engine == "silero" else ("piper",)),
    )
    suffixes = {".py", ".pyd", ".dll", ".so"}
    for name in packages:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError) as exc:
            raise FingerprintError(f"Неполный runtime identity для {name}") from exc
        if spec is None or not spec.origin or spec.origin in ("built-in", "frozen"):
            raise FingerprintError(f"Нет runtime identity для {name}")
        origin = Path(spec.origin)
        if not spec.submodule_search_locations:
            files[f"{name}/{origin.name}"] = origin
            continue
        root = origin.parent

        def selected(relative: Path, name: str = name) -> bool:
            if any(
                part in {"__pycache__", "tests", "test", "benchmarks"} for part in relative.parts
            ):
                return False
            first = relative.parts[0]
            if name == "numpy" and first in {
                "f2py",
                "_pyinstaller",
                "doc",
                "testing",
                "array_api",
            }:
                return False
            if (
                name == "onnxruntime"
                and len(relative.parts) > 1
                and first not in {"capi", "experimental"}
            ):
                return False
            if name == "openwakeword" and first in {"train.py", "data.py", "resources"}:
                return False
            return not (
                name == "piper"
                and len(relative.parts) > 1
                and first not in {"espeak-ng-data", "tashkeel"}
            )

        for relative_name, path in _members(root, selected).items():
            relative = Path(relative_name)
            data = name == "piper" and relative.parts[0] == "espeak-ng-data"
            features = name == "onnx_asr" and relative_name == "preprocessors/data/fbanks.npz"
            if path.suffix.lower() in suffixes or ".so." in path.name or data or features:
                files[f"{name}/{relative_name}"] = path
        libs = root.parent / f"{name}.libs"
        if libs.is_dir():
            files.update(
                {
                    f"{name}.libs/{relative}": path
                    for relative, path in _members(libs, lambda _: True).items()
                }
            )
    return files


def source_plan(
    params: Mapping[str, Any],
    profile_root: Path,
    package_root: Path,
    *,
    runtime: FileResolver | None = None,
) -> FileResolver:
    """Один resolver для activation и worker; absolute test-profile пути не хэшируются.

    Runtime files передаёт подготовка: Python executable/runtime и реально
    используемые audio dependencies. Неполный runtime manifest не выдаёт v2.
    Этот конкретный протокол проверяет OWW/Vosk/GigaAM и выбранный локальный TTS.
    """
    stt = params.get("stt_identity")
    options = params.get("wake_options")
    wake_engine = params.get("wake_engine")
    tts_engine = params.get("tts_engine")
    if (
        params.get("aec") != "webrtc"
        or wake_engine not in ("openwakeword", "vosk")
        or tts_engine not in ("piper", "silero")
        or not isinstance(stt, Mapping)
        or stt.get("mode") != "offline"
        or stt.get("engine") != "gigaam"
        or not isinstance(options, Mapping)
    ):
        raise FingerprintError("Тракт не соответствует source headphones protocol")
    stt_root = profile_root / "models/stt"
    tts_root = profile_root / "models/tts"
    stt_model = str(stt.get("model", ""))
    if not stt_model:
        raise FingerprintError("Не выбрана модель GigaAM")
    gigaam = stt_root / stt_model
    vosk = Path(str(options.get("model_path", "")))
    if wake_engine == "vosk" and not vosk.is_absolute():
        raise FingerprintError("Для приёмки Vosk нужен явный абсолютный путь")
    if tts_engine == "silero":
        from ayris.audio.tts.silero_engine import SILERO_VOICES, model_path

        if params.get("tts_voice") not in {name for name, _ in SILERO_VOICES}:
            raise FingerprintError("Неизвестный голос Silero")
    else:
        from ayris.audio.tts.app_router import _resolve_local_voice
        from ayris.audio.tts.piper_engine import _resolve_model_path, find_voice_files

        voice_id = str(params.get("tts_voice", ""))
        if not voice_id:
            raise FingerprintError("Не выбран голос Piper")
    if wake_engine == "openwakeword" and options.get("inference_framework", "onnx") != "onnx":
        raise FingerprintError("Испытанный wake framework — ONNX")
    from ayris.audio.aec_webrtc import runtime_path

    try:
        native = runtime_path().parent
    except (OSError, RuntimeError, ValueError) as exc:
        raise FingerprintError("WebRTC runtime не прошёл identity validation") from exc
    rnnoise: Path | None = None
    rnnoise_override = os.environ.get("AYRIS_RNNOISE_LIB", "")
    if params.get("denoise") == "rnnoise":
        from ayris.audio.denoise import rnnoise_library

        library = rnnoise_library()
        rnnoise = Path(str(getattr(library, "_name", "")))
        if not rnnoise.is_absolute() or not rnnoise.is_file():
            raise FingerprintError("Нет однозначного фактически выбранного RNNoise")

    actual_data = _piper_data(profile_root) if tts_engine == "piper" else None

    def resolve() -> dict[str, Path]:
        selected_sources = tuple(
            name
            for name in VOICE_SOURCE_FILES
            if name != "audio/tts/piper_engine.py" or tts_engine == "piper"
        )
        if tts_engine == "silero":
            selected_sources += ("audio/tts/silero_engine.py",)
        files = {f"source/{name}": package_root / name for name in selected_sources}
        external = dict(
            runtime()
            if runtime is not None
            else runtime_files(wake_engine=str(wake_engine), tts_engine=str(tts_engine))
        )
        if not external:
            raise FingerprintError("Нет runtime manifest")
        external = {
            key: path
            for key, path in external.items()
            if not key.startswith("piper/espeak-ng-data/")
        }
        files.update({f"runtime/{name}": path for name, path in external.items()})
        if actual_data is not None:
            if not (actual_data / "phontab").is_file():
                raise FingerprintError("Нет выбранных фактически читаемых Piper data")
            files.update(
                {
                    f"runtime/piper/espeak-ng-data/{relative}": path
                    for relative, path in _members(actual_data, lambda _: True).items()
                }
            )
        from ayris.audio.aec_native import library_path

        # runtime_path проверяет SHA256 всего native комплекта; monitor читает
        # его files/signatures, не вызывает validation на каждом sweep.
        files["native/speexdsp"] = library_path()
        files.update(
            {
                f"native/webrtc/{name}": native / name
                for name in (
                    "libayris-aec3.dll",
                    "manifest.json",
                    "LICENSE",
                    "ayris_aec3.cpp",
                )
            }
        )
        if rnnoise is not None:
            if os.environ.get("AYRIS_RNNOISE_LIB", "") != rnnoise_override:
                raise FingerprintError("Изменился выбор RNNoise runtime")
            files["native/rnnoise"] = rnnoise
        from ayris.audio.wake_word.verification import gigaam_verifier_model

        verifier = gigaam_verifier_model(stt_root, str(params.get("music_model", stt_model)))
        models = {"stt": gigaam}
        if verifier is not None:
            models["verifier/gigaam"] = verifier
        if wake_engine == "openwakeword":
            if verifier is None:
                raise FingerprintError("Нет GigaAM CTC для проверки слова активации")
            files.update(
                _openwakeword_files(profile_root / "models/wake", params.get("wake_phrases"))
            )
        else:
            if not (vosk / "am").is_dir():
                raise FingerprintError("Нет акустической модели выбранного Vosk KWS")
            models["wake/vosk"] = vosk
        for role, directory in models.items():
            if not directory.is_dir():
                raise FingerprintError("Нет испытанного каталога модели")
            members = {
                f"{role}/{relative}": path
                for relative, path in _members(directory, lambda _: True).items()
            }
            if not members:
                raise FingerprintError("Испытанная модель пуста")
            files.update(members)
        if tts_engine == "silero":
            selected_voice = model_path(tts_root)
            if not selected_voice.is_file():
                raise FingerprintError("Нет Silero model")
            files["tts/model.pt"] = selected_voice
            return files
        from ayris.core.errors import TtsError

        try:
            voice = _resolve_local_voice("piper", voice_id, directory=tts_root)
            model, config = find_voice_files(_resolve_model_path(voice, directory=tts_root))
        except TtsError as exc:
            raise FingerprintError("Не найдены файлы выбранного голоса Piper") from exc
        files["tts/model.onnx"] = model
        files["tts/model-config.json"] = config
        return files

    return resolve


def _openwakeword_files(wake: Path, items: Any) -> dict[str, Path]:
    from ayris.audio.wake_word.base import phrases_from
    from ayris.audio.wake_word.openwakeword import OpenWakeWordEngine
    from ayris.core.errors import WakeWordError

    if not isinstance(items, list) or not all(isinstance(item, Mapping) for item in items):
        raise FingerprintError("Некорректные wake phrases")
    files = {f"wake/{name}": wake / name for name in WAKE_FILES}
    try:
        phrases = phrases_from(items)
    except WakeWordError as exc:
        raise FingerprintError("Не удалось разобрать варианты слова активации") from exc
    selected = {}
    for index, phrase in enumerate(phrases):
        if not phrase.enabled:
            continue
        try:
            model = Path(OpenWakeWordEngine.resolve_model(phrase, wake))
        except WakeWordError:
            # Движок тоже пропускает варианты без модели.
            continue
        if not model.is_file():
            raise FingerprintError("Для приёмки OpenWakeWord нужен локальный файл модели")
        selected[f"wake/phrase-{index}/{model.name}"] = model
    if not selected:
        raise FingerprintError("Нет выбранной модели OpenWakeWord")
    files.update(selected)
    return files


def _piper_data(profile_root: Path) -> Path:
    """Resolve Piper phonemization data only when this engine is selected."""
    from ayris.audio.tts.piper_engine import espeak_data_path

    try:
        piper_spec = importlib.util.find_spec("piper")
        if piper_spec is None or not piper_spec.origin:
            raise FingerprintError("Нет Piper runtime identity")
        from piper import PiperVoice

        if "espeak_data_dir" not in signature(PiperVoice.load).parameters:
            raise FingerprintError("Piper не поддерживает явный espeak data path")
        actual_data = espeak_data_path(
            Path(piper_spec.origin).parent / "espeak-ng-data",
            destinations=(profile_root / "cache", Path(tempfile.gettempdir())),
        )
    except (ImportError, OSError, ValueError, TypeError, AttributeError) as exc:
        raise FingerprintError("Нет однозначных фактически читаемых Piper data") from exc
    if actual_data is None:
        raise FingerprintError("Piper data нужно подготовить до испытания тракта")
    return actual_data


def tested_plan(params: Mapping[str, Any], profile_root: Path) -> FileResolver:
    return source_plan(params, profile_root, Path(__file__).resolve().parents[1])


class FingerprintGuard:
    """Статус обновляет monitor; изменение защёлкивает отзыв до нового load.

    Polling обнаруживает изменение с ограниченной задержкой. Истёкшая lease
    отзывает допуск даже при остановке/зависании monitor; callback не делает IO.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._verdict = (False, 0.0)
        self._event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._epoch = 0

    def valid(self) -> bool:
        valid, deadline = self._verdict
        return valid and time.monotonic() < deadline

    def revoke(self) -> None:
        with self._lock:
            self._epoch += 1
            self._verdict = (False, 0.0)
            if self._event is not None:
                self._event.set()

    def close(self) -> None:
        with self._lock:
            self._epoch += 1
            self._verdict = (False, 0.0)
            if self._event is not None:
                self._event.set()
            thread, self._thread = self._thread, None
            self._event = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def load(self, resolver: FileResolver, expected: Mapping[str, Any]) -> bool:
        # Сброс предыдущей lease и захват epoch одной атомарной операцией:
        # revoke во время холодного SHA256 нельзя потерять новым load.
        with self._lock:
            self._epoch += 1
            epoch = self._epoch
            self._verdict = (False, 0.0)
            if self._event is not None:
                self._event.set()
            previous, self._thread = self._thread, None
            self._event = None
        if previous is not None and previous is not threading.current_thread():
            previous.join(timeout=1.0)
        if not valid_manifest(expected):
            return False
        try:
            initial = snapshot(resolver, DigestCache(), cold=True)
            if initial.manifest != expected:
                return False
        except (OSError, ValueError, TypeError):
            return False
        event = threading.Event()

        def monitor() -> None:
            while not event.wait(POLL_SECONDS):
                observed = time.monotonic()
                try:
                    files = _catalog(resolver)
                    signatures = {key: file_signature(path) for key, path in files.items()}
                    ok = signatures == initial.signatures
                except (OSError, ValueError, TypeError):
                    ok = False
                with self._lock:
                    if epoch != self._epoch or event.is_set():
                        return
                    if (
                        not ok
                        or time.monotonic() >= self._verdict[1]
                        or time.monotonic() - observed >= LEASE_SECONDS
                    ):
                        self._verdict = (False, 0.0)
                        event.set()
                        return
                    self._verdict = (True, observed + LEASE_SECONDS)

        with self._lock:
            if epoch != self._epoch:
                return False
            self._event = event
            self._verdict = (True, time.monotonic() + LEASE_SECONDS)
            self._thread = threading.Thread(
                target=monitor, name="ayris-acoustic-fingerprint", daemon=True
            )
            self._thread.start()
        return True
