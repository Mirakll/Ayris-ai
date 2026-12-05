"""WebRTC AEC3: 10 мс PCM, четыре независимых канала эталона.

Включено подавление остаточного эха. NS, AGC и отдельный HPF выключены.
Допуск голосового управления проверяется отдельно от успешного вызова DSP.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

from ayris.audio.aec_native import AecUnavailableError, SpeexResampler, library_path
from ayris.core.paths import executable_dir

BACKEND = "webrtc-aec3-2.1-abi1"
# AEC3 WOLA analysis/synthesis задерживает near-end на два блока по 64 samples.
# Это задержка алгоритма, не величина задержки акустического эха.
PROCESS_DELAY_SAMPLES = 128
RUNTIME_FILES = frozenset({"libayris-aec3.dll", "LICENSE", "ayris_aec3.cpp"})
SOURCE_SHA256 = "f03a3ce3f45bf15a04a8504d0f692a651180ca2d3171bd9f3de0516e5f2b8360"


def validate_runtime(folder: Path) -> dict[str, str]:
    """Одинаковая проверка комплекта для Python, frozen-приложения и сборки."""
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or type(manifest.get("schema")) is not int
            or manifest["schema"] != 1
            or manifest.get("backend") != BACKEND
            or not isinstance(manifest.get("source"), dict)
            or manifest["source"].get("sha256") != SOURCE_SHA256
            or not isinstance(manifest.get("build"), dict)
            or manifest["build"].get("target") != "x86_64-windows-gnu"
        ):
            raise ValueError("несовместимый manifest")
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != RUNTIME_FILES:
            raise ValueError("неверный состав runtime")
        for name, digest in files.items():
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f"не совпадает SHA256: {name}")
        return dict(files)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AecUnavailableError(f"WebRTC AEC3: повреждён runtime: {exc}") from exc


def runtime_path() -> Path:
    """Использовать только поставленный runtime, проверенный по manifest."""
    if sys.platform != "win32" or struct.calcsize("P") != 8 or sys.byteorder != "little":
        raise AecUnavailableError("WebRTC AEC3 поддерживает Windows x64")
    folder = executable_dir() / "resources/native/webrtc"
    validate_runtime(folder)
    return folder / "libayris-aec3.dll"


class WebRtcEcho:
    """C ABI с проверкой размеров до native-вызова; состояние одного capture."""

    def __init__(self, *, speakers: int = 4, delay_ms: int = 60, filter_ms: int = 256) -> None:
        self._state: int | None = None
        if not 1 <= speakers <= 4 or not 0 <= delay_ms <= 120 or not 64 <= filter_ms <= 512:
            raise ValueError("AEC3: неверная геометрия")
        self.speakers = speakers
        self.frames = 160
        self.runtime_digest = ""
        try:
            path = runtime_path()
            resample_path = library_path().resolve()
            self.runtime_digest = hashlib.sha256(
                path.read_bytes() + resample_path.read_bytes()
            ).hexdigest()
            lib: Any = ctypes.CDLL(str(path))
            pointer = ctypes.POINTER(ctypes.c_int16)
            lib.ayris_aec3_abi_version.argtypes = []
            lib.ayris_aec3_abi_version.restype = ctypes.c_int
            if lib.ayris_aec3_abi_version() != 1:
                raise AecUnavailableError("AEC3: несовместимый ABI")
            lib.ayris_aec3_create.argtypes = [ctypes.c_int] * 3
            lib.ayris_aec3_create.restype = ctypes.c_void_p
            lib.ayris_aec3_process.argtypes = [
                ctypes.c_void_p,
                pointer,
                ctypes.c_int,
                pointer,
                ctypes.c_int,
                pointer,
            ]
            lib.ayris_aec3_process.restype = ctypes.c_int
            lib.ayris_aec3_reset.argtypes = [ctypes.c_void_p]
            lib.ayris_aec3_reset.restype = ctypes.c_int
            lib.ayris_aec3_destroy.argtypes = [ctypes.c_void_p]
            lib.ayris_aec3_destroy.restype = None
            # Из Speex нужна только антиалиасинговая конвертация эталона.
            self._resample_lib: Any = ctypes.CDLL(str(resample_path))
        except (OSError, AttributeError) as exc:
            raise AecUnavailableError(f"AEC3 не загружен: {exc}") from exc
        self._lib = lib
        self._state = lib.ayris_aec3_create(speakers, delay_ms, 0)
        if not self._state:
            raise AecUnavailableError("AEC3 не выделил состояние")
        self._capture_type = ctypes.c_int16 * self.frames
        self._render_type = ctypes.c_int16 * (self.frames * speakers)
        self._output = self._capture_type()

    def process(self, capture: bytes, render: bytes) -> bytes:
        """Обработать ровно один кадр без изменения его длины."""
        if not self._state:
            raise RuntimeError("AEC3 закрыта")
        if len(capture) != 320 or len(render) != 320 * self.speakers:
            raise ValueError("AEC3: неверный размер PCM")
        error = self._lib.ayris_aec3_process(
            self._state,
            self._capture_type.from_buffer_copy(capture),
            self.frames,
            self._render_type.from_buffer_copy(render),
            self.frames,
            self._output,
        )
        if error:
            raise RuntimeError(f"AEC3: ошибка обработки {error}")
        return bytes(self._output)

    def reset(self) -> None:
        """Сбросить фильтр после разрыва reference или capture."""
        if self._state and self._lib.ayris_aec3_reset(self._state):
            raise RuntimeError("AEC3: ошибка сброса")

    def resampler(self, source_rate: int, channels: int) -> SpeexResampler:
        """Непрерывно конвертировать эталон на частоту AEC."""
        return SpeexResampler(self._resample_lib, source_rate, 16000, channels)

    def close(self) -> None:
        """Идемпотентное освобождение native-состояния."""
        if self._state:
            state, self._state = self._state, None
            self._lib.ayris_aec3_destroy(state)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
