"""Небольшой C ABI SpeexDSP. Только линейный AEC, без подавителя near-end речи.

Состояние принадлежит одному EchoCanceller и используется под его блокировкой.
Библиотека загружается лениво, по абсолютному пути; импорт модуля не требует DLL.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import struct
import sys
from pathlib import Path
from typing import Any

from ayris.core.paths import executable_dir


class AecUnavailableError(RuntimeError):
    """Бэкенд не поставлен или не совместим с процессом."""


def library_path() -> Path:
    """Найти поставленную библиотеку; overrides разрешены только абсолютные."""
    override = os.environ.get("AYRIS_SPEEXDSP_LIB", "")
    if override:
        path = Path(override)
        if not path.is_absolute():
            raise AecUnavailableError("AYRIS_SPEEXDSP_LIB должен быть абсолютным путём")
        return path
    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise AecUnavailableError("Поставляемый SpeexDSP поддерживает Windows x64")
    return executable_dir() / "resources" / "native" / "speexdsp" / "libspeexdsp-1.dll"


class SpeexEcho:
    """16-bit LE, один микрофон, независимые interleaved каналы колонок.

    speex_echo_cancellation не добавляет скрытую двухкадровую задержку API
    playback/capture. Сопоставление времён делает вызывающий код. Никакой VAD,
    noise gate или нелинейный residual suppressor здесь не включается.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 10,
        filter_ms: int = 256,
        speakers: int = 4,
        path: Path | None = None,
    ) -> None:
        self._state: int | None = None
        if sample_rate not in {8000, 16000, 32000, 48000}:
            raise ValueError("AEC: неподдерживаемая частота")
        if frame_ms != 10 or not 64 <= filter_ms <= 512 or not 1 <= speakers <= 4:
            raise ValueError("AEC: неверная геометрия кадров/фильтра")
        if sys.byteorder != "little":
            raise AecUnavailableError("AEC ожидает little-endian процесс")
        self.frames = sample_rate * frame_ms // 1000
        self.speakers = speakers
        target = (path or library_path()).resolve()
        if not target.is_file():
            raise AecUnavailableError(f"SpeexDSP не найден: {target}")
        try:
            lib: Any = ctypes.CDLL(str(target))
            pointer = ctypes.POINTER(ctypes.c_int16)
            lib.speex_echo_state_init_mc.argtypes = [ctypes.c_int] * 4
            lib.speex_echo_state_init_mc.restype = ctypes.c_void_p
            lib.speex_echo_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            lib.speex_echo_ctl.restype = ctypes.c_int
            lib.speex_echo_cancellation.argtypes = [ctypes.c_void_p, pointer, pointer, pointer]
            lib.speex_echo_cancellation.restype = None
            lib.speex_echo_state_reset.argtypes = [ctypes.c_void_p]
            lib.speex_echo_state_reset.restype = None
            lib.speex_echo_state_destroy.argtypes = [ctypes.c_void_p]
            lib.speex_echo_state_destroy.restype = None
        except (OSError, AttributeError) as exc:
            raise AecUnavailableError(f"SpeexDSP не загружен: {exc}") from exc
        self._lib = lib
        self._state = lib.speex_echo_state_init_mc(
            self.frames, sample_rate * filter_ms // 1000, 1, speakers
        )
        if not self._state:
            raise AecUnavailableError("SpeexDSP не выделил состояние")
        rate = ctypes.c_int(sample_rate)
        if lib.speex_echo_ctl(self._state, 24, ctypes.byref(rate)) != 0:
            self.close()
            raise AecUnavailableError("SpeexDSP не принял частоту дискретизации")
        actual = ctypes.c_int()
        if (
            lib.speex_echo_ctl(self._state, 25, ctypes.byref(actual)) != 0
            or actual.value != rate.value
        ):
            self.close()
            raise AecUnavailableError("SpeexDSP вернул неверную частоту дискретизации")
        self._capture_type = ctypes.c_int16 * self.frames
        self._render_type = ctypes.c_int16 * (self.frames * speakers)
        self._output = self._capture_type()

    def process(self, capture: bytes, render: bytes) -> bytes:
        """Обработать ровно 10 мс. Размеры проверяются до входа в native-код."""
        if self._state is None:
            raise RuntimeError("AEC закрыта")
        if len(capture) != self.frames * 2 or len(render) != self.frames * self.speakers * 2:
            raise ValueError("AEC: неверный размер PCM")
        self._lib.speex_echo_cancellation(
            self._state,
            self._capture_type.from_buffer_copy(capture),
            self._render_type.from_buffer_copy(render),
            self._output,
        )
        return bytes(self._output)

    def reset(self) -> None:
        """Забыть адаптацию после разрыва временной шкалы."""
        if self._state is not None:
            self._lib.speex_echo_state_reset(self._state)

    def close(self) -> None:
        """Освободить состояние ровно один раз."""
        if self._state is not None:
            state = self._state
            self._state = None
            self._lib.speex_echo_state_destroy(state)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def resampler(self, source_rate: int, channels: int) -> SpeexResampler:
        """Преобразователь эталона с антиалиасингом на частоту AEC."""
        return SpeexResampler(self._lib, source_rate, self.frames * 100, channels)


class SpeexResampler:
    """Stateful bandlimited resampler, без NumPy и импорта тяжёлых wrappers."""

    def __init__(self, lib: Any, source_rate: int, target_rate: int, channels: int) -> None:
        self._state: int | None = None
        self._lib = lib
        self._channels = channels
        self._ratio = target_rate / source_rate
        pointer = ctypes.POINTER(ctypes.c_int16)
        length = ctypes.POINTER(ctypes.c_uint32)
        lib.speex_resampler_init.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.speex_resampler_init.restype = ctypes.c_void_p
        lib.speex_resampler_process_interleaved_int.argtypes = [
            ctypes.c_void_p,
            pointer,
            length,
            pointer,
            length,
        ]
        lib.speex_resampler_process_interleaved_int.restype = ctypes.c_int
        lib.speex_resampler_skip_zeros.argtypes = [ctypes.c_void_p]
        lib.speex_resampler_skip_zeros.restype = ctypes.c_int
        lib.speex_resampler_get_input_latency.argtypes = [ctypes.c_void_p]
        lib.speex_resampler_get_input_latency.restype = ctypes.c_uint32
        lib.speex_resampler_destroy.argtypes = [ctypes.c_void_p]
        lib.speex_resampler_destroy.restype = None
        error = ctypes.c_int()
        self._state = lib.speex_resampler_init(
            channels, source_rate, target_rate, 5, ctypes.byref(error)
        )
        if not self._state or error.value:
            self.close()
            raise AecUnavailableError(f"Speex resampler: код {error.value}")
        lib.speex_resampler_skip_zeros(self._state)
        self._tail_frames = int(lib.speex_resampler_get_input_latency(self._state)) + 2

    def process(self, pcm: bytes) -> bytes:
        """Потребить весь вход; первые миллисекунды ждут FIR lookahead."""
        if not self._state or not pcm or len(pcm) % (2 * self._channels):
            raise ValueError("Resampler: неверный PCM или закрытое состояние")
        count = len(pcm) // (2 * self._channels)
        capacity = int(count * self._ratio) + 256
        input_size = ctypes.c_uint32(count)
        output_size = ctypes.c_uint32(capacity)
        output = (ctypes.c_int16 * (capacity * self._channels))()
        error = self._lib.speex_resampler_process_interleaved_int(
            self._state,
            (ctypes.c_int16 * (count * self._channels)).from_buffer_copy(pcm),
            ctypes.byref(input_size),
            output,
            ctypes.byref(output_size),
        )
        if error or input_size.value != count:
            raise RuntimeError(f"Speex resampler не потребил PCM: {error}")
        return bytes(output)[: output_size.value * self._channels * 2]

    def finish(self) -> bytes:
        """FIR хвост с нулевым продолжением; вызывающий обрезает по input_end.

        skip_zeros убирает начальную задержку из временной шкалы samples,
        но доставка первых samples ждёт lookahead. Это покрывает holdback.
        """
        return self.process(bytes(self._tail_frames * self._channels * 2))

    def close(self) -> None:
        """Освободить native state."""
        if self._state is not None:
            state = self._state
            self._state = None
            self._lib.speex_resampler_destroy(state)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
