"""Проверяемые метаданные фактического аудиотракта, без PCM и COM в IPC."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True, slots=True)
class StreamRoute:
    """Наблюдение одного stream; fingerprint не содержит временный stream_id."""

    stream_id: str
    fingerprint: str
    revision: int
    observed_at: float
    sample_rate: int
    channels: int
    sample_format: str
    raw: bool
    reason: str

    def verified(self, now: float | None = None) -> bool:
        """Старое наблюдение и неизвестная обработка не дают права на full duplex."""
        now = time.perf_counter() if now is None else now
        return (
            self.raw is True
            and self.reason == "reported_effects_off"
            and len(self.stream_id) == 32
            and len(self.fingerprint) == 64
            and all(char in "0123456789abcdef" for char in self.stream_id + self.fingerprint)
            and 0 <= now - self.observed_at <= 0.5
        )

    @property
    def identity(self) -> tuple[str, int, int, str, bool]:
        """Уровни/DSP/endpoint и фактический формат, пригодные для сравнения проб."""
        return (self.fingerprint, self.sample_rate, self.channels, self.sample_format, self.raw)

    @classmethod
    def decode(cls, value: Any) -> StreamRoute | None:
        """Строгая граница IPC; отсутствие metadata совместимо со старым AEC off."""
        if value is None:
            return None
        if not isinstance(value, dict) or set(value) != {item.name for item in fields(cls)}:
            raise ValueError("route: неверные метаданные")
        for key, length in (("stream_id", 32), ("fingerprint", 64)):
            text = value.get(key)
            if (
                not isinstance(text, str)
                or (key == "stream_id" and not text)
                or (
                    text
                    and (
                        len(text) != length or any(char not in "0123456789abcdef" for char in text)
                    )
                )
            ):
                raise ValueError(f"route: неверное поле {key}")
        for key, lower, upper in (
            ("revision", 0, 2**31 - 1),
            ("sample_rate", 8000, 192000),
            ("channels", 1, 128),
        ):
            number = value.get(key)
            if type(number) is not int or not lower <= number <= upper:
                raise ValueError(f"route: неверное поле {key}")
        observed = value.get("observed_at")
        if (
            not isinstance(observed, int | float)
            or type(observed) not in (int, float)
            or not math.isfinite(observed)
            or not 0 <= observed < 1e12
        ):
            raise ValueError("route: неверное время")
        reason = value.get("reason")
        if (
            type(value.get("raw")) is not bool
            or value.get("sample_format") not in ("int16", "float32")
            or not isinstance(reason, str)
            or not reason
            or len(reason) > 80
        ):
            raise ValueError("route: неверный формат")
        return cls(**value)


def raw_settings(sd: Any, index: int) -> Any:
    """WASAPI RAW без обработки Windows; MME не превращается в RAW настройкой."""
    devices = sd.query_devices()
    hosts = sd.query_hostapis()
    host = hosts[devices[index]["hostapi"]]
    if "wasapi" not in str(host["name"]).casefold():
        raise ValueError("Для эхокомпенсации выберите устройство WASAPI")
    settings = sd.WasapiSettings()
    settings._streaminfo.streamOption = sd._lib.eStreamOptionRaw
    return settings
