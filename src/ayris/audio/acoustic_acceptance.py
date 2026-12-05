"""Локальная функциональная приёмка конкретного аудиотракта.

Запись создаёт диагностический сценарий после настоящего double-talk.
Наличие DLL, синтетический smoke и флаг конфигурации её не заменяют.
В callback читается только память; файл загружается при запуске/configure.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ayris.audio.acoustic_fingerprint import (
    FileResolver,
    FingerprintGuard,
    manifest_digest,
    tested_plan,
    valid_manifest,
)
from ayris.audio.aec_webrtc import BACKEND

PROTOCOL = "headphones-functional-v2"
RECEIPT_NAME = "acoustic-acceptance.json"
_CONFIG_KEYS = (
    "device",
    "sample_rate",
    "frame_ms",
    "gain",
    "denoise",
    "vad_threshold",
    "vad_aggressiveness",
    "endpoint_profile",
    "silence_ms",
    "max_utterance_sec",
    "aec",
    "driver_aec",
    "aec_filter_ms",
    "aec_alignment_ms",
    "aec_holdback_ms",
    "noise_floor_db",
    "wake_enabled",
    "wake_engine",
    "wake_debounce_ms",
    "wake_phrases",
    "wake_options",
    "mic_mode",
    "listen_window_sec",
    "music_model",
    "output_device",
    "tts_volume",
    "tts_engine",
    "tts_voice",
    "tts_speed",
    "tts_pitch",
    "tts_threads",
    "stt_threads",
    "gpu",
    "stt_identity",
)


def config_digest(params: Mapping[str, Any]) -> str:
    """Только параметры сигнала/распознавания, без credentials и временных путей."""
    value = {key: params.get(key) for key in _CONFIG_KEYS}
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _route(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 5
        and _digest(value[0])
        and type(value[1]) is int
        and 8000 <= value[1] <= 192000
        and type(value[2]) is int
        and 1 <= value[2] <= 128
        and value[3] in ("int16", "float32")
        and value[4] is True
    )


def evidence_passed(evidence: Any) -> bool:
    """Фиксированные функциональные критерии, пригодные и при эхе ниже шума.

    Каждый double-talk — произнесённая человеком полная новая команда через
    штатные wake/verifier/PCM handoff/STT. Числа нельзя вывести из replay.
    """
    if not isinstance(evidence, dict):
        return False
    checks = (
        evidence.get("live_human_speech") is True,
        evidence.get("headphones_on_desk_confirmed") is True,
        evidence.get("routes_stable") is True,
        evidence.get("negative_control_detected") is True,
    )
    counts = {
        "near_only_commands": 2,
        "double_talk_commands": 3,
        "complete_commands": 3,
        "followup_commands": 1,
        "false_interruptions": 0,
        "stale_playback": 0,
        "dropped_blocks": 0,
    }
    latency = evidence.get("stop_after_detection_ms")
    duration = evidence.get("echo_only_seconds")
    return (
        all(checks)
        and all(
            type(evidence.get(key)) is int and evidence[key] == expected
            for key, expected in counts.items()
        )
        and (
            isinstance(duration, int | float)
            and type(duration) in (int, float)
            and math.isfinite(duration)
            and duration >= 20
            and isinstance(latency, list)
            and len(latency) == 3
            and all(
                type(item) in (int, float) and math.isfinite(item) and 0 <= item <= 500
                for item in latency
            )
        )
    )


def write_receipt(
    destination: Path,
    *,
    params: Mapping[str, Any],
    runtime_digest: str,
    capture: list[Any],
    tts: list[Any],
    evidence: Mapping[str, Any],
    report_sha256: str,
    tract_manifest: Mapping[str, Any],
) -> None:
    """Атомарная запись только после функциональной акустической приёмки."""
    if (
        not evidence_passed(dict(evidence))
        or not _route(capture)
        or not _route(tts)
        or not _digest(runtime_digest)
        or not _digest(report_sha256)
        or not valid_manifest(dict(tract_manifest))
    ):
        raise ValueError("Акустическая приёмка не пройдена")
    value = {
        "protocol": PROTOCOL,
        "backend": BACKEND,
        "runtime_digest": runtime_digest,
        "config_digest": config_digest(params),
        "capture": capture,
        "tts": tts,
        "evidence": dict(evidence),
        "report_sha256": report_sha256,
        "tract_manifest": dict(tract_manifest),
        "tract_digest": manifest_digest(tract_manifest),
        "accepted_at": time.time(),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


class AcousticAcceptance:
    """Допуск отзывается при несовпадении тракта и на каждом непроверенном кадре.

    Переоткрытие того же устройства допускается: stream_id временный, а
    fingerprint включает endpoint, реальные уровни и Windows effects. Смена
    места наушников не наблюдаема программно и требует повторной пробы.
    """

    def __init__(
        self,
        *,
        resolver: Callable[[Mapping[str, Any], Path], FileResolver] = tested_plan,
    ) -> None:
        self._receipt: dict[str, Any] = {}
        self._resolver = resolver
        self._fingerprint = FingerprintGuard()
        self._epoch = 0
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()

    def revoke(self) -> None:
        """Изменение runtime-параметров требует повторной загрузки допуска."""
        with self._lock:
            self._epoch += 1
            self._receipt = {}
            self._fingerprint.revoke()

    def close(self) -> None:
        """Остановить файловый monitor вместе с audio worker."""
        self.revoke()
        self._fingerprint.close()

    def load(self, path: Path, params: Mapping[str, Any]) -> None:
        with self._load_lock:
            with self._lock:
                self._epoch += 1
                epoch = self._epoch
                self._receipt = {}
            self._fingerprint.close()
            self._load(path, params, epoch)

    def _load(self, path: Path, params: Mapping[str, Any], epoch: int) -> None:
        try:
            if path.stat().st_size > 1048576:
                return
            value = json.loads(path.read_text(encoding="utf-8"))
            if (
                isinstance(value, dict)
                and value.get("protocol") == PROTOCOL
                and value.get("backend") == BACKEND
                and value.get("config_digest") == config_digest(params)
                and _digest(value.get("runtime_digest"))
                and _digest(value.get("report_sha256"))
                and _route(value.get("capture"))
                and _route(value.get("tts"))
                and evidence_passed(value.get("evidence"))
                and valid_manifest(value.get("tract_manifest"))
                and _digest(value.get("tract_digest"))
                and value["tract_digest"] == manifest_digest(value["tract_manifest"])
            ):
                resolver = self._resolver(params, path.parent)
                if self._fingerprint.load(resolver, value["tract_manifest"]):
                    with self._lock:
                        if epoch != self._epoch:
                            self._fingerprint.revoke()
                        else:
                            self._receipt = value
        except (OSError, ValueError, TypeError):
            return

    def permits(self, aec: Mapping[str, Any], routes: Mapping[str, Any]) -> bool:
        value = self._receipt
        if (
            not value
            or not self._fingerprint.valid()
            or aec.get("backend") != BACKEND
            or aec.get("state") != "active"
            or aec.get("runtime_digest") != value["runtime_digest"]
            or routes.get("problem") != ""
            or routes.get("capture") != value["capture"]
        ):
            return False
        sources = routes.get("sources")
        if not isinstance(sources, dict):
            return False
        for name in ("tts", "ym"):
            source = sources.get(name)
            if not isinstance(source, dict) or type(source.get("active")) is not bool:
                return False
            # Первая приёмка проверяет TTS. Пока YM играет, голосовой duplex
            # не допускается без отдельного музыкального протокола.
            if source["active"] and (name != "tts" or source.get("identity") != value["tts"]):
                return False
        return True
