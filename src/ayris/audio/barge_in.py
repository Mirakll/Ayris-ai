"""Доступность голосового перебивания по состоянию микрофона и вывода."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from ayris.audio.aec_webrtc import BACKEND


@runtime_checkable
class BargeInControl(Protocol):
    """Только чтение состояния уже работающего аудиопроцесса."""

    def is_ready(self, name: str) -> bool: ...

    def call_sync(self, worker: str, method: str, params: Any = None, **kwargs: Any) -> Any: ...


def _unavailable(reason: str, detail: str) -> dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
        "message": f"Голосовое перебивание недоступно: {detail}. Используйте PTT.",
        "fallback": "ptt",
        "requires_address": True,
    }


def runtime_status(control: object) -> dict[str, Any]:
    """Общий статус обоих UI; вызывать вне GUI-потока, без запуска worker."""
    try:
        if not isinstance(control, BargeInControl) or not control.is_ready("audio"):
            return _unavailable("worker_unavailable", "аудиопроцесс не готов")
        status = control.call_sync("audio", "status", {}, timeout=2.0, autostart=False)
        if not isinstance(status, dict) or status.get("running") is not True:
            return _unavailable("capture_unavailable", "микрофон не готов")
        result = status.get("barge_in")
        if (
            not isinstance(result, dict)
            or type(result.get("available")) is not bool
            or not isinstance(result.get("reason"), str)
            or not result["reason"]
            or not isinstance(result.get("message"), str)
            or not result["message"].strip()
            or result.get("fallback") != "ptt"
            or result.get("requires_address") is not True
            or result["available"] != (result["reason"] == "ready")
        ):
            return _unavailable("status_invalid", "доступность не подтверждена")
        return {
            key: result[key]
            for key in ("available", "reason", "message", "fallback", "requires_address")
        }
    except Exception:
        return _unavailable("status_error", "не удалось получить состояние микрофона")


def capability(
    aec: Mapping[str, Any],
    *,
    capture_ready: bool,
    wake_ready: bool,
    verifier_ready: bool,
    voice_enabled: bool = True,
    muted: bool = False,
    diagnostic: bool = False,
    allow_music: bool = False,
) -> dict[str, Any]:
    """Допуск проверяется и до candidate, и после независимой проверки имени."""
    reason = "ready"
    detail = "Голосовое перебивание доступно после обращения по имени."
    backend = aec.get("backend")
    if backend not in {"speexdsp-1.2.1", BACKEND}:
        reason, detail = "backend_unavailable", "backend AEC недоступен"
    elif backend == BACKEND and aec.get("route_problem") != "":
        route_problem = aec.get("route_problem")
        reason = "route_unverified"
        detail = {
            "capture_route_unverified": "не удалось подтвердить RAW-режим микрофона",
            "render_route_unverified": "не удалось подтвердить RAW-режим воспроизведения",
        }.get(str(route_problem), "фактический RAW-тракт не подтверждён")
    elif backend == "speexdsp-1.2.1" and aec.get("driver_aec") != "off":
        reason, detail = "driver_aec_not_off", "AEC драйвера не подтверждён как выключенный"
    elif backend != BACKEND and aec.get("physical_acceptance") is not True:
        reason, detail = "physical_acceptance_missing", "акустическая приёмка AEC не пройдена"
    elif not capture_ready:
        reason, detail = "capture_unavailable", "микрофон не готов"
    elif muted or not voice_enabled:
        reason, detail = "microphone_blocked", "голосовой ввод выключен"
    elif not wake_ready:
        reason, detail = "wake_unavailable", "детектор имени не готов"
    elif not verifier_ready:
        reason, detail = "verifier_unavailable", "независимая проверка имени не готова"
    elif aec.get("state") != "active":
        reason, detail = "reference_unavailable", "не получен полный эталон воспроизведения"
    else:
        sources = aec.get("sources")
        if not isinstance(sources, Mapping) or any(
            not isinstance(sources.get(name), Mapping) or sources[name].get("unknown") is not False
            for name in ("tts", "ym")
        ):
            reason, detail = "reference_unavailable", "эталон воспроизведения неизвестен"
        elif not allow_music and backend == BACKEND and sources["ym"].get("ended") is not True:
            reason, detail = "music_active", "музыка воспроизводится одновременно с ответом"
    available = reason == "ready"
    if available and diagnostic:
        detail = "Идёт ограниченная диагностическая проба голосового перебивания."
    return {
        "available": available,
        "reason": reason,
        "message": (
            detail if available else f"Голосовое перебивание недоступно: {detail}. Используйте PTT."
        ),
        "fallback": "ptt",
        "requires_address": True,
    }
