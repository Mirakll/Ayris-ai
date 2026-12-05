"""Подтверждение порогов для обоих UI. RPC вызывается только вне GUI-потока."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ayris.core.config import AudioInputConfig

ENDPOINT_FIELDS = frozenset({"endpoint_profile", "silence_ms", "max_utterance_sec"})
ENDPOINT_PATHS = frozenset(f"voice.audio_input.{field}" for field in ENDPOINT_FIELDS)
PROFILE_LABELS = {
    "command": "Короткая команда",
    "normal": "Обычная речь",
    "dictation": "Диктовка",
    "custom": "Свой",
}


@runtime_checkable
class EndpointControl(Protocol):
    """Супервизор без неявного запуска выключенного аудиопроцесса."""

    def is_ready(self, name: str) -> bool: ...

    def call_sync(self, worker: str, method: str, params: Any = None, **kwargs: Any) -> Any: ...


def endpoint_values(config: AudioInputConfig) -> dict[str, Any]:
    """Только сохраняемые поля окончания реплики, без соседних настроек."""
    return {field: getattr(config, field) for field in ENDPOINT_FIELDS}


def endpoint_status(
    config: AudioInputConfig, control: object, *, retry: bool = False
) -> dict[str, Any]:
    """Сравнить сохранённое с атомарным снимком воркера, включая custom-пороги."""
    desired = asdict(config.endpoint_rules)
    result: dict[str, Any] = {
        "saved": endpoint_values(config),
        "desired": desired,
        "actual": None,
        "pending": None,
        "state": "unavailable",
        "message": "Аудиопроцесс недоступен. Сохранённый профиль применится при запуске.",
        "can_retry": False,
    }
    try:
        if not isinstance(control, EndpointControl) or not control.is_ready("audio"):
            return result
        result["can_retry"] = True
        status = control.call_sync(
            "audio",
            "endpoint",
            endpoint_values(config) if retry else {},
            timeout=2.0,
            autostart=False,
        )
        if not isinstance(status, dict) or not status.get("running"):
            return result
        actual, pending = status.get("actual"), status.get("pending")
        result.update(actual=actual, pending=pending)
        if actual == desired and pending is None:
            result.update(state="applied", message="Сохранено и применяется.", can_retry=False)
        elif pending == desired:
            result.update(
                state="pending",
                message="Сохранено. Применится после текущей реплики.",
                can_retry=False,
            )
        else:
            result.update(
                state="mismatch", message="Сохранено. Применение не подтверждено — повторите его."
            )
        if isinstance(actual, dict):
            label = PROFILE_LABELS.get(str(actual.get("profile")), "Неизвестный профиль")
            result["message"] += (
                f" Сейчас: {label}, пауза {actual.get('silence_ms')} мс, "
                f"запись до {float(actual.get('max_utterance_ms', 0)) / 1000:g} с."
            )
    except Exception:
        result.update(
            state="error", message="Не удалось подтвердить применение. Повторите попытку."
        )
    return result
