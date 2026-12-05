"""Явные профили конца реплики: общие значения для UI, воркера и deadline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

EndpointProfile = Literal["command", "normal", "dictation", "custom"]


@dataclass(frozen=True, slots=True)
class EndpointRules:
    """Минимум считается по речевым кадрам, максимум — по всему PCM с pre-roll."""

    profile: EndpointProfile
    silence_ms: int
    min_speech_ms: int
    max_utterance_ms: int

    @property
    def recording_timeout_sec(self) -> float:
        """Запас на доставку endpoint; сам лимит контролирует аудиоворкер."""
        return (self.max_utterance_ms + self.silence_ms) / 1000.0


PROFILES: Final = {
    "command": EndpointRules("command", 700, 300, 15_000),
    "normal": EndpointRules("normal", 1200, 300, 30_000),
    "dictation": EndpointRules("dictation", 1800, 300, 120_000),
}


def endpoint_rules(
    profile: str = "normal", *, silence_ms: int = 800, max_utterance_sec: float = 30.0
) -> EndpointRules:
    """Пресеты неизменны; старые ручные значения продолжают работать в «Свой»."""
    if profile == "custom":
        return EndpointRules("custom", silence_ms, 300, round(max_utterance_sec * 1000))
    return PROFILES.get(profile, PROFILES["normal"])
