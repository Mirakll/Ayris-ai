"""Exact playback phrases shared by the streaming detector and the command parser."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Literal

from ayris.nlu.normalize import normalize
from ayris.nlu.numbers import number_to_words

STOP_WORD: Final = "стоп"

NEXT: Final[frozenset[str]] = frozenset(
    {
        "дальше",
        "следующий",
        "следующая",
        "следующее",
        "следующий трек",
        "следующую песню",
        "следующий трек пожалуйста",
        "переключи",
        "переключи трек",
        "переключи песню",
        "скип",
        "скипни",
        "пропусти",
        "пропусти трек",
        "пропусти песню",
    }
)

PREV: Final[frozenset[str]] = frozenset(
    {
        "назад",
        "предыдущий",
        "предыдущая",
        "предыдущее",
        "предыдущий трек",
        "предыдущую песню",
        "верни",
        "верни трек",
        "верни песню",
        "верни прошлый",
        "прошлый трек",
        "прошлая песня",
        "прошлый",
    }
)

PAUSE: Final[frozenset[str]] = frozenset(
    {
        STOP_WORD,
        "пауза",
        "останови",
        "останови музыку",
        "останови воспроизведение",
        "поставь на паузу",
        "на паузу",
        "выключи музыку",
        "заглуши музыку",
        "выруби музыку",
        "хватит",
        "тишина",
        "паузу",
    }
)

RESUME: Final[frozenset[str]] = frozenset(
    {
        "продолжай",
        "играй",
        "возобнови",
        "возобнови музыку",
        "возобновить музыку",
        "продолжить музыку",
        "продолжи музыку",
        "продолжить воспроизведение",
        "включи назад",
        "включи музыку назад",
        "врубай дальше",
        "сними с паузы",
    }
)

LIKE: Final[frozenset[str]] = frozenset(
    {
        "лайк",
        "поставь лайк",
        "лайкни",
        "мне нравится",
        "нравится",
        "добавь в любимое",
        "добавь в избранное",
        "сохрани трек",
        "классный трек",
        "отличный трек",
        "лайк поставить",
    }
)

MUSIC_VOLUME_STEP: Final = 5
_LOUDER: Final = frozenset({"громче", "погромче", "сделай громче", "сделай погромче"})
_QUIETER: Final = frozenset({"тише", "потише", "сделай тише", "сделай потише"})
_LEVEL_PHRASES: Final = frozenset(
    f"громкость музыки {number_to_words(level)}" for level in range(0, 101, MUSIC_VOLUME_STEP)
)
_MUSIC_VOLUME_RE: Final = re.compile(
    r"(?:(?:поставь|установи|сделай) )?громкость музыки(?: на)?(?: (.+))?"
)
_PERCENT_RE: Final = re.compile(r"(\d{1,3})(?: процент(?:а|ов)?)?")
_SIGNED_RE: Final = re.compile(r"[+−–—-]\s*\d")


# Keep conversational fragments available after «Айрис», but do not turn them
# into room-wide shortcuts while a song is playing.
_PLAYBACK_PHRASES: Final = (NEXT | PREV | PAUSE | RESUME | LIKE) - {
    "хватит",
    "тишина",
    "верни",
    "прошлый",
    "мне нравится",
    "нравится",
    "классный трек",
    "отличный трек",
    "следующее",
    "предыдущее",
}
MUSIC_PHRASES: Final = _PLAYBACK_PHRASES | _LOUDER | _QUIETER | _LEVEL_PHRASES


@dataclass(frozen=True, slots=True)
class MusicVolumeIntent:
    kind: Literal["up", "down", "level"]
    level: int | None = None


def parse_music_volume(text: str) -> MusicVolumeIntent | None:
    """Различить команды встроенного плеера и явную громкость Windows."""
    if text.lstrip().startswith(('"', "'", "«", "“", "„", "`")):
        return None
    phrase = normalize(text).text
    if phrase in _LOUDER:
        return MusicVolumeIntent("up")
    if phrase in _QUIETER:
        return MusicVolumeIntent("down")
    command = _MUSIC_VOLUME_RE.fullmatch(phrase)
    if command is None:
        return None
    number = _PERCENT_RE.fullmatch(command[1] or "")
    if number is not None and not _SIGNED_RE.search(text):
        level = int(number[1])
        if level <= 100 and level % MUSIC_VOLUME_STEP == 0:
            return MusicVolumeIntent("level", level)
    return MusicVolumeIntent("level")


def normalize_shortcut(text: str) -> str:
    """Punctuation is a separator, never a licence for substring matching."""
    return " ".join(re.sub(r"[^\w\s-]", " ", text.casefold().replace("ё", "е")).split())
