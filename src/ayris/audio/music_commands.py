"""Exact playback phrases shared by the streaming detector and the command parser."""

from __future__ import annotations

import re
from typing import Final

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
        "стоп",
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


# Keep conversational fragments available after «Айрис», but do not turn them
# into room-wide shortcuts while a song is playing.
MUSIC_PHRASES: Final = (NEXT | PREV | PAUSE | RESUME | LIKE) - {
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


def normalize_shortcut(text: str) -> str:
    """Punctuation is a separator, never a licence for substring matching."""
    return " ".join(re.sub(r"[^\w\s-]", " ", text.casefold().replace("ё", "е")).split())
