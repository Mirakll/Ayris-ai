"""Instant, local answers for frequent phrases and conversational chitchat.

Instead of sending common greetings, presence checks, thanks, or small talk
to the cloud LLM (which takes 1-3 seconds and uses network tokens), this
module provides an in-memory fast path: an exact-match index against a
user-configurable JSON dictionary (`quick_replies.json`).

Matching is normalized (case, punctuation, and assistant name stripped),
supports synonyms via pipe (`"привет | здравствуй | добрый день"`), and
supports either a single answer string or a list of randomized variants.
Entries with empty answers (`""` or `[]`) are ignored and fall through
to the language model.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Final

from ayris.core.paths import executable_dir, get_paths
from ayris.nlu.normalize import TEXT_ADDRESS_FORMS, normalize

__all__ = ["QuickReplies", "QuickReplyItem", "clean_quick_phrase"]

_log = logging.getLogger("ayris.nlu.quick_replies")

#: Default filename for the quick replies dictionary.
QUICK_REPLIES_FILENAME: Final = "quick_replies.json"


@dataclass(frozen=True, slots=True)
class QuickReplyItem:
    """An answer item from the quick replies table.

    May contain spoken text, silent chat text, and/or a sound effect.
    """

    text: str = ""
    sound: str = ""
    speak: bool = True

    def __bool__(self) -> bool:
        return bool(self.text or self.sound)


def clean_quick_phrase(phrase: str) -> str:
    """Normalize a phrase for quick reply matching.

    Strips punctuation, folds case and 'ё', and removes assistant address names
    such as «Айрис», so «Привет, Айрис!» and «Айрис, привет» match «привет».
    """
    normalized = normalize(phrase, address_forms=TEXT_ADDRESS_FORMS)
    words = [w for w in normalized.words if w not in TEXT_ADDRESS_FORMS]
    return " ".join(words).strip()


class QuickReplies:
    """Fast-path responder for frequent phrases.

    Args:
        path: Custom path to a JSON file. If omitted, checks the profile root
            and falls back to `resources/quick_replies.json`.
        entries: In-memory mapping, primarily for unit tests without files.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        entries: Mapping[str, Any] | None = None,
    ) -> None:
        self._path = path
        self._static = entries is not None
        self._lock = Lock()
        self._last_mtime: float | None = None
        self._index: dict[str, tuple[list[QuickReplyItem], list[float]]] = {}

        if entries is not None:
            self._compile(entries)
        else:
            self._ensure_and_load()

    @property
    def path(self) -> Path:
        """Effective path to the quick replies JSON file."""
        if self._path is not None:
            return self._path
        return get_paths().root / QUICK_REPLIES_FILENAME

    def match_item(self, phrase: str) -> QuickReplyItem | None:
        """Check if `phrase` matches a configured quick reply.

        Returns:
            The chosen :class:`QuickReplyItem` (containing text, sound, or both),
            or ``None`` if no match or empty.
        """
        self._check_reload()
        cleaned = clean_quick_phrase(phrase)
        if not cleaned:
            return None

        with self._lock:
            entry = self._index.get(cleaned)

        if not entry:
            return None
        items, weights = entry
        if not items:
            return None
        if len(items) == 1:
            return items[0]
        return random.choices(items, weights=weights, k=1)[0]

    def match(self, phrase: str) -> str | None:
        """Check if `phrase` matches a configured quick reply.

        Returns:
            The spoken text answer, or sound identifier if text is empty,
            or ``None`` if no match.
        """
        item = self.match_item(phrase)
        if item is None:
            return None
        return item.text if item.text else (f"sound:{item.sound}" if item.sound else None)

    def reload(self) -> None:
        """Force a reload from the current JSON file."""
        self._load_from_disk(force=True)

    def _ensure_and_load(self) -> None:
        """Initialize the profile file if needed, then load."""
        target = self.path
        if not target.is_file() and self._path is None:
            # Check if template exists in resources to copy
            resource_file = executable_dir() / "resources" / QUICK_REPLIES_FILENAME
            if resource_file.is_file():
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(resource_file.read_text(encoding="utf-8"), encoding="utf-8")
                except OSError as exc:
                    _log.debug("could not copy default quick_replies.json to profile: %s", exc)
        self._load_from_disk()

    def _check_reload(self) -> None:
        """Reload if the file was modified on disk."""
        if self._static:
            return
        target = self.path
        if not target.is_file():
            return
        try:
            mtime = target.stat().st_mtime
            if self._last_mtime is None or mtime != self._last_mtime:
                self._load_from_disk()
        except OSError:
            pass

    def _load_from_disk(self, *, force: bool = False) -> None:
        target = self.path
        defaults: Mapping[str, Any] = {}
        if self._path is None:
            resource_file = executable_dir() / "resources" / QUICK_REPLIES_FILENAME
            try:
                data = json.loads(resource_file.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    defaults = data
            except (OSError, json.JSONDecodeError) as exc:
                _log.debug("could not load default quick replies: %s", exc)
        if not target.is_file():
            self._compile({}, defaults=defaults)
            return
        try:
            mtime = target.stat().st_mtime
            if not force and self._last_mtime == mtime:
                return
            content = target.read_text(encoding="utf-8-sig")
            data = json.loads(content)
            if isinstance(data, dict):
                self._compile(data, defaults=defaults)
                self._last_mtime = mtime
                _log.debug("loaded %d quick reply triggers from %s", len(self._index), target)
        except (OSError, json.JSONDecodeError) as exc:
            _log.warning("could not load quick replies from %s: %s", target, exc)

    def _compile(
        self, entries: Mapping[str, Any], *, defaults: Mapping[str, Any] | None = None
    ) -> None:
        compiled: dict[str, tuple[list[QuickReplyItem], list[float]]] = {}
        for source in (defaults or {}, entries):
            for raw_keys, raw_answers in source.items():
                if raw_keys.startswith("//"):
                    continue
                parsed = _parse_answers(raw_answers)
                for key_part in raw_keys.split("|"):
                    cleaned_trigger = clean_quick_phrase(key_part)
                    if not cleaned_trigger:
                        continue
                    if parsed:
                        compiled[cleaned_trigger] = parsed
                    else:
                        # Пустой ответ в профиле отключает и встроенный вариант.
                        compiled.pop(cleaned_trigger, None)

        with self._lock:
            self._index = compiled


def _parse_weight(val: Any) -> float:
    """Extract a positive float weight or percentage from numeric or string values."""
    if isinstance(val, int | float):
        return max(0.0, float(val))
    if isinstance(val, str):
        cleaned = val.strip().rstrip("%").strip()
        try:
            return max(0.0, float(cleaned))
        except ValueError:
            return 1.0
    return 1.0


def _parse_answers(raw: Any) -> tuple[list[QuickReplyItem], list[float]] | None:
    """Parse answers with optional probability weights into (items, weights)."""
    if raw is None:
        return None

    # Single string: "текст", "sound:file.ogg", or "chat:текст без озвучки"
    if isinstance(raw, str):
        t = raw.strip()
        if not t:
            return None
        if t.startswith("sound:"):
            sound = t.removeprefix("sound:").strip()
            return ([QuickReplyItem(sound=sound)], [1.0]) if sound else None
        if t.startswith("chat:"):
            chat_text = t.removeprefix("chat:").strip()
            return ([QuickReplyItem(text=chat_text, speak=False)], [1.0]) if chat_text else None
        return ([QuickReplyItem(text=t)], [1.0])

    # Mapping:
    # 1. Single item with properties: { "text": "...", "sound": "...", "silent": true }
    # 2. Choice mapping: { "вариант ответа": 70, "sound:track.ogg": 30 }
    if isinstance(raw, Mapping):
        has_text_or_sound = any(
            isinstance(raw.get(k), str) and bool(str(raw.get(k)).strip())
            for k in ("text", "sound", "answer", "audio", "chat")
        )
        valid_single_keys = {
            "text",
            "sound",
            "answer",
            "audio",
            "chat",
            "weight",
            "percent",
            "prob",
            "speak",
            "silent",
            "voice",
            "tts",
        }
        if has_text_or_sound and not any(k not in valid_single_keys for k in raw):
            chat_val = str(raw.get("chat") or "").strip()
            text = chat_val or str(raw.get("text") or raw.get("answer") or "").strip()
            sound = str(raw.get("sound") or raw.get("audio") or "").strip()
            if sound.startswith("sound:"):
                sound = sound.removeprefix("sound:").strip()
            if not text and not sound:
                return None
            speak = True
            if (
                bool(chat_val)
                or raw.get("silent") is True
                or raw.get("speak") is False
                or raw.get("voice") is False
                or raw.get("tts") is False
            ):
                speak = False
            w = _parse_weight(raw.get("weight") or raw.get("percent") or raw.get("prob") or 1.0)
            return ([QuickReplyItem(text=text, sound=sound, speak=speak)], [w])

        items: list[QuickReplyItem] = []
        weights: list[float] = []
        for ans_key, w in raw.items():
            if not isinstance(ans_key, str):
                continue
            cleaned = ans_key.strip()
            if not cleaned:
                continue
            weight = _parse_weight(w)
            if weight <= 0:
                continue
            if cleaned.startswith("sound:"):
                sound = cleaned.removeprefix("sound:").strip()
                if sound:
                    items.append(QuickReplyItem(sound=sound))
                    weights.append(weight)
            elif cleaned.startswith("chat:"):
                chat_txt = cleaned.removeprefix("chat:").strip()
                if chat_txt:
                    items.append(QuickReplyItem(text=chat_txt, speak=False))
                    weights.append(weight)
            else:
                items.append(QuickReplyItem(text=cleaned))
                weights.append(weight)
        return (items, weights) if items else None

    # Sequence: ["вариант 1", "sound:track.ogg", {"text": "...", "sound": "...", "silent": true}]
    if isinstance(raw, Sequence):
        seq_items: list[QuickReplyItem] = []
        seq_weights: list[float] = []
        for elem in raw:
            if isinstance(elem, str):
                t = elem.strip()
                if not t:
                    continue
                if t.startswith("sound:"):
                    s = t.removeprefix("sound:").strip()
                    if s:
                        seq_items.append(QuickReplyItem(sound=s))
                        seq_weights.append(1.0)
                elif t.startswith("chat:"):
                    c = t.removeprefix("chat:").strip()
                    if c:
                        seq_items.append(QuickReplyItem(text=c, speak=False))
                        seq_weights.append(1.0)
                else:
                    seq_items.append(QuickReplyItem(text=t))
                    seq_weights.append(1.0)
            elif isinstance(elem, Mapping):
                chat_val = str(elem.get("chat") or "").strip()
                t = chat_val or str(elem.get("text") or elem.get("answer") or "").strip()
                s = str(elem.get("sound") or elem.get("audio") or "").strip()
                if s.startswith("sound:"):
                    s = s.removeprefix("sound:").strip()
                if not t and not s:
                    continue
                spk = True
                if (
                    bool(chat_val)
                    or elem.get("silent") is True
                    or elem.get("speak") is False
                    or elem.get("voice") is False
                    or elem.get("tts") is False
                ):
                    spk = False
                w = _parse_weight(
                    elem.get("weight") or elem.get("percent") or elem.get("prob") or 1.0
                )
                if w > 0:
                    seq_items.append(QuickReplyItem(text=t, sound=s, speak=spk))
                    seq_weights.append(w)
        return (seq_items, seq_weights) if seq_items else None

    return None
