"""Streaming playback shortcuts, independent of the dialogue VAD.

A closed grammar proposes a short phrase. A second, unrestricted recognizer
must hear the same whole phrase in its PCM before anything can be executed.
Both use measured word confidences; partial text alone never runs an action.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from ayris.audio.music_commands import MUSIC_PHRASES, normalize_shortcut
from ayris.audio.wake_word.base import WakeDetection
from ayris.audio.wake_word.verification import VoskWakeVerifier
from ayris.audio.wake_word.vosk_kws import VoskKwsEngine
from ayris.core.errors import WakeWordError

_MIN_CONFIDENCE = 0.8
_TRAILING_SEC = 0.4
_MAX_WINDOW_SEC = 8.0
_OVERLAP_SEC = 2.5
_BOUNDARY_SEC = 0.3
_CONTEXT_SEC = 2.5
_ALIGNMENT_SEC = 0.3


@dataclass(frozen=True)
class _Candidate:
    phrase: str
    start: float
    end: float
    confidence: float


class VoskMusicEngine(VoskKwsEngine):
    """Find short commands even when music keeps the main VAD open."""

    name: ClassVar[str] = "vosk_music"

    def __init__(self) -> None:
        super().__init__()
        self._vosk: Any = None
        self._grammar = ""
        self._verifier: Any = None
        self._pcm = bytearray()
        self._elapsed = 0.0
        self._suppress_before = 0.0
        self._last_candidate: tuple[str, float] | None = None
        self._last_check = -1.0
        self._pending: _Candidate | None = None
        self._previous_word_end = float("-inf")

    def _build_recognizer(self, module: Any, texts: Sequence[str]) -> Any:
        try:
            self._vosk = module
            self._grammar = json.dumps([*texts, "[unk]"], ensure_ascii=False)
            recognizer = self._new_proposer()
            self._verifier = self._new_verifier()
            return recognizer
        except Exception as exc:
            # An action detector must not silently lose its confirmation gate.
            raise WakeWordError(
                f"vosk music recognizer unavailable: {exc}",
                user_message="Не удалось включить распознавание музыкальных команд.",
            ) from exc

    def _new_proposer(self) -> Any:
        recognizer = self._vosk.KaldiRecognizer(self._model, float(self.sample_rate), self._grammar)
        recognizer.SetWords(True)
        recognizer.SetPartialWords(True)
        return recognizer

    def _new_verifier(self) -> Any:
        recognizer = self._vosk.KaldiRecognizer(self._model, float(self.sample_rate))
        recognizer.SetWords(True)
        return recognizer

    def wake_verifier(self) -> VoskWakeVerifier:
        """Share model weights, keeping wake and shortcut decoders independent."""
        self._require_loaded()
        return VoskWakeVerifier(self._vosk, self._model, self.sample_rate)

    def process(self, frame: bytes) -> WakeDetection | None:
        self._require_loaded()
        self._check_frame(frame)
        self._pcm.extend(frame)
        self._elapsed += self.frame_samples / self.sample_rate
        try:
            final = self._recognizer.AcceptWaveform(frame)
            payload = self._recognizer.Result() if final else self._recognizer.PartialResult()
            parsed = self._parse(payload)
            words = parsed.get("result" if final else "partial_result", [])
            candidate = self._candidate(words)
            pending = self._pending
            if pending is not None and isinstance(words, list):
                # A continuation belongs to ordinary speech: «дальше расскажи»
                # must not become «дальше» even if the grammar first proposed it.
                for word in words:
                    if not isinstance(word, Mapping):
                        continue
                    start = self._number(word.get("start"))
                    end = self._number(word.get("end"))
                    if (
                        start is not None
                        and end is not None
                        and end > pending.end + 0.05
                        and start < pending.end + _TRAILING_SEC
                    ):
                        self._pending = None
                        break
            if candidate is not None:
                self._pending = candidate
            # Final results can precede the required trailing context. Keep the
            # proposal after Result() clears the recognizer's current sentence.
            detection = self._verify_pending()
            if final and isinstance(words, list) and words:
                last = words[-1]
                end = self._number(last.get("end")) if isinstance(last, Mapping) else None
                if end is not None:
                    self._previous_word_end = end
            if self._elapsed >= _MAX_WINDOW_SEC:
                # Bounded history also works under uninterrupted singing.
                overlap = bytes(self._pcm[-int(_OVERLAP_SEC * self.sample_rate * 2) :])
                shift = self._elapsed - len(overlap) / (self.sample_rate * 2)
                suppress_before = max(self._suppress_before - shift, _BOUNDARY_SEC)
                last = self._last_candidate
                pending = self._pending
                previous_word_end = self._previous_word_end - shift
                last_check = self._last_check - shift
                self.reset()
                self._pcm.extend(overlap)
                self._elapsed = len(overlap) / (self.sample_rate * 2)
                self._suppress_before = suppress_before
                self._previous_word_end = previous_word_end
                self._last_check = last_check
                if last is not None and last[1] > shift:
                    self._last_candidate = (last[0], round(last[1] - shift, 1))
                if pending is not None and pending.start >= shift:
                    self._pending = _Candidate(
                        pending.phrase,
                        pending.start - shift,
                        pending.end - shift,
                        pending.confidence,
                    )
                self._recognizer.AcceptWaveform(overlap)
            return detection
        except Exception as exc:
            raise WakeWordError(f"vosk music decoding failed: {exc}") from exc

    def _candidate(self, words: object) -> _Candidate | None:
        if not isinstance(words, list) or not words:
            return None
        for count in range(min(4, len(words)), 0, -1):
            suffix = words[-count:]
            if not all(isinstance(word, Mapping) for word in suffix):
                continue
            phrase = normalize_shortcut(" ".join(str(word.get("word", "")) for word in suffix))
            if phrase not in MUSIC_PHRASES:
                continue
            score = self._measured_confidence(suffix)
            start = self._number(suffix[0].get("start"))
            end = self._number(suffix[-1].get("end"))
            if (
                score < _MIN_CONFIDENCE
                or start is None
                or end is None
                or not 0.1 <= end - start <= 2.5
                or start < 0
                or start < self._suppress_before
                or end <= self._suppress_before
            ):
                return None
            previous_end = self._previous_word_end
            if len(words) > count:
                previous = words[-count - 1]
                value = self._number(previous.get("end")) if isinstance(previous, Mapping) else None
                if value is None:
                    return None
                previous_end = value
            if start - previous_end < _BOUNDARY_SEC:
                return None
            return _Candidate(phrase, start, end, score)
        return None

    def _verify_pending(self) -> WakeDetection | None:
        candidate = self._pending
        if candidate is None or self._elapsed - candidate.end < _TRAILING_SEC:
            return None
        if self._elapsed - self._last_check < 0.6:
            return None
        self._pending = None
        key = (candidate.phrase, round(candidate.end, 1))
        if (
            key == self._last_candidate
            or candidate.start < self._suppress_before
            or candidate.end <= self._suppress_before
        ):
            return None
        self._last_candidate = key
        self._last_check = self._elapsed
        # Короткая вырезка теряет акустический контекст музыки и продолжение
        # фразы: «дальше расскажи» может превратиться в уверенное «дальше».
        # Даём модели предысторию и весь уже доступный хвост, затем проверяем
        # именно нужные слова и паузы вокруг них по временным меткам.
        first = int(max(0.0, candidate.start - _CONTEXT_SEC) * self.sample_rate) * 2
        offset = first / (self.sample_rate * 2)
        # Reset() сохраняет начало часов Kaldi. Новый decoder привязывает
        # метки к этому PCM; модель при этом не загружается повторно.
        self._verifier = self._new_verifier()
        self._verifier.AcceptWaveform(bytes(self._pcm[first:]))
        verified = self._parse(self._verifier.FinalResult())
        confidence = self._confirmed_confidence(verified, candidate, offset=offset)
        if confidence < _MIN_CONFIDENCE:
            return None
        self._suppress_before = candidate.end
        return WakeDetection(phrase=candidate.phrase, score=confidence, engine=self.name)

    def _confirmed_confidence(
        self, payload: Mapping[str, Any], candidate: _Candidate, *, offset: float
    ) -> float:
        words = payload.get("result")
        if not isinstance(words, list) or not words:
            return 0.0
        timed: list[tuple[str, float, float]] = []
        for word in words:
            if not isinstance(word, Mapping):
                return 0.0
            start = self._number(word.get("start"))
            end = self._number(word.get("end"))
            if (
                start is None
                or end is None
                or not 0 <= start < end <= self._elapsed - offset + 0.05
                or (timed and start + offset < timed[-1][1])
            ):
                return 0.0
            timed.append(
                (normalize_shortcut(str(word.get("word", ""))), start + offset, end + offset)
            )
        tokens = candidate.phrase.split()
        for index in range(len(timed) - len(tokens) + 1):
            span = timed[index : index + len(tokens)]
            if [word[0] for word in span] != tokens:
                continue
            start, end = span[0][1], span[-1][2]
            if (
                abs(start - candidate.start) > _ALIGNMENT_SEC
                or abs(end - candidate.end) > _ALIGNMENT_SEC
                or self._elapsed - end < _TRAILING_SEC
            ):
                continue
            previous = timed[index - 1][2] if index else float("-inf")
            following = index + len(tokens)
            next_start = timed[following][1] if following < len(timed) else float("inf")
            if start - previous < _BOUNDARY_SEC or next_start - end < _TRAILING_SEC:
                continue
            return min(
                candidate.confidence, self._measured_confidence(words[index : index + len(tokens)])
            )
        return 0.0

    @staticmethod
    def _number(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @classmethod
    def _measured_confidence(cls, words: object) -> float:
        if not isinstance(words, list) or not words:
            return 0.0
        values: list[float] = []
        for word in words:
            if not isinstance(word, Mapping):
                return 0.0
            confidence = cls._number(word.get("conf"))
            if confidence is None or not 0.0 <= confidence <= 1.0:
                return 0.0
            values.append(confidence)
        return min(values)

    def reset(self) -> None:
        # Kaldi's Reset() keeps cumulative word timestamps. Our PCM starts at
        # zero after a gate or rollover, so its decoder must start there too.
        # Recreate only the decoder; the acoustic model stays loaded.
        if self._vosk is not None and self._recognizer is not None:
            self._recognizer = self._new_proposer()
        else:
            super().reset()
        if self._verifier is not None:
            self._verifier.Reset()
        self._pcm.clear()
        self._elapsed = 0.0
        self._suppress_before = 0.0
        self._last_candidate = None
        self._last_check = -1.0
        self._pending = None
        self._previous_word_end = float("-inf")

    def unload(self) -> None:
        self._vosk = None
        self._grammar = ""
        self._verifier = None
        self._pcm.clear()
        super().unload()
