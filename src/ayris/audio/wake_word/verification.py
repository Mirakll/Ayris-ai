"""Независимая проверка обращения перед каждым голосовым открытием диалога."""

from __future__ import annotations

import json
import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ayris.audio.wake_word.base import WakeDetection, WakePhrase, normalise_phrase
from ayris.nlu.normalize import DEFAULT_ADDRESS_FORMS

if TYPE_CHECKING:
    from ayris.audio.stt.base import SttEngine


@dataclass(frozen=True, slots=True)
class VerifiedWake:
    """Обращение и его границы в проверенном фрагменте PCM, в секундах."""

    phrase: str
    confidence: float
    start: float
    end: float


class WakeVerifier(Protocol):
    """Независимое распознавание имени с ограниченным продолжением кандидата."""

    sample_rate: int
    lookahead_sec: float

    def phrases(self, configured: Sequence[WakePhrase]) -> tuple[str, ...]: ...

    def verify(self, pcm: bytes, phrases: Sequence[str]) -> VerifiedWake | None: ...


def gigaam_verifier_model(root: Path, configured: str) -> Path | None:
    """Выбрать установленную CTC-модель для независимой проверки имени."""
    candidates = [Path(configured).expanduser(), root / configured] if configured else []
    if root.is_dir():
        candidates.extend(sorted(path for path in root.iterdir() if path.is_dir()))
    return next(
        (path for path in candidates if any(path.glob("v*_ctc*.onnx"))),
        None,
    )


def _configured_phrases(configured: Sequence[WakePhrase]) -> tuple[str, ...]:
    texts = {phrase.text for phrase in configured if phrase.enabled}
    disabled = {phrase.text for phrase in configured if not phrase.enabled}
    if texts.intersection(DEFAULT_ADDRESS_FORMS):
        texts.update(set(DEFAULT_ADDRESS_FORMS) - disabled)
    return tuple(sorted(texts))


class GigaAmWakeVerifier:
    """Unrestricted CTC, без подсказок и принудительного словаря имён.

    openWakeWord может сработать до последней фонемы. Проверяем фиксированные
    600 мс продолжения. Тихий край перед коротким обращением позволяет убрать
    старый фон, который меняет CTC-декодирование имени. Координаты результата
    всегда относятся к исходному окну кандидата.
    """

    sample_rate = 16000
    lookahead_sec = 0.6
    # Предварительное подтверждение частичного Vosk во время озвучки.
    # Границы имени должны доходить до самого кандидата.
    barge_partial_lookahead_sec = 0.2
    # Одно фиксированное продолжение исходного кандидата после двух отказов.
    # Оно позволяет CTC увидеть команду; границы имени остаются прежними.
    command_context_sec = 2.4
    # Vosk final уже знает конец имени. 1 с после этого конца даёт CTC
    # законченный контекст команды, не ожидание после паузы самого Vosk.
    delayed_word_lookahead_sec = 1.0

    def __init__(self, engine: SttEngine) -> None:
        self._engine = engine

    @classmethod
    def load(cls, model_path: Path) -> GigaAmWakeVerifier:
        from ayris.audio.stt.base import SttOptions
        from ayris.audio.stt.gigaam_engine import GigaAmEngine

        engine = GigaAmEngine()
        engine.load(model_path, SttOptions(threads=1))
        return cls(engine)

    def phrases(self, configured: Sequence[WakePhrase]) -> tuple[str, ...]:
        # CTC строит слова из символов, ограничения словаря Vosk здесь нет.
        return _configured_phrases(configured)

    def verify(self, pcm: bytes, phrases: Sequence[str]) -> VerifiedWake | None:
        return self.verify_window(pcm, phrases, lookahead_sec=self.lookahead_sec)

    def continuation_sec(self, detection: WakeDetection) -> float:
        if detection.word_end_lag > 0:
            return self.delayed_word_lookahead_sec
        return self.lookahead_sec

    def verify_window(
        self, pcm: bytes, phrases: Sequence[str], *, lookahead_sec: float
    ) -> VerifiedWake | None:
        return self._verify_window(pcm, phrases, lookahead_sec=lookahead_sec, command_context=False)

    def verify_command_context(self, pcm: bytes, phrases: Sequence[str]) -> VerifiedWake | None:
        return self._verify_window(
            pcm, phrases, lookahead_sec=self.command_context_sec, command_context=True
        )

    def verify_barge_command_context(
        self, pcm: bytes, phrases: Sequence[str]
    ) -> VerifiedWake | None:
        from ayris.audio.capture import apply_gain

        # AEC может ослабить часть имени. Повторное декодирование меняет
        # только амплитуду копии окна, сохраняя проверки имени и его границ.
        return self.verify_command_context(pcm, phrases) or self.verify_command_context(
            apply_gain(pcm, 4.0), phrases
        )

    def _verify_window(
        self, pcm: bytes, phrases: Sequence[str], *, lookahead_sec: float, command_context: bool
    ) -> VerifiedWake | None:
        from ayris.audio.stt.base import AudioBuffer

        if not pcm or not phrases:
            return None
        first = self._context_start(pcm, phrases, lookahead_sec=lookahead_sec)
        result = self._engine.transcribe(
            AudioBuffer(pcm=pcm[first * 2 :], sample_rate=self.sample_rate)
        )
        offset = first / self.sample_rate
        words: list[dict[str, Any]] = [
            {
                "word": segment.text,
                "conf": segment.confidence,
                "start": segment.start_ms / 1000 + offset,
                "end": segment.end_ms / 1000 + offset,
            }
            for segment in result.segments
        ]
        duration = len(pcm) / (2 * self.sample_rate)
        # Команда даёт контекст CTC, но не переносит допустимое имя к её концу.
        # Остаётся тот же интервал имени, что у быстрого окна +600 мс.
        name_deadline = (
            duration - lookahead_sec + self.lookahead_sec if command_context else duration
        )
        confirmed = VoskWakeVerifier.match({"result": words}, phrases, duration=name_deadline)
        if confirmed is None or not command_context:
            return confirmed
        following = [word for word in words if word["start"] >= confirmed.end - 0.05]
        if not following:
            return None
        # Более позднее обращение не может подтвердить ранний случайный KWS.
        for phrase in phrases:
            tokens = normalise_phrase(phrase).split()
            texts = [normalise_phrase(str(word["word"])) for word in following]
            if any(texts[index : index + len(tokens)] == tokens for index in range(len(texts))):
                return None
        for word in following:
            if not normalise_phrase(str(word["word"])):
                return None
            values = [word[key] for key in ("conf", "start", "end")]
            if not all(
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in values
            ):
                return None
            confidence, start, end = values
            if not (
                0.8 <= confidence <= 1 and confirmed.end - 0.05 <= start < end <= duration + 0.05
            ):
                return None
        return confirmed

    def _context_start(
        self, pcm: bytes, phrases: Sequence[str], *, lookahead_sec: float | None = None
    ) -> int:
        # Не подбирать окно по тексту/score. Для короткого имени оставляем
        # 800 мс перед кандидатом и всё фиксированное продолжение. Если край
        # уже содержит речь, сохраняем полное окно, включая медленное имя.
        if any(
            len(normalise_phrase(phrase).split()) != 1 or len(normalise_phrase(phrase)) > 8
            for phrase in phrases
        ):
            return 0
        continuation = self.lookahead_sec if lookahead_sec is None else lookahead_sec
        frames = round((0.8 + continuation) * self.sample_rate)
        first = len(pcm) // 2 - frames
        if first <= 0:
            return 0
        samples = array("h", pcm[first * 2 :])
        block = self.sample_rate // 50
        powers = [
            sum(sample * sample for sample in samples[at : at + block]) / block
            for at in range(0, len(samples) - block + 1, block)
        ]
        peak = max(powers, default=0.0)
        # 200 мс тихого края, минимум 18 дБ относительно текущей речи:
        # слабое начало слова и непрерывную речь нельзя обрезать.
        if peak <= 0 or max(powers[:10], default=peak) > peak * 10**-1.8:
            return 0
        return first


class RemoteWakeVerifier:
    """Делегирует проверку имени единственной копии GigaAM в ``stt_worker``."""

    sample_rate = 16000
    lookahead_sec = GigaAmWakeVerifier.lookahead_sec
    barge_partial_lookahead_sec = GigaAmWakeVerifier.barge_partial_lookahead_sec
    command_context_sec = GigaAmWakeVerifier.command_context_sec
    delayed_word_lookahead_sec = GigaAmWakeVerifier.delayed_word_lookahead_sec

    def __init__(self, submit_fn: Any) -> None:
        self._submit = submit_fn

    def phrases(self, configured: Sequence[WakePhrase]) -> tuple[str, ...]:
        return _configured_phrases(configured)

    def continuation_sec(self, detection: WakeDetection) -> float:
        if detection.word_end_lag > 0:
            return self.delayed_word_lookahead_sec
        return self.lookahead_sec

    def verify(self, pcm: bytes, phrases: Sequence[str]) -> VerifiedWake | None:
        return self.verify_window(pcm, phrases, lookahead_sec=self.lookahead_sec)

    def verify_window(
        self, pcm: bytes, phrases: Sequence[str], *, lookahead_sec: float
    ) -> VerifiedWake | None:
        if not pcm or not phrases:
            return None
        res = self._submit(pcm, phrases, lookahead_sec=lookahead_sec, mode="window")
        return res if isinstance(res, VerifiedWake) else None

    def verify_command_context(self, pcm: bytes, phrases: Sequence[str]) -> VerifiedWake | None:
        if not pcm or not phrases:
            return None
        res = self._submit(
            pcm, phrases, lookahead_sec=self.command_context_sec, mode="command_context"
        )
        return res if isinstance(res, VerifiedWake) else None

    def verify_barge_command_context(
        self, pcm: bytes, phrases: Sequence[str]
    ) -> VerifiedWake | None:
        if not pcm or not phrases:
            return None
        res = self._submit(
            pcm, phrases, lookahead_sec=self.command_context_sec, mode="barge_command_context"
        )
        return res if isinstance(res, VerifiedWake) else None


class VoskWakeVerifier:
    """Общая неизменяемая модель, отдельный unrestricted decoder на каждый вызов.

    Decoder музыкальных команд сюда не передаётся: его состояние принадлежит
    другому потоку. Метка openWakeWord может отсутствовать в словаре Vosk,
    например «аирис», поэтому проверяем доступные варианты того же обращения.
    """

    # Кандидат может появиться до последней фонемы: короткое продолжение
    # меняет unrestricted-декодирование даже при полностью произнесённом имени.
    lookahead_sec = 0.6

    def __init__(self, module: Any, model: Any, sample_rate: int = 16000) -> None:
        self._module = module
        self._model = model
        self.sample_rate = sample_rate

    def phrases(self, configured: Sequence[WakePhrase]) -> tuple[str, ...]:
        return tuple(
            text
            for text in _configured_phrases(configured)
            if all(self._model.vosk_model_find_word(word) >= 0 for word in text.split())
        )

    def verify(self, pcm: bytes, phrases: Sequence[str]) -> VerifiedWake | None:
        if not pcm or not phrases:
            return None
        # Никакой grammar/initial prompt: проверяющий не обязан слышать имя.
        decoder = self._module.KaldiRecognizer(self._model, float(self.sample_rate))
        decoder.SetWords(True)
        decoder.AcceptWaveform(pcm)
        payload = json.loads(decoder.FinalResult())
        return self.match(payload, phrases, duration=len(pcm) / (2 * self.sample_rate))

    @staticmethod
    def match(payload: object, phrases: Sequence[str], *, duration: float) -> VerifiedWake | None:
        if not isinstance(payload, dict):
            return None
        if not math.isfinite(duration) or duration <= 0:
            return None
        words = payload.get("result")
        if not isinstance(words, list):
            return None
        # Проверяем только последние 1.2 с: старое имя в кольцевом буфере не
        # должно подтверждать новое случайное срабатывание на фоновую речь.
        for phrase in phrases:
            tokens = normalise_phrase(phrase).split()
            if not tokens:
                continue
            for index in range(len(words) - len(tokens) + 1):
                span = words[index : index + len(tokens)]
                if not all(isinstance(word, dict) for word in span):
                    continue
                if [normalise_phrase(str(word.get("word", ""))) for word in span] != tokens:
                    continue
                scores = [word.get("conf") for word in span]
                values = [*scores, span[0].get("start"), span[-1].get("end")]
                if not all(
                    isinstance(value, int | float)
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in values
                ):
                    continue
                confidence = min(float(value) for value in scores)
                start, end = float(values[-2]), float(values[-1])
                if (
                    0.8 <= confidence <= 1
                    and 0 <= start < end <= duration + 0.05
                    and end >= duration - 1.2
                ):
                    return VerifiedWake(phrase, confidence, start, end)
        return None
