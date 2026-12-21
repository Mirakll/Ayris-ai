"""Музыкальный активатор принимает целую фразу с проверенной уверенностью."""

from __future__ import annotations

import json
from collections import deque
from types import SimpleNamespace

import pytest

from ayris.audio.music_commands import MUSIC_PHRASES
from ayris.audio.wake_word import ModelSpec, WakePhrase
from ayris.audio.wake_word.vosk_music import VoskMusicEngine, _Candidate

pytestmark = pytest.mark.unit
FRAME = bytes(1280 * 2)


def word(text: str = "дальше", start: float = 0.2, end: float = 0.6, conf: object = 0.95):
    return {"word": text, "start": start, "end": end, "conf": conf}


class Recognizer:
    def __init__(self) -> None:
        self.responses = deque()
        self.payload = {}
        self.final = False
        self.resets = 0
        self.audio = []

    def AcceptWaveform(self, pcm) -> bool:  # noqa: N802
        self.audio.append(pcm)
        if self.responses:
            self.final, self.payload = self.responses.popleft()
        else:
            self.final, self.payload = False, {}
        return self.final

    def Result(self) -> str:  # noqa: N802
        return json.dumps(self.payload)

    PartialResult = Result

    def Reset(self) -> None:  # noqa: N802
        self.resets += 1


class Verifier(Recognizer):
    def __init__(self) -> None:
        super().__init__()
        self.answer = {"text": "дальше", "result": [word()]}

    def FinalResult(self) -> str:  # noqa: N802
        return json.dumps(self.answer)


@pytest.fixture
def engine():
    engine = VoskMusicEngine()
    engine._spec = ModelSpec(phrases=tuple(WakePhrase(p) for p in MUSIC_PHRASES))
    engine._recognizer = Recognizer()
    engine._verifier = Verifier()
    engine._new_verifier = lambda: engine._verifier
    yield engine
    engine.unload()


def feed(engine, seconds, *, words=None, final=False):
    found = []
    for _ in range(round(seconds / 0.08)):
        if words is not None:
            engine._recognizer.responses.append(
                (final, {"result" if final else "partial_result": words})
            )
        detection = engine.process(FRAME)
        if detection is not None:
            found.append(detection)
    return found


def test_final_proposal_survives_until_trailing_context(engine):
    feed(engine, 0.64)
    engine._recognizer.responses.append((True, {"result": [word()]}))
    assert engine.process(FRAME) is None
    assert not engine._verifier.audio
    found = feed(engine, 0.8)
    assert [(d.phrase, d.score) for d in found] == [("дальше", 0.95)]
    assert len(engine._verifier.audio) == 1


def test_repeated_partial_runs_only_once(engine):
    found = feed(engine, 3.2, words=[word()])
    assert [d.phrase for d in found] == ["дальше"]
    assert len(engine._verifier.audio) == 1


def test_music_level_shortcut_checks_the_entire_spoken_number(engine):
    phrase = "громкость музыки двадцать пять"
    words = [
        word(token, start=0.2 + i * 0.2, end=0.38 + i * 0.2)
        for i, token in enumerate(phrase.split())
    ]
    engine._verifier.answer = {"result": words}
    found = feed(engine, 2.0, words=words)
    assert [d.phrase for d in found] == [phrase]


@pytest.mark.parametrize("words", [("стоп",), ("стоп", "кадр"), ("слово", "стоп"), ("топ",)])
def test_stop_requires_an_isolated_verified_word(engine, words):
    verified = [word(text, start=0.2 + i * 0.4, end=0.6 + i * 0.4) for i, text in enumerate(words)]
    engine._verifier.answer = {"result": verified}
    start = 0.6 if words == ("слово", "стоп") else 0.2
    found = feed(engine, 2.0, words=[word("стоп", start=start, end=start + 0.4)])
    assert [d.phrase for d in found] == (["стоп"] if words == ("стоп",) else [])


def test_next_sentence_can_repeat_the_same_shortcut(engine):
    first = feed(engine, 1.6, words=[word()])
    engine._verifier.answer = {"result": [word(start=1.8, end=2.2)]}
    second = feed(engine, 1.6, words=[word(start=1.8, end=2.2)])
    assert len(first) == len(second) == 1


def test_final_timestamp_revision_cannot_repeat_an_executed_phrase(engine):
    first = feed(engine, 1.6, words=[word()])
    # The real decoder slightly revises word boundaries between partial/final.
    final = feed(engine, 0.8, words=[word(start=0.18, end=0.63)], final=True)
    assert len(first) == 1
    assert not final
    assert len(engine._verifier.audio) == 1


def test_commands_keep_working_after_reset_with_kaldis_cumulative_clock(engine):
    class CumulativeRecognizer(Recognizer):
        def __init__(self, *_args: object) -> None:
            super().__init__()
            self.clock = 0.0
            self.start = None
            self.end = None

        def SetWords(self, _value) -> None:  # noqa: N802
            pass

        SetPartialWords = SetWords

        def AcceptWaveform(self, pcm) -> bool:  # noqa: N802
            if any(pcm):
                if self.start is None:
                    self.start = self.clock
                self.end = self.clock + len(pcm) / 32000
            self.clock += len(pcm) / 32000
            self.payload = (
                {"partial_result": [word(start=self.start, end=self.end)]}
                if self.start is not None
                else {}
            )
            return False

        def Reset(self) -> None:  # noqa: N802
            # Kaldi keeps its timestamp origin even when the utterance is gone.
            self.start = self.end = None
            self.payload = {}

    engine._vosk = SimpleNamespace(KaldiRecognizer=CumulativeRecognizer)
    engine._grammar = '["дальше", "[unk]"]'
    engine._recognizer = CumulativeRecognizer()
    speech = b"\1\0" * 1280
    for _ in range(3):
        engine.reset()
        found = feed(engine, 0.32)
        for _ in range(5):
            detection = engine.process(speech)
            if detection:
                found.append(detection)
        found.extend(feed(engine, 1.6))
        assert [item.phrase for item in found] == ["дальше"]


@pytest.mark.parametrize("confidence", [0.79, None, True, float("nan"), 1.1, -0.1])
def test_missing_or_low_word_confidence_never_executes(engine, confidence):
    assert not feed(engine, 1.6, words=[word(conf=confidence)])
    assert not engine._verifier.audio


@pytest.mark.parametrize(
    "answer",
    [
        {"text": "дальше расскажи", "result": [word(), word("расскажи")]},
        {"text": "дальше", "result": [word(conf=0.79)]},
        {"text": "дальше"},
        {"text": "[unk]", "result": [word("[unk]")]},
        {},
    ],
)
def test_unrestricted_confirmation_must_agree(engine, answer):
    engine._verifier.answer = answer
    assert not feed(engine, 1.6, words=[word()])


def test_continuation_cancels_a_proposal_before_it_executes(engine):
    feed(engine, 0.64, words=[word()])
    words = [word(), word("[unk]", start=0.7, end=1.2)]
    assert not feed(engine, 1.6, words=words)
    assert not engine._verifier.audio


@pytest.mark.parametrize("final_before_command", [False, True])
def test_command_inside_another_sentence_is_not_a_shortcut(engine, final_before_command):
    preceding = word("[unk]", start=0.0, end=0.5)
    command = word(start=0.6, end=0.9)
    if final_before_command:
        feed(engine, 0.64, words=[preceding], final=True)
        words = [command]
    else:
        words = [preceding, command]
    assert not feed(engine, 1.6, words=words)


def test_reset_drops_proposal_and_all_audio(engine):
    feed(engine, 0.64, words=[word()])
    engine.reset()
    assert not feed(engine, 1.6)
    assert not engine._verifier.audio
    engine._verifier.answer = {"result": [word(start=1.8, end=2.2)]}
    assert len(feed(engine, 1.6, words=[word(start=1.8, end=2.2)])) == 1


def test_sliding_window_preserves_recent_detection_without_repeating(engine):
    feed(engine, 6.4)
    engine._verifier.answer = {"result": [word(start=2.5, end=2.9)]}
    assert len(feed(engine, 1.44, words=[word(start=6.5, end=6.9)])) == 1
    # Reach the bounded-history rollover and then replay the overlap hypothesis.
    feed(engine, 0.24)
    shift = 8.0 - 2.5
    assert not feed(engine, 1.6, words=[word(start=6.5 - shift, end=6.9 - shift)])
    assert len(engine._pcm) < 8 * 16000 * 2


def test_final_command_at_window_boundary_keeps_its_confirmation(engine):
    feed(engine, 7.84)
    engine._verifier.answer = {"result": [word(start=1.9, end=2.35)]}
    engine._recognizer.responses.append((True, {"result": [word(start=7.4, end=7.85)]}))
    assert engine.process(FRAME) is None
    assert engine._pending is not None
    found = feed(engine, 0.8)
    assert [d.phrase for d in found] == ["дальше"]
    assert len(engine._verifier.audio) == 1
    assert engine._elapsed < 4


def test_build_requires_grammar_unknown_token_and_word_confidences():
    calls = []

    class ConfiguredRecognizer:
        def __init__(self, *args: object) -> None:
            self.words = False
            self.partial_words = False
            calls.append((args, self))

        def SetWords(self, value) -> None:  # noqa: N802
            self.words = value

        def SetPartialWords(self, value) -> None:  # noqa: N802
            self.partial_words = value

    engine = VoskMusicEngine()
    engine._model = object()
    engine._build_recognizer(SimpleNamespace(KaldiRecognizer=ConfiguredRecognizer), ["дальше"])
    assert json.loads(calls[0][0][2]) == ["дальше", "[unk]"]
    assert calls[0][1].words and calls[0][1].partial_words
    assert len(calls[1][0]) == 2
    assert calls[1][1].words


def test_late_proposal_checks_all_captured_continuation(engine):
    """Partial может запаздывать: хвост PCM нельзя обрезать по старой метке."""
    feed(engine, 3.2)
    engine._recognizer.responses.append((False, {"partial_result": [word(start=2.1, end=2.49)]}))
    verifier = engine._verifier

    def answer() -> str:
        # Продолжение было слышно к 3.15 с, хотя grammar его ещё не выдаёт.
        words = [word(start=2.1, end=2.49)]
        if len(verifier.audio[-1]) >= round(3.15 * 32000):
            words.append(word("расскажи", start=2.49, end=3.15, conf=0.6))
        return json.dumps({"result": words, "text": " ".join(item["word"] for item in words)})

    verifier.FinalResult = answer
    assert engine.process(FRAME) is None
    assert len(verifier.audio) == 1
    assert len(verifier.audio[0]) == round(3.28 * 32000)


def test_earlier_music_does_not_hide_an_isolated_command(engine):
    """Контекст настраивает decoder на музыку; не вся предыстория — команда."""
    engine._verifier.answer = {
        "text": "на месте продолжай",
        "result": [
            word("на", start=0.0, end=0.27),
            word("месте", start=0.27, end=0.66, conf=0.4),
            word("продолжай", start=1.98, end=2.7),
        ],
    }
    found = feed(engine, 3.6, words=[word("продолжай", start=1.98, end=2.7)])
    assert [hit.phrase for hit in found] == ["продолжай"]


@pytest.mark.parametrize(
    "words",
    [
        [word(start=0.3, end=0.7)],  # то же слово раньше, в тексте песни
        [word("[unk]", start=1.0, end=1.9), word(start=2.0, end=2.4)],
        [word(start=2.0, end=2.4), word("расскажи", start=2.45, end=3.1, conf=0.2)],
        [word(start=2.0, end=2.8)],  # проверяющий ещё не слышал паузу
        [word(start=12.0, end=12.4)],  # накопленные метки прошлого decoder
        [word(start=-0.1, end=2.4)],
        [word(start=float("nan"), end=2.4)],
        [word(start=2.4, end=2.0)],
        [word(start=True, end=2.4)],
        [word(start=2.0, end=2.4, conf=0.79)],
    ],
)
def test_confirmation_requires_aligned_words_and_both_boundaries(engine, words):
    engine._elapsed = 3.12
    candidate = _Candidate("дальше", 2.0, 2.4, 0.95)
    assert engine._confirmed_confidence({"result": words}, candidate, offset=0) < 0.8


def test_verification_uses_new_decoder_without_reloading_model():
    decoders = []

    class Decoder(Verifier):
        def __init__(self, *_args: object) -> None:
            super().__init__()
            decoders.append(self)

        def SetWords(self, _value: bool) -> None:  # noqa: N802
            pass

    engine = VoskMusicEngine()
    engine._spec = ModelSpec(phrases=(WakePhrase("дальше"),))
    engine._model = object()
    model = engine._model
    engine._vosk = SimpleNamespace(KaldiRecognizer=Decoder)
    engine._recognizer = Recognizer()
    assert len(feed(engine, 1.6, words=[word()])) == 1
    assert len(feed(engine, 1.6, words=[word(start=1.8, end=2.2)])) == 0
    assert len(decoders) == 2 and decoders[0] is not decoders[1]
    assert all(decoder.resets == 0 for decoder in decoders)
    assert engine._model is model
    engine.unload()


@pytest.mark.parametrize("phrase", ["дальше расскажи", "нравится", "хватит", "моя волна"])
def test_conversational_fragments_are_not_background_activators(phrase):
    assert phrase not in MUSIC_PHRASES
