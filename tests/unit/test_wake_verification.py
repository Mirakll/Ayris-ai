"""Проверка имени на музыке: независимое STT, границы PCM и отмена кандидата."""

from __future__ import annotations

import json
import logging
import threading
from array import array
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import Never

import pytest

from ayris.audio.aec import AecSettings, EchoCanceller
from ayris.audio.aec_route import StreamRoute
from ayris.audio.aec_webrtc import BACKEND as WEBRTC_BACKEND
from ayris.audio.barge_in import capability as barge_in_capability
from ayris.audio.barge_in import runtime_status as barge_in_runtime_status
from ayris.audio.capture import CapturedFrame, CaptureSettings, CaptureState
from ayris.audio.denoise import DenoiseEngine, DenoiseMode, DenoiseSettings, DenoiseStream
from ayris.audio.render_reference import RenderPacket, RenderTap
from ayris.audio.ring_buffer import RingBuffer
from ayris.audio.segmenter import EndReason, SpeechSegment
from ayris.audio.tts.player import TtsPlayer
from ayris.audio.vad import VadEngine
from ayris.audio.wake_word import PTT_PHRASE, WakeDetection, WakePhrase
from ayris.audio.wake_word.base import ModelSpec
from ayris.audio.wake_word.manager import WakeStats, WakeWordSettings
from ayris.audio.wake_word.verification import (
    GigaAmWakeVerifier,
    VerifiedWake,
    VoskWakeVerifier,
)
from ayris.audio.wake_word.vosk_kws import VoskKwsEngine
from ayris.core.request_scope import RequestLifetime, RequestScope, bind_lifetime
from ayris.workers.audio_worker import AudioWorker

pytestmark = pytest.mark.unit


def word(text="айрис", *, conf=0.95, start=1.8, end=2.2):
    return {"word": text, "conf": conf, "start": start, "end": end}


@pytest.mark.parametrize(
    "words",
    [
        [],
        [word("ирис")],
        [word("айрисочка")],
        [word(conf=0.79)],
        [word(conf=float("nan"))],
        [word(conf=True)],
        [word(start=-1)],
        [word(end=float("inf"))],
        [word(start=2.5)],
        [word(end=3.1)],
        [word(start=0.2, end=0.7)],
        [None],
    ],
)
def test_unconfirmed_or_old_name_is_rejected(words):
    assert VoskWakeVerifier.match({"result": words}, ["айрис"], duration=3.0) is None


def test_only_recent_exact_words_confirm_the_name():
    result = VoskWakeVerifier.match(
        {"result": [word("эй", start=1.5, end=1.7), word()]}, ["эй айрис"], duration=3.0
    )
    assert result == VerifiedWake("эй айрис", 0.95, 1.5, 2.2)
    assert VoskWakeVerifier.match({"result": [word()]}, [""], duration=3) is None
    assert VoskWakeVerifier.match({"result": [word()]}, ["айрис"], duration=float("nan")) is None


def test_disabled_name_is_not_restored_by_default_aliases():
    model = SimpleNamespace(
        vosk_model_find_word=lambda text: 1 if text in {"айрис", "ирис"} else -1
    )
    verifier = VoskWakeVerifier(None, model)
    assert verifier.phrases([WakePhrase("айрис"), WakePhrase("ирис", enabled=False)]) == ("айрис",)
    assert verifier.phrases([WakePhrase("айрис", enabled=False)]) == ()


def test_verification_uses_a_new_unrestricted_decoder_each_time():
    calls = []

    class Decoder:
        """Vosk сохраняет эти имена методов в публичном API."""

        def __init__(self, *args: object) -> None:
            calls.append(args)

        def SetWords(self, enabled) -> None:  # noqa: N802
            assert enabled is True

        def AcceptWaveform(self, pcm) -> None:  # noqa: N802
            assert len(pcm) == 96000

        def FinalResult(self) -> str:  # noqa: N802
            return json.dumps({"result": [word()]})

    model = object()
    verifier = VoskWakeVerifier(SimpleNamespace(KaldiRecognizer=Decoder), model)
    for _ in range(2):
        assert verifier.verify(bytes(96000), ["айрис"]) is not None
    assert calls == [(model, 16000.0), (model, 16000.0)]


@pytest.mark.parametrize(
    ("text", "confidence", "start", "end", "accepted"),
    [
        ("айрис", 0.91, 2700, 3040, True),
        ("арис", 0.99, 2700, 3040, False),
        ("айрис", 0.79, 2700, 3040, False),
        ("айрис", float("nan"), 2700, 3040, False),
        ("айрис", 0.99, 200, 700, False),
        ("айрис", 0.99, 3400, 3800, False),
    ],
)
def test_gigaam_checks_unprompted_exact_recent_words(text, confidence, start, end, accepted):
    from ayris.audio.stt.base import TranscriptSegment

    calls = []

    def transcribe(audio) -> SimpleNamespace:
        calls.append(audio)
        return SimpleNamespace(
            segments=(TranscriptSegment(text, start, end, confidence),),
        )

    verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    pcm = bytes(3600 * 32)
    result = verifier.verify(pcm, ("айрис",))
    assert (result is not None) is accepted
    assert len(calls) == 1 and calls[0].pcm == pcm and calls[0].sample_rate == 16000
    if result is not None:
        assert result == VerifiedWake("айрис", confidence, start / 1000, end / 1000)


def test_gigaam_honours_disabled_names_and_custom_names_without_a_vosk_vocabulary():
    verifier = GigaAmWakeVerifier(SimpleNamespace())
    assert verifier.phrases([WakePhrase("маруся")]) == ("маруся",)
    assert "ирис" not in verifier.phrases([WakePhrase("айрис"), WakePhrase("ирис", enabled=False)])
    assert verifier.phrases([WakePhrase("айрис", enabled=False)]) == ()
    assert verifier.verify(b"", ("айрис",)) is None
    assert verifier.verify(bytes(96000), ()) is None


@pytest.mark.parametrize("confidence", [0.95, 0.79])
def test_gigaam_quiet_prefix_keeps_original_name_coordinates_and_confidence(confidence):
    from ayris.audio.stt.base import TranscriptSegment

    calls = []
    # Кандидат на 3 с, имя начинается через 280 мс от сокращённого окна.
    prefix = array("h", [100, -100] * 17600).tobytes()
    quiet = array("h", [100, -100] * 2240).tobytes()
    speech = array("h", [8000, -8000] * 8960).tobytes()
    pcm = prefix + quiet + speech

    def transcribe(audio) -> SimpleNamespace:
        calls.append(audio.pcm)
        return SimpleNamespace(segments=(TranscriptSegment("айрис", 280, 720, confidence),))

    verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    result = verifier.verify(pcm, ("айрис",))
    assert calls == [quiet + speech]
    if confidence >= 0.8:
        assert result is not None
        assert (result.phrase, result.confidence) == ("айрис", confidence)
        assert result.start == pytest.approx(2.48)
        assert result.end == pytest.approx(2.92)
    else:
        assert result is None


@pytest.mark.parametrize("phrases", [("эй айрис",), ("александра",)])
def test_gigaam_keeps_full_context_for_longer_names(phrases):
    calls = []
    pcm = bytes(2 * 35200) + array("h", [0] * 4480 + [8000] * 17920).tobytes()

    def transcribe(audio) -> SimpleNamespace:
        calls.append(audio.pcm)
        return SimpleNamespace(segments=())

    verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    assert verifier.verify(pcm, phrases) is None
    assert calls == [pcm]


def test_gigaam_cannot_trim_speech_at_the_candidate_context_boundary():
    calls = []
    pcm = bytes(2 * 35200) + array("h", [1000] * 4480 + [6000] * 17920).tobytes()

    def transcribe(audio) -> SimpleNamespace:
        calls.append(audio.pcm)
        return SimpleNamespace(segments=())

    verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    assert verifier.verify(pcm, ("айрис",)) is None
    assert calls == [pcm]


def test_gigaam_old_name_remains_old_after_quiet_prefix_trim():
    from ayris.audio.stt.base import TranscriptSegment

    # Сокращение окна не может переносить старую отметку в последние 1.2 с.
    pcm = bytes(2 * 35200) + array("h", [0] * 4480 + [8000] * 17920).tobytes()
    verifier = GigaAmWakeVerifier(
        SimpleNamespace(
            transcribe=lambda _audio: SimpleNamespace(
                segments=(TranscriptSegment("айрис", 0, 100, 0.99),)
            )
        )
    )
    assert verifier.verify(pcm, ("айрис",)) is None


@pytest.mark.parametrize("lookahead", [0.6, 0.8, 1.0])
@pytest.mark.parametrize("confidence", [0.95, 0.79])
def test_gigaam_window_keeps_context_before_candidate_and_original_coordinates(
    lookahead, confidence
):
    from ayris.audio.stt.base import TranscriptSegment

    prefix = array("h", [100, -100] * 17600).tobytes()
    quiet = array("h", [100, -100] * 2240).tobytes()
    speech = array("h", [8000, -8000] * round((0.52 + lookahead) * 8000)).tobytes()
    calls = []

    def transcribe(audio) -> SimpleNamespace:
        calls.append(audio.pcm)
        return SimpleNamespace(segments=(TranscriptSegment("айрис", 280, 720, confidence),))

    verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    result = verifier.verify_window(prefix + quiet + speech, ("айрис",), lookahead_sec=lookahead)
    assert calls == [quiet + speech]
    if confidence >= 0.8:
        assert result is not None and (result.phrase, result.confidence) == ("айрис", confidence)
        assert (result.start, result.end) == pytest.approx((2.48, 2.92))
    else:
        assert result is None


@pytest.mark.parametrize(
    ("engine", "lag", "expected"),
    [("openwakeword", 0.0, 0.6), ("vosk", 0.0, 0.6), ("vosk", 0.67, 1.0)],
)
def test_gigaam_continuation_is_fixed_for_detector_and_word_coordinates(engine, lag, expected):
    verifier = GigaAmWakeVerifier(SimpleNamespace())
    assert (
        verifier.continuation_sec(WakeDetection("айрис", 0.7, engine=engine, word_end_lag=lag))
        == expected
    )


@pytest.mark.parametrize("rate", [16000, 48000])
def test_vosk_contextual_fallback_keeps_original_candidate_and_preserves_command(harness, rate):
    from ayris.audio.stt.base import TranscriptSegment

    worker = harness.worker
    capture = Capture(rate)
    worker._capture = capture
    initial = array("h", [100, -100] * round(3 * rate / 2)).tobytes()
    tail = array("h", [8000, -8000] * round(2.5 * rate / 2)).tobytes()
    capture.ring.write(initial + tail)
    worker._on_frames(initial + tail)
    harness.verifier.verify = lambda *_: None
    decoded = []

    def transcribe(audio) -> SimpleNamespace:
        decoded.append(audio.pcm)
        if len(decoded) == 1:
            return SimpleNamespace(segments=(TranscriptSegment("айрист", 560, 1040, 0.79),))
        return SimpleNamespace(
            segments=(
                TranscriptSegment("айрист", 560, 1040, 0.91),
                TranscriptSegment("повтори", 1320, 1720, 0.95),
                TranscriptSegment("апельсин", 1840, 2320, 0.97),
            )
        )

    worker._wake_fallback_verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    worker._wake_timeline = (worker._wake, worker._wake.generation, 0, 0, 0)
    worker._on_wake(
        WakeDetection(
            "айрис", 0.7, timestamp=3.0, engine="vosk", generation=worker._wake.generation
        )
    )
    assert [len(pcm) for pcm in decoded] == [round(1.4 * 32000), round(3.2 * 32000)]
    wakes = [event for kind, event in harness.events if kind == "wake_word"]
    assert len(wakes) == 1 and wakes[0]["position"] == 3 * rate


@pytest.mark.parametrize(
    ("name", "following", "accepted"),
    [
        (("айрис", 560, 1040, 0.91), [("повтори", 1320, 1720, 0.95)], True),
        (("айрис", 560, 1040, 0.79), [("повтори", 1320, 1720, 0.95)], False),
        (("айрис", 0, 100, 0.99), [("повтори", 1320, 1720, 0.95)], False),
        (("айрис", 2000, 2440, 0.99), [("повтори", 2680, 3080, 0.95)], False),
        (("арис", 560, 1040, 0.99), [("повтори", 1320, 1720, 0.95)], False),
        (("айрис", 560, 1040, 0.91), [], False),
        (("айрис", 560, 1040, 0.91), [("повтори", 1320, 1720, 0.79)], False),
        (("айрис", 560, 1040, 0.91), [("повтори", 1320, 1720, float("nan"))], False),
        (("айрис", 560, 1040, 0.91), [("", 1320, 1720, 0.99)], False),
        (("айрис", 560, 1040, 0.91), [("айрис", 2000, 2440, 0.99)], False),
    ],
)
def test_contextual_ctc_cannot_change_name_bounds_or_accept_a_later_address(
    name, following, accepted
):
    from ayris.audio.stt.base import TranscriptSegment

    prefix = array("h", [100, -100] * 17600).tobytes()
    quiet = array("h", [100, -100] * 2240).tobytes()
    speech = array("h", [8000, -8000] * 23360).tobytes()
    segments = tuple(TranscriptSegment(*values) for values in [name, *following])
    verifier = GigaAmWakeVerifier(
        SimpleNamespace(transcribe=lambda _audio: SimpleNamespace(segments=segments))
    )
    result = verifier.verify_command_context(prefix + quiet + speech, ("айрис",))
    assert (result is not None) is accepted
    if result is not None:
        assert result.confidence == 0.91
        assert (result.start, result.end) == pytest.approx((2.76, 3.24))


@pytest.mark.parametrize("change", ["mute", "revision", "device", "generation"])
@pytest.mark.parametrize("during_context", [False, True])
def test_contextual_ctc_cannot_start_or_deliver_after_candidate_is_cancelled(
    harness, change, during_context
):
    from ayris.audio.stt.base import TranscriptSegment

    worker = harness.worker
    harness.feed(array("h", [100, -100] * 24000 + [8000, -8000] * 20000).tobytes())
    calls = []
    harness.verifier.verify = lambda *_: None

    def transcribe(_audio) -> SimpleNamespace:
        calls.append(True)
        if during_context and len(calls) == 1:
            return SimpleNamespace(segments=(TranscriptSegment("айрис", 560, 1040, 0.79),))
        if change == "mute":
            worker._microphone_muted = True
        elif change == "revision":
            worker._wake_revision += 1
        elif change == "device":
            worker._capture = Capture()
        else:
            worker._wake.reset()
        return SimpleNamespace(
            segments=(
                TranscriptSegment("айрис", 560, 1040, 0.91),
                TranscriptSegment("повтори", 1320, 1720, 0.99),
            )
        )

    worker._wake_fallback_verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    worker._wake_timeline = (worker._wake, worker._wake.generation, 0, 0, 0)
    worker._on_wake(
        WakeDetection(
            "айрис", 0.7, timestamp=3.0, engine="vosk", generation=worker._wake.generation
        )
    )
    assert calls == [True] * (2 if during_context else 1)
    assert not any(kind in ("wake_word", "barge_in") for kind, _ in harness.events)


def test_contextual_ctc_does_not_read_unadmitted_continuation(harness, monkeypatch):
    from ayris.audio.stt.base import TranscriptSegment

    worker = harness.worker
    harness.feed(array("h", [100, -100] * 24000 + [8000, -8000] * 5600).tobytes())
    harness.capture.ring.write(array("h", [8000, -8000] * 15200).tobytes())
    harness.verifier.verify = lambda *_: None
    decoded = []

    def transcribe(audio) -> SimpleNamespace:
        decoded.append(audio.pcm)
        return SimpleNamespace(segments=(TranscriptSegment("айрис", 560, 1040, 0.79),))

    worker._wake_fallback_verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    read = worker._read_wake_continuation

    def bounded_read(capture, **options: object) -> bytes | None:
        options["max_wait_sec"] = 0.02
        return read(capture, **options)

    monkeypatch.setattr(worker, "_read_wake_continuation", bounded_read)
    worker._wake_timeline = (worker._wake, worker._wake.generation, 0, 0, 0)
    worker._on_wake(
        WakeDetection(
            "айрис", 0.7, timestamp=3.0, engine="vosk", generation=worker._wake.generation
        )
    )
    assert len(decoded) == 1
    assert not any(kind in ("wake_word", "barge_in") for kind, _ in harness.events)


class Capture:
    def __init__(self, rate=16000) -> None:
        self.settings = CaptureSettings(sample_rate=rate)
        self.ring = RingBuffer(seconds=10, sample_rate=rate)

    @property
    def position(self) -> int:
        return self.ring.position

    def read_from(self, position, *, max_frames=0):
        return self.ring.read_from(position, max_frames=max_frames)


@pytest.fixture
def harness(monkeypatch):
    from ayris.workers import audio_worker

    events = []
    params = {"denoise": "off", "frame_ms": 20, "silence_ms": 700}
    settings = audio_worker._vad_settings_from_params
    monkeypatch.setattr(
        audio_worker,
        "_vad_settings_from_params",
        lambda options: replace(settings(options), engine=VadEngine.ENERGY),
    )
    context = SimpleNamespace(
        params=params,
        logger=lambda: logging.getLogger("wake-test"),
        emit=lambda kind, payload, **_kwargs: events.append((kind, dict(payload))),
    )
    worker = AudioWorker(context)
    capture = Capture()
    worker._capture = capture
    worker._build_detection(params)
    monkeypatch.setattr(worker, "_ensure_music_detector", lambda: None)

    def detector() -> SimpleNamespace:
        instance = SimpleNamespace(
            generation=1,
            phrases=(WakePhrase("айрис"),),
            settings=WakeWordSettings(),
            stats=WakeStats(running=True, loaded=True),
            push=lambda _: None,
        )

        def reset() -> None:
            instance.generation += 1

        def manual(source) -> WakeDetection:
            detection = WakeDetection(PTT_PHRASE, 1.0, engine=source)
            worker._on_wake(detection)
            return detection

        instance.reset = reset
        instance.trigger_manual = manual
        instance.stop = lambda: None
        return instance

    worker._wake = detector()
    worker._music = detector()
    worker._music_enabled = True
    worker._music_playing = True
    calls = []

    def verify(pcm, phrases) -> VerifiedWake:
        calls.append((pcm, phrases))
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    verifier = SimpleNamespace(sample_rate=16000, phrases=lambda _: ("айрис",), verify=verify)
    worker._wake_verifier = verifier

    def feed(pcm) -> None:
        capture.ring.write(pcm)
        worker._on_frames(pcm)

    return SimpleNamespace(
        worker=worker, capture=capture, events=events, verifier=verifier, calls=calls, feed=feed
    )


def candidate(harness):
    return WakeDetection("айрис", 0.54, generation=harness.worker._wake.generation)


def test_delayed_vosk_final_keeps_absolute_word_end_across_reset():
    class Decoder:
        def AcceptWaveform(self, _pcm) -> bool:  # noqa: N802
            return True

        def Result(self) -> str:  # noqa: N802
            return json.dumps({"text": "айрис", "result": [word(end=10.56)]})

        def Reset(self) -> None:  # noqa: N802
            pass

    engine = VoskKwsEngine()
    engine._spec = ModelSpec(phrases=(WakePhrase("айрис"),))
    engine._texts = frozenset({"айрис"})
    engine._recognizer = Decoder()
    engine._samples_seen = round(11.36 * 16000)
    detected = engine.process(bytes(2560))
    assert detected is not None
    assert detected.word_end_lag == pytest.approx(0.88)
    engine.reset()
    detected = engine.process(bytes(2560))
    assert detected is not None
    assert detected.word_end_lag == pytest.approx(0.96)


def test_delayed_name_uses_word_pcm_but_keeps_debounce_on_processed_frame():
    from ayris.audio.wake_word.manager import WakeWordDetector

    detector = WakeWordDetector(WakeWordSettings(phrases=(WakePhrase("айрис", 0.6),)))
    final = WakeDetection("айрис", 0.57, engine="vosk", word_end_lag=0.88)
    accepted = detector._decide(final, 11.44)
    assert accepted is not None
    assert accepted.timestamp == pytest.approx(10.56)
    assert detector._decide(final, 12.4) is None
    assert detector.stats.last_fired_sec == pytest.approx(11.44)


@pytest.mark.parametrize("lag", [-0.01, 1.21, float("nan"), float("inf"), 3.0])
def test_old_or_invalid_final_word_coordinates_do_not_open_dialogue(lag):
    from ayris.audio.wake_word.manager import WakeWordDetector

    detector = WakeWordDetector(WakeWordSettings(phrases=(WakePhrase("айрис", 0.6),)))
    assert detector._decide(WakeDetection("айрис", 0.9, word_end_lag=lag), 3.0) is None


def test_worker_verifies_delayed_name_at_word_end_without_losing_continuation(harness):
    from ayris.audio.stt.base import TranscriptSegment

    worker = harness.worker
    decoded = []
    # Кандидат обработан на 11.44 с; имя закончилось на 10.56 с.
    # Выбор окна от обработанного кадра уже исключал имя как устаревшее.
    pcm = array("h", [3000, -3000] * (12 * 8000)).tobytes()
    harness.feed(pcm)
    harness.verifier.verify = lambda *_: None

    def transcribe(audio) -> SimpleNamespace:
        decoded.append(audio.pcm)
        return SimpleNamespace(segments=(TranscriptSegment("айрис", 2440, 2920, 0.9187),))

    worker._wake_fallback_verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    worker._wake_timeline = (worker._wake, worker._wake.generation, 0, 0, 0)
    final = WakeDetection(
        "айрис",
        0.57,
        timestamp=10.56,
        engine="vosk",
        generation=worker._wake.generation,
        word_end_lag=0.88,
    )
    worker._on_wake(final)
    assert decoded == [pcm[round(7.56 * 32000) : round(11.56 * 32000)]]
    wakes = [event for kind, event in harness.events if kind == "wake_word"]
    assert len(wakes) == 1
    assert wakes[0]["position"] == round(10.56 * 16000)


@pytest.mark.parametrize("completed", [False, True])
def test_repeated_name_preserves_the_active_utterance_and_its_pcm(harness, monkeypatch, completed):
    """Повтор имени в follow-up не лишает координатор уже записанной команды."""
    worker = harness.worker
    scope = RequestScope("followup", 2)
    scoped_events = []
    emit = worker.emit

    def collect(kind, payload, **kwargs: object) -> None:
        scoped_events.append((kind, dict(payload), kwargs.get("scope", RequestScope())))
        emit(kind, payload, **kwargs)

    monkeypatch.setattr(worker, "emit", collect)
    worker.voice_context(
        {
            "enabled": True,
            "music": False,
            "session_id": scope.session_id,
            "request_generation": scope.generation,
        }
    )
    monkeypatch.setattr("ayris.workers.audio_worker.monotonic", lambda: 10.0)
    worker._listen_until = 15.0
    first = array("h", [12000, -12000] * 3200).tobytes()
    second = array("h", [9000, -9000] * 2400).tobytes()
    harness.feed(bytes(1600 * 32) + first)
    if completed:
        harness.feed(second + bytes(1000 * 32))
    events_before = list(scoped_events)
    deadline, revision = worker._listen_until, worker._wake_revision

    worker._on_wake(candidate(harness))

    assert worker._input_scope == worker._speech_scope == scope
    assert worker._listen_until == deadline and worker._wake_revision == revision
    assert scoped_events == events_before
    assert harness.calls == []
    if not completed:
        harness.feed(second + bytes(1000 * 32))
    endpoints = [(p, s) for k, p, s in scoped_events if k == "speech_ended" and p["accepted"]]
    assert len(endpoints) == 1 and endpoints[0][1] == scope
    endpoint = endpoints[0][0]
    with bind_lifetime(RequestLifetime(RequestScope("other", 3))):
        assert not worker.segment({"segment_id": endpoint["segment_id"]})["available"]
    with bind_lifetime(RequestLifetime(scope)):
        audio = worker.segment({"segment_id": endpoint["segment_id"]})
    expected = harness.capture.read_from(
        endpoint["start_position"],
        max_frames=endpoint["end_position"] - endpoint["start_position"],
    ).pcm
    assert audio["available"] and audio["pcm"] == expected
    assert first + second in audio["pcm"]


@pytest.mark.parametrize("fallback", [False, True])
def test_verifier_finishing_after_scope_assignment_cannot_erase_its_owner(harness, fallback):
    worker = harness.worker
    worker._music_enabled = worker._music_playing = False
    entered, release = threading.Event(), threading.Event()
    calls = []
    scope = RequestScope("followup", 2)
    harness.feed(bytes(96000))

    def verify(_pcm, _names) -> VerifiedWake | None:
        calls.append("primary")
        entered.set()
        assert release.wait(3)
        return None if fallback else VerifiedWake("айрис", 0.95, 1.8, 2.2)

    def verify_fallback(_pcm, _names) -> VerifiedWake:
        calls.append("fallback")
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    harness.verifier.verify = verify
    worker._wake_fallback_verifier = SimpleNamespace(
        sample_rate=16000, phrases=lambda _: ("айрис",), verify=verify_fallback
    )
    with ThreadPoolExecutor() as pool:
        future = pool.submit(worker._on_wake, candidate(harness))
        try:
            assert entered.wait(3)
            # Назначение owner при прежней generation не меняет wake_revision.
            worker.voice_context(
                {
                    "enabled": True,
                    "music": False,
                    "session_id": scope.session_id,
                    "request_generation": scope.generation,
                }
            )
            voice = array("h", [11000, -11000] * 4000).tobytes()
            harness.feed(voice + bytes(1000 * 32))
            endpoints = [p for k, p in harness.events if k == "speech_ended" and p["accepted"]]
            assert len(endpoints) == 1
            events_before = list(harness.events)
            revision, deadline = worker._wake_revision, worker._listen_until
        finally:
            release.set()
        future.result(timeout=3)
    assert calls == ["primary"]
    assert worker._input_scope == worker._speech_scope == scope
    assert worker._wake_revision == revision and worker._listen_until == deadline
    assert harness.events == events_before
    with bind_lifetime(RequestLifetime(scope)):
        audio = worker.segment({"segment_id": endpoints[0]["segment_id"]})
    assert audio["available"] and voice in audio["pcm"]


def test_manual_activation_can_replace_an_active_utterance(harness):
    worker = harness.worker
    scope = RequestScope("followup", 2)
    worker.voice_context(
        {
            "enabled": True,
            "music": False,
            "session_id": scope.session_id,
            "request_generation": scope.generation,
        }
    )
    worker._on_wake(WakeDetection(PTT_PHRASE, 1.0, engine="button"))
    wakes = [p for k, p in harness.events if k == "wake_word"]
    assert len(wakes) == 1 and wakes[0]["manual"]
    assert not worker._input_scope.active
    assert harness.calls == []


def test_vosk_worker_keeps_the_full_fixed_continuation(harness, monkeypatch):
    worker = harness.worker
    initial = bytes(96000)
    first_half = array("h", [8000, -8000] * 2400).tobytes()
    last_half = array("h", [7000, -7000] * 2400).tobytes()
    later = array("h", [2000, -2000] * 1600).tobytes()
    decoded = []
    model = SimpleNamespace(vosk_model_find_word=lambda text: 1 if text == "айрис" else -1)

    class Decoder:
        def __init__(self, *args: object) -> None:
            assert args == (model, 16000.0)

        def SetWords(self, enabled) -> None:  # noqa: N802
            assert enabled is True

        def AcceptWaveform(self, pcm) -> None:  # noqa: N802
            decoded.append(pcm)

        def FinalResult(self) -> str:  # noqa: N802
            return json.dumps({"result": [word(conf=1.0, start=2.73, end=3.12)]})

    worker._wake_verifier = VoskWakeVerifier(SimpleNamespace(KaldiRecognizer=Decoder), model)
    harness.feed(initial)
    waiting, partial = threading.Event(), threading.Event()
    wait = worker._detection_changed.wait

    def wait_for_frames(timeout) -> bool:
        waiting.set()
        if harness.capture.position >= 52800:
            partial.set()
        return wait(timeout)

    monkeypatch.setattr(worker._detection_changed, "wait", wait_for_frames)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(worker._on_wake, candidate(harness))
        assert waiting.wait(3)
        harness.feed(first_half)
        assert partial.wait(3)
        assert decoded == []
        harness.feed(last_half + later)
        future.result(timeout=3)
    assert decoded == [initial + first_half + last_half]
    wakes = [payload for kind, payload in harness.events if kind == "wake_word"]
    assert len(wakes) == 1
    assert wakes[0]["position"] == 48000


def test_wake_verifier_waits_for_complete_name_with_fixed_pcm_boundaries(harness, monkeypatch):
    worker = harness.worker
    initial = bytes(96000)
    tail = array("h", [8000, -8000] * 4800).tobytes()
    later = array("h", [2000, -2000] * 8000).tobytes()
    harness.feed(initial)
    harness.verifier.lookahead_sec = 0.6
    waiting = threading.Event()
    wait = worker._detection_changed.wait

    def wait_for_frames(timeout) -> bool:
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(worker._detection_changed, "wait", wait_for_frames)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(worker._on_wake, candidate(harness))
        assert waiting.wait(3)
        assert not harness.calls
        harness.feed(tail + later)
        future.result(timeout=3)
    assert harness.calls == [(initial + tail, ("айрис",))]
    assert len([p for k, p in harness.events if k == "wake_word"]) == 1


@pytest.mark.parametrize("change", ["tts", "mute", "manual", "generation", "gap", "device"])
def test_wake_continuation_is_cancelled_before_decode(harness, monkeypatch, change):
    worker = harness.worker
    harness.feed(bytes(96000))
    harness.verifier.lookahead_sec = 0.6
    waiting = threading.Event()
    wait = worker._detection_changed.wait

    def wait_for_frames(timeout) -> bool:
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(worker._detection_changed, "wait", wait_for_frames)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(worker._on_wake, candidate(harness))
        assert waiting.wait(3)
        if change == "tts":
            worker.voice_context({"tts": True})
        elif change == "mute":
            worker._microphone_muted = True
        elif change == "manual":
            worker.trigger_manual({})
        elif change == "generation":
            worker._wake.reset()
        elif change == "gap":
            harness.capture.ring.write(bytes(640))
            harness.feed(bytes(640))
        else:
            worker._on_state(CaptureState.STOPPED, "")
        future.result(timeout=3)
    assert not harness.calls
    wakes = [p for k, p in harness.events if k == "wake_word"]
    assert [p["manual"] for p in wakes] == ([True] if change == "manual" else [])


def test_capture_ring_ahead_of_admitted_frames_cannot_complete_verification(harness, monkeypatch):
    harness.feed(bytes(96000))
    harness.verifier.lookahead_sec = 0.6
    harness.capture.ring.write(bytes(600 * 32))
    monkeypatch.setattr("ayris.workers.audio_worker._MAX_CONTINUATION_WAIT_SEC", 0.02)
    harness.worker._on_wake(candidate(harness))
    assert not harness.calls
    assert not any(kind == "wake_word" for kind, _ in harness.events)


def test_continuation_timeout_does_not_confirm_a_truncated_name(harness, monkeypatch):
    harness.feed(bytes(96000))
    harness.verifier.lookahead_sec = 0.6
    monkeypatch.setattr("ayris.workers.audio_worker._MAX_CONTINUATION_WAIT_SEC", 0.02)
    harness.worker._on_wake(candidate(harness))
    assert not harness.calls
    assert not any(kind == "wake_word" for kind, _ in harness.events)


def test_queued_candidate_uses_its_audio_position_not_the_current_ring(harness):
    initial = bytes(96000)
    tail = array("h", [8000, -8000] * 4800).tobytes()
    later = array("h", [2000, -2000] * 16000).tobytes()
    harness.feed(initial)
    harness.feed(tail + later)
    harness.verifier.lookahead_sec = 0.6
    detection = replace(candidate(harness), timestamp=3.0)
    harness.worker._on_wake(detection)
    assert harness.calls == [(initial + tail, ("айрис",))]
    wakes = [event for kind, event in harness.events if kind == "wake_word"]
    assert len(wakes) == 1 and wakes[0]["position"] == 48000


@pytest.mark.parametrize("counter", ["dropped", "errors"])
def test_detector_discontinuity_cannot_verify_a_different_pcm_window(harness, counter):
    harness.feed(bytes(96000))
    worker = harness.worker
    worker._wake.stats = replace(worker._wake.stats, **{counter: 1})
    worker._on_wake(replace(candidate(harness), timestamp=3.0))
    assert not harness.calls
    assert not any(kind == "wake_word" for kind, _ in harness.events)


@pytest.mark.parametrize("counter", ["dropped", "errors"])
def test_detector_recovers_before_another_candidate_after_lost_audio(harness, counter):
    harness.feed(bytes(96000))
    worker = harness.worker
    stale = replace(candidate(harness), timestamp=3.0)
    worker._wake.stats = replace(worker._wake.stats, **{counter: 1})

    harness.feed(bytes(320))
    assert worker._wake.generation == stale.generation + 1
    assert worker._wake_timeline[2:] == (
        48000,
        worker._wake.stats.dropped,
        worker._wake.stats.errors,
    )
    assert worker._wake_eligible_from == 48000
    worker._on_wake(stale)
    assert not harness.calls

    voice = array("h", [4000, -4000] * 23920).tobytes()
    harness.feed(voice)
    worker._on_wake(replace(candidate(harness), timestamp=3.0))
    assert harness.calls == [(bytes(320) + voice, ("айрис",))]
    wakes = [payload for kind, payload in harness.events if kind == "wake_word"]
    assert len(wakes) == 1 and wakes[0]["position"] == 96000


@pytest.mark.parametrize("counter", ["dropped", "errors"])
def test_detector_gap_during_verification_reanchors_and_rejects_stale_result(harness, counter):
    harness.feed(bytes(96000))
    worker = harness.worker
    generation = worker._wake.generation

    def verify(_pcm, _phrases) -> VerifiedWake:
        worker._wake.stats = replace(worker._wake.stats, **{counter: 1})
        harness.feed(bytes(320))
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    harness.verifier.verify = verify
    worker._on_wake(replace(candidate(harness), timestamp=3.0))
    assert worker._wake.generation == generation + 1
    assert worker._wake_timeline[2] == 48000
    assert not any(kind == "wake_word" for kind, _ in harness.events)


@pytest.mark.parametrize("counter", ["dropped", "errors"])
@pytest.mark.parametrize("barge", [False, True])
def test_detector_discontinuity_during_verification_cannot_activate(request, counter, barge):
    harness = request.getfixturevalue("barge_harness" if barge else "harness")
    worker = harness.worker
    harness.feed(bytes(96000))
    generation = worker._wake.generation

    def verify(_pcm, _phrases) -> VerifiedWake:
        worker._wake.stats = replace(worker._wake.stats, **{counter: 1})
        return VerifiedWake("айрис", 0.95, 1.6, 2.0)

    harness.verifier.verify = verify
    worker._on_wake(replace(candidate(harness), timestamp=3.0))
    assert not any(kind in {"wake_word", "barge_in"} for kind, _ in harness.events)
    assert worker._barge_in_pending is None
    assert worker._wake.generation == generation + 1


@pytest.fixture
def barge_harness(harness, monkeypatch):
    """Синтетически принятый AEC; настоящая physical_acceptance остаётся False."""
    worker, capture = harness.worker, harness.capture
    capture.generation = 1
    capture.detection_ready = True
    capture.accepts = lambda frame: frame.generation == capture.generation and frame.revision == 1
    worker.voice_context(
        {"tts": True, "generation": 1, "session_id": "old", "request_generation": 1}
    )
    aec_status = {
        "physical_acceptance": True,
        "backend": "speexdsp-1.2.1",
        "driver_aec": "off",
        "state": "active",
        "sources": {"tts": {"unknown": False}, "ym": {"unknown": False}},
    }
    monkeypatch.setattr(worker._aec, "status", lambda: dict(aec_status))
    monkeypatch.setattr(
        worker._acoustic_acceptance,
        "permits",
        lambda *_: aec_status["physical_acceptance"],
    )
    scoped_events = []

    def emit(kind, payload, *, scope=None) -> None:
        harness.events.append((kind, dict(payload)))
        scoped_events.append((kind, dict(payload), scope))

    monkeypatch.setattr(worker, "emit", emit)

    def feed(pcm, *, trusted=True, discontinuity=False) -> None:
        capture.ring.write(pcm)
        from time import perf_counter

        now = perf_counter()
        frame = CapturedFrame(
            pcm,
            now,
            now,
            capture.generation,
            1,
            capture.position,
            aec_trustworthy=trusted,
            discontinuity=discontinuity,
        )
        worker._on_timed_frames(frame)

    harness.feed = feed
    harness.aec_status = aec_status
    harness.scoped_events = scoped_events
    harness.verifier.verify = lambda *_: VerifiedWake("айрис", 0.95, 1.6, 2.0)
    return harness


def test_openwakeword_barge_boost_is_used_only_for_spotting(barge_harness):
    h = barge_harness
    wake_pcm = []
    h.worker._wake.push = wake_pcm.append
    pcm = array("h", [100, -100] * 1600).tobytes()

    h.feed(pcm)
    assert wake_pcm == [array("h", [3200, -3200] * 1600).tobytes()]
    h.verifier.verify = lambda audio, _: h.calls.append(audio)
    h.worker._on_wake(candidate(h))

    assert h.calls == [pcm]
    assert not h.events


@pytest.mark.parametrize("outcome", ["original", "amplified", "confidence", "trust"])
def test_openwakeword_barge_checks_command_context_after_short_rejection(barge_harness, outcome):
    from ayris.audio.stt.base import TranscriptSegment

    h = barge_harness
    h.feed(array("h", [100, -100] * 48000).tobytes())
    windows = []

    def transcribe(audio) -> SimpleNamespace:
        windows.append((len(audio.pcm), array("h", audio.pcm[:2])[0]))
        if len(windows) == 1:
            return SimpleNamespace(segments=(TranscriptSegment("арист", 2500, 2950, 0.99),))
        if outcome == "trust":
            h.feed(bytes(320), trusted=False)
        low_confidence = outcome == "confidence" or (outcome == "amplified" and len(windows) == 2)
        return SimpleNamespace(
            segments=(
                TranscriptSegment("айрист", 2500, 2950, 0.79 if low_confidence else 0.91),
                TranscriptSegment("повтори", 3100, 3500, 0.97),
                TranscriptSegment("апельсин", 3800, 4400, 0.98),
            )
        )

    h.worker._wake_verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    h.worker._on_wake(
        WakeDetection(
            "айрис",
            0.84,
            timestamp=3.0,
            engine="openwakeword",
            generation=h.worker._wake.generation,
        )
    )

    expected = [(round(3.6 * 32000), 100), (round(5.4 * 32000), 100)]
    if outcome in ("amplified", "confidence"):
        expected.append((round(5.4 * 32000), 400))
    assert windows == expected
    barges = [event for kind, event in h.events if kind == "barge_in"]
    if outcome in ("original", "amplified"):
        assert len(barges) == 1 and barges[0]["position"] == 48000
    else:
        assert not barges


@pytest.mark.parametrize("address", ["айрис", "арис"])
def test_openwakeword_idle_checks_command_context_after_short_rejection(harness, address):
    from ayris.audio.stt.base import TranscriptSegment

    pcm = array("h", [100, -100] * 44000).tobytes()
    harness.feed(pcm)
    windows = []

    def transcribe(audio) -> SimpleNamespace:
        windows.append(audio.pcm)
        name = "арис" if len(windows) == 1 else address
        return SimpleNamespace(
            segments=(
                TranscriptSegment(name, 2500, 2950, 0.94),
                TranscriptSegment("проверка", 3100, 3500, 0.97),
                TranscriptSegment("два", 3800, 4200, 0.98),
            )
        )

    worker = harness.worker
    worker._wake_verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    worker._on_wake(replace(candidate(harness), timestamp=3.0, engine="openwakeword"))

    assert windows == [pcm[: 57600 * 2], pcm[: 86400 * 2]]
    assert [event["position"] for kind, event in harness.events if kind == "wake_word"] == (
        [48000] if address == "айрис" else []
    )


def barge_token(harness, *, tts=False):
    event = next(payload for kind, payload in harness.events if kind == "barge_in")
    return {
        "tts": tts,
        "generation": 2,
        "session_id": "new",
        "request_generation": 2,
        "barge_in_generation": event["input_generation"],
        "barge_in_position": event["position"],
    }


def test_barge_in_status_requires_working_aec(harness):
    status = harness.worker._barge_in_status_locked()
    assert status["available"] is False
    assert status["reason"] == "backend_unavailable"
    assert status["fallback"] == "ptt"


@pytest.fixture
def webrtc_barge_harness(barge_harness):
    h = barge_harness
    h.aec_status.update(
        backend=WEBRTC_BACKEND,
        physical_acceptance=False,
        route_problem="",
        route_revision=1,
        sources={
            "tts": {"unknown": False, "ended": False},
            "ym": {"unknown": False, "ended": True},
        },
    )
    return h


def test_webrtc_barge_in_accepts_live_route_without_a_receipt(webrtc_barge_harness):
    h = webrtc_barge_harness
    assert h.worker._barge_in_status_locked()["available"]
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())
    h.worker._on_wake(candidate(h))
    assert h.worker.voice_context(barge_token(h, tts=True))["barge_in_handoff"]
    assert h.aec_status["physical_acceptance"] is False


def test_voice_stop_is_independent_of_the_name_and_music_shortcuts(webrtc_barge_harness):
    h = webrtc_barge_harness
    worker = h.worker
    worker._wake_verifier = None
    worker._music_enabled = False
    h.aec_status["sources"]["ym"]["ended"] = False
    pcm = bytes(3200)
    fed = []
    worker._music.push = fed.append
    h.feed(pcm)
    assert fed == [pcm]

    generation = worker._music.generation
    worker._on_music(WakeDetection("стоп", 0.95, generation=generation))
    worker._on_music(WakeDetection("стоп", 0.95, generation=generation))
    events = [(kind, scope) for kind, _, scope in h.scoped_events]
    assert events == [("voice_stop", RequestScope("old", 1))]
    assert worker._listen_until == 0
    assert worker._barge_in_pending is None


@pytest.mark.parametrize(
    "failure", ["untrusted", "discontinuity", "route", "mute", "epoch", "drops"]
)
def test_voice_stop_drops_a_candidate_if_the_input_changes(webrtc_barge_harness, failure):
    h = webrtc_barge_harness
    worker = h.worker
    h.feed(bytes(3200))
    detection = WakeDetection("стоп", 0.95, generation=worker._music.generation)
    if failure == "untrusted":
        h.feed(bytes(3200), trusted=False)
    elif failure == "discontinuity":
        h.feed(bytes(3200), discontinuity=True)
    elif failure == "route":
        h.aec_status["route_revision"] += 1
    elif failure == "mute":
        worker._microphone_muted = True
    elif failure == "epoch":
        worker.voice_context({"tts": True, "render_epoch": 2})
    else:
        worker._music.stats = replace(worker._music.stats, dropped=1)
    worker._on_music(detection)
    assert not any(kind == "voice_stop" for kind, _ in h.events)


@pytest.mark.parametrize("mode,armed", [("hybrid", True), ("ptt", False)])
def test_voice_stop_respects_ptt_while_waiting_for_activation(harness, mode, armed):
    worker = harness.worker
    worker.params["mic_mode"] = mode
    worker.voice_context({"generation": 2, "music": False})
    harness.feed(bytes(3200))
    worker._on_music(WakeDetection("стоп", 0.95, generation=worker._music.generation))
    assert any(kind == "voice_stop" for kind, _ in harness.events) is armed


def test_ptt_music_shortcut_still_pauses_music_outside_a_turn(harness):
    worker = harness.worker
    worker.params["mic_mode"] = "ptt"
    worker.voice_context({"generation": 2, "music": True})
    harness.feed(bytes(3200))
    worker._on_music(WakeDetection("стоп", 0.95, generation=worker._music.generation))
    assert [kind for kind, _ in harness.events if kind != "input_ready"] == ["music_command"]


@pytest.mark.parametrize("change", ["endpoint", "reference", "music", "probe_expired"])
def test_webrtc_barge_in_blocks_unverified_input(webrtc_barge_harness, change):
    h = webrtc_barge_harness
    wake_pcm = []
    h.worker._wake.push = wake_pcm.append
    if change == "endpoint":
        h.aec_status["route_problem"] = "render_route_unverified"
    elif change == "reference":
        h.aec_status["sources"]["tts"]["unknown"] = True
    elif change == "music":
        h.aec_status["sources"]["ym"]["ended"] = False
    else:
        h.worker._diagnostic_token = "a" * 32
    assert not h.worker._barge_in_status_locked()["available"]
    h.feed(bytes(3200))
    assert not wake_pcm and not h.events


def test_webrtc_route_change_rejects_pending_handoff(webrtc_barge_harness):
    h = webrtc_barge_harness
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())
    h.worker._on_wake(candidate(h))
    token = barge_token(h, tts=True)
    h.aec_status["route_revision"] += 1
    assert not h.worker.voice_context(token)["barge_in_handoff"]
    assert not h.worker._segments
    h.feed(bytes(3200))
    assert h.worker._barge_in_status_locked()["available"]


@pytest.mark.parametrize(
    "changes,options,reason",
    [
        ({"physical_acceptance": False}, {}, "physical_acceptance_missing"),
        ({"backend": ""}, {}, "backend_unavailable"),
        ({"driver_aec": "unknown"}, {}, "driver_aec_not_off"),
        ({}, {"capture_ready": False}, "capture_unavailable"),
        ({}, {"wake_ready": False}, "wake_unavailable"),
        ({}, {"verifier_ready": False}, "verifier_unavailable"),
        ({}, {"muted": True}, "microphone_blocked"),
        ({"state": "awaiting_reference"}, {}, "reference_unavailable"),
        (
            {"sources": {"tts": {"unknown": False}, "ym": {"unknown": True}}},
            {},
            "reference_unavailable",
        ),
    ],
)
def test_barge_in_capability_fails_closed(barge_harness, changes, options, reason):
    args = {"capture_ready": True, "wake_ready": True, "verifier_ready": True, **options}
    status = barge_in_capability({**barge_harness.aec_status, **changes}, **args)
    assert status["available"] is False
    assert status["reason"] == reason


@pytest.mark.parametrize("failure", ["frame", "reference", "physical", "discontinuity"])
def test_tts_never_passes_untrusted_pcm_to_wake_or_music(barge_harness, failure):
    h = barge_harness
    wake_pcm, music_pcm = [], []
    h.worker._wake.push = wake_pcm.append
    h.worker._music.push = music_pcm.append
    if failure == "reference":
        h.aec_status["state"] = "awaiting_reference"
    elif failure == "physical":
        h.aec_status["physical_acceptance"] = False
    h.feed(bytes(3200), trusted=failure != "frame", discontinuity=failure == "discontinuity")
    assert not wake_pcm and not music_pcm and not h.events


def test_lost_new_render_epoch_cannot_reuse_previous_idle_or_barge_handoff(barge_harness):
    from ayris.audio.render_reference import RenderTap

    h = barge_harness
    transport_failed = False

    def sink(packet) -> None:
        if transport_failed:
            raise RuntimeError("reference transport blocked")
        h.aec_status["sources"]["tts"] = {
            "epoch": packet.epoch,
            "unknown": not packet.pcm and packet.reason == "output_active",
            "ended": packet.reason == "output_idle",
        }

    tap = RenderTap("tts", 16000, 1, sink)
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
    tap.idle()
    old_epoch = h.aec_status["sources"]["tts"]["epoch"]
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())
    h.worker._on_wake(candidate(h))
    assert h.worker._barge_in_pending is not None
    token = barge_token(h, tts=True)
    transport_failed = True
    ticket = tap.begin()
    reply = h.worker.voice_context({**token, "render_epoch": ticket.epoch})
    assert not reply["barge_in_handoff"]
    assert reply["render_epoch"] == ticket.epoch > old_epoch
    assert h.worker._barge_in_pending is None
    assert not h.worker._barge_in_status_locked()["available"]
    wake_pcm = []
    h.worker._wake.push = wake_pcm.append
    for _ in range(3):
        tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
        h.feed(bytes(320), trusted=True)
    assert not wake_pcm
    assert h.aec_status["sources"]["tts"]["epoch"] == old_epoch
    transport_failed = False
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
    assert h.aec_status["sources"]["tts"]["epoch"] >= ticket.epoch
    assert h.worker._barge_in_status_locked()["available"]
    tap.idle()
    # Подтверждённый idle нужной эпохи допускается и до запоздалого tts=False.
    assert h.worker._tts_active
    assert h.worker._barge_in_status_locked()["available"]


def test_barge_handoff_preserves_finished_and_active_pcm(barge_harness):
    h = barge_harness
    first = array("h", [12000, -12000] * 4000).tobytes()
    second = array("h", [7000, -7000] * 4000).tobytes()
    captured = bytes(1600 * 32) + first + bytes(900 * 32) + second
    h.feed(captured)
    assert not h.events
    h.worker._on_wake(candidate(h))
    assert [kind for kind, _ in h.events] == ["barge_in"]
    assert h.scoped_events[0][2] == RequestScope("old", 1)
    token = barge_token(h, tts=True)
    assert h.worker.voice_context(token)["barge_in_handoff"] is True
    assert all(
        scope == RequestScope("new", 2) for kind, _, scope in h.scoped_events if kind != "barge_in"
    )
    assert not any(kind == "wake_word" for kind, _ in h.events)
    h.worker.voice_context(
        {"tts": False, "generation": 3, "session_id": "new", "request_generation": 2}
    )
    tail = bytes(1000 * 32)
    h.feed(tail)
    captured += tail
    replay = [payload for kind, payload in h.events if kind == "speech_ended"]
    assert len(replay) == 2 and replay[0]["handoff_pending"] is True
    assert replay[0]["input_generation"] == 2 and replay[1]["input_generation"] == 3
    parts = []
    with bind_lifetime(RequestLifetime(RequestScope("new", 2))):
        for event in replay:
            answer = h.worker.segment({"segment_id": event["segment_id"]})
            assert answer["available"]
            assert (
                answer["pcm"] == captured[event["start_position"] * 2 : event["end_position"] * 2]
            )
            parts.append(answer["pcm"])
    assert first in b"".join(parts) and second in b"".join(parts)


@pytest.mark.parametrize("block_frames", [80, 319, 1600])
def test_barge_stt_preserves_admitted_pcm_before_denoising(barge_harness, block_frames):
    """Неполные DenoiseStream блоки не меняют STT PCM и его координаты."""
    h = barge_harness
    denoise = DenoiseStream(DenoiseSettings(mode=DenoiseMode.SPECTRAL))

    def attenuate(pcm) -> bytes:
        values = array("h")
        values.frombytes(pcm)
        return array("h", (value // 2 for value in values)).tobytes()

    denoise._denoiser = SimpleNamespace(
        engine=DenoiseEngine.GATE,
        process=attenuate,
        reset=lambda: None,
    )
    h.worker._denoise = denoise
    first = bytes(1600 * 32) + array("h", [12000, -12000] * 4800).tobytes()
    for offset in range(0, len(first), block_frames * 2):
        h.feed(first[offset : offset + block_frames * 2])
    h.worker._on_wake(candidate(h))
    assert h.worker.voice_context(barge_token(h))["barge_in_handoff"]
    tail = bytes(1000 * 32)
    for offset in range(0, len(tail), block_frames * 2):
        h.feed(tail[offset : offset + block_frames * 2])
    (event,) = [p for kind, p in h.events if kind == "speech_ended" and p.get("accepted")]
    with bind_lifetime(RequestLifetime(RequestScope("new", 2))):
        segment = h.worker.segment({"segment_id": event["segment_id"]})
    assert segment["available"]
    captured = first + tail
    expected = captured[event["start_position"] * 2 : event["end_position"] * 2]
    assert segment["pcm"] == expected
    assert segment["pcm"] != attenuate(expected)
    assert first[1600 * 32 :] in segment["pcm"]


@pytest.mark.parametrize("ack_before_end", [True, False])
def test_real_aec_state_preserves_command_across_delayed_stop_ack(
    barge_harness, monkeypatch, ack_before_end
):
    """Настоящий учёт reference, синтетические DSP/имя/акустический допуск."""
    h = barge_harness

    class Passthrough:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process(self, capture: bytes, _reference: bytes) -> bytes:
            return capture

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    aec = EchoCanceller(
        AecSettings(mode="speex", driver_aec="off", alignment_ms=0), factory=Passthrough
    )
    real_status = aec.status
    monkeypatch.setattr(h.worker, "_aec", aec)
    first = array("h", [12000, -12000] * 4000).tobytes()
    captured = bytes(1600 * 32) + first
    aec.enqueue(
        [
            RenderPacket("tts", 1, 1, 10, 16000, 1, bytes(len(captured))),
            RenderPacket("ym", 1, 1, 9, 16000, 1, reason="output_idle"),
        ]
    )
    try:
        frame = aec.process_frame(captured, 10)
        h.feed(frame.pcm, trusted=frame.trustworthy)
        h.worker._on_wake(candidate(h))
        token = barge_token(h, tts=True)
        if ack_before_end:
            assert h.worker.voice_context(token)["barge_in_handoff"]
        at = 10 + len(captured) / 32000
        aec.enqueue([RenderPacket("tts", 1, 2, at, 16000, 1, reason="output_abort")])
        continuation = array("h", [7000, -7000] * 160).tobytes()
        for index in range(30):  # 600 мс после end, больше filter_ms=256.
            frame = aec.process_frame(continuation, at + index * 0.02)
            h.feed(frame.pcm, trusted=frame.trustworthy)
            captured += continuation
        result = h.worker.voice_context({**token, "tts": False, "generation": 3})
        if not ack_before_end:
            assert result["barge_in_handoff"]
        tail = bytes(1000 * 32)
        h.feed(tail)
        captured += tail
        replay = [payload for kind, payload in h.events if kind == "speech_ended"]
        assert len(replay) == 1 and replay[0]["accepted"]
        with bind_lifetime(RequestLifetime(RequestScope("new", 2))):
            answer = h.worker.segment({"segment_id": replay[0]["segment_id"]})
        assert answer["available"]
        assert (
            answer["pcm"]
            == captured[replay[0]["start_position"] * 2 : replay[0]["end_position"] * 2]
        )
        assert first + continuation * 30 in answer["pcm"]
        assert real_status()["physical_acceptance"] is False
    finally:
        aec.close()


def test_stop_begin_preserves_trusted_pcm_before_abort_confirmation(barge_harness, monkeypatch):
    """Capture обрабатывает сохранённый PCM, пока stop writer ещё выполняется."""
    h = barge_harness

    class Passthrough:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process(self, capture: bytes, _reference: bytes) -> bytes:
            return capture

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    aec = EchoCanceller(
        AecSettings(mode="speex", driver_aec="off", alignment_ms=0), factory=Passthrough
    )
    monkeypatch.setattr(h.worker, "_aec", aec)
    first = bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes()
    aec.enqueue(
        [
            RenderPacket("tts", 1, 1, 10, 16000, 1, bytes(len(first) + 16000)),
            RenderPacket("ym", 1, 1, 9, 16000, 1, reason="output_idle"),
        ]
    )
    try:
        processed = aec.process_frame(first, 10)
        h.feed(processed.pcm, trusted=processed.trustworthy)
        h.worker._on_wake(candidate(h))
        token = barge_token(h, tts=True)
        at = 10 + len(first) / 32000
        aec.enqueue([RenderPacket("tts", 1, 2, at + 0.1, 16000, 1, reason="output_stopping")])
        continuation = array("h", [7000, -7000] * 160).tobytes()
        processed = aec.process_frame(continuation, at)
        assert processed.trustworthy
        h.feed(processed.pcm, trusted=processed.trustworthy)
        aec.enqueue([RenderPacket("tts", 1, 3, at + 0.11, 16000, 1, reason="output_abort")])
        processed = aec.process_frame(continuation, at + 0.02)
        assert processed.trustworthy
        h.feed(processed.pcm, trusted=processed.trustworthy)
        assert h.worker.voice_context({**token, "tts": False})["barge_in_handoff"]
        h.feed(bytes(1000 * 32))
        replay = [p for kind, p in h.events if kind == "speech_ended" and p.get("accepted")]
        assert len(replay) == 1
        with bind_lifetime(RequestLifetime(RequestScope("new", 2))):
            segment = h.worker.segment({"segment_id": replay[0]["segment_id"]})
        assert segment["available"] and first[1600 * 32 :] + continuation * 2 in segment["pcm"]
    finally:
        aec.close()


@pytest.mark.parametrize("alignment_ms", [0, 60])
@pytest.mark.parametrize("mode", ["speex", "webrtc"])
def test_player_abort_during_capture_does_not_erase_pending_command(
    barge_harness, monkeypatch, alignment_ms, mode
):
    h = barge_harness

    class Passthrough:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process(self, capture: bytes, _reference: bytes) -> bytes:
            return capture

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    aec = EchoCanceller(
        AecSettings(mode=mode, driver_aec="off", alignment_ms=alignment_ms), factory=Passthrough
    )
    monkeypatch.setattr(h.worker, "_aec", aec)
    clock = SimpleNamespace(now=10.0, perf_counter_ns=lambda: 1)
    clock.perf_counter = lambda: clock.now
    monkeypatch.setattr("ayris.audio.render_reference.time", clock)
    monkeypatch.setattr("ayris.audio.aec.time", clock)

    def route() -> StreamRoute:
        return StreamRoute(
            "a" * 32, "b" * 64, 0, clock.now, 16000, 1, "int16", True, "reported_effects_off"
        )

    tap = RenderTap("tts", 16000, 1, lambda packet: aec.enqueue([packet]), route_snapshot=route)
    first = bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes()
    tap.commit(tap.begin(), bytes(len(first) + 16000), SimpleNamespace(latency=0.02))
    aec.enqueue([RenderPacket("ym", 1, 1, 9, 16000, 1, reason="output_idle")])
    at = 10.02 + len(first) / 32000
    answers = []
    stop_entered, capture_done = threading.Event(), threading.Event()

    def stop() -> bool:
        stop_entered.set()
        assert capture_done.wait(3)
        clock.now += 0.01
        return True

    def capture_while_stopping() -> None:
        assert stop_entered.wait(3)
        aec.set_capture_route(route())
        # Другой поток обрабатывает допущенный PCM, пока driver stop не завершён.
        continuation = array("h", [7000, -7000] * 160).tobytes()
        processed = aec.process_frame(continuation, at)
        assert processed.trustworthy
        h.feed(processed.pcm, trusted=processed.trustworthy)
        answers.append(h.worker.voice_context(barge_token(h, tts=True)))
        capture_done.set()

    player = TtsPlayer(SimpleNamespace())
    player._stream = SimpleNamespace(tap=tap, stream=SimpleNamespace(stop=stop))
    try:
        aec.set_capture_route(route())
        processed = aec.process_frame(first, 10.02)
        assert processed.trustworthy
        h.feed(processed.pcm, trusted=processed.trustworthy)
        h.worker._on_wake(candidate(h))
        clock.now = at + 0.1
        with ThreadPoolExecutor(max_workers=2) as pool:
            capture_task = pool.submit(capture_while_stopping)
            stop_task = pool.submit(player._abort_stream)
            try:
                capture_task.result(timeout=3)
            finally:
                capture_done.set()
            stop_task.result(timeout=3)
        assert len(answers) == 1 and answers[0]["barge_in_handoff"]
        assert not any(p.get("reason") == "flush" for kind, p in h.events if kind == "speech_ended")
        assert aec.status()["physical_acceptance"] is False
    finally:
        player._stream = None
        aec.close()


@pytest.mark.parametrize("terminal", [None, "output_error"])
def test_unconfirmed_or_failed_stop_does_not_admit_new_audio(barge_harness, monkeypatch, terminal):
    h = barge_harness

    class Passthrough:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process(self, capture: bytes, _reference: bytes) -> bytes:
            return capture

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    aec = EchoCanceller(
        AecSettings(mode="speex", driver_aec="off", alignment_ms=0), factory=Passthrough
    )
    monkeypatch.setattr(h.worker, "_aec", aec)
    aec.enqueue(
        [
            RenderPacket("tts", 1, 1, 10, 16000, 1, bytes(16000)),
            RenderPacket("ym", 1, 1, 9, 16000, 1, reason="output_idle"),
        ]
    )
    try:
        assert aec.process_frame(bytes(640), 10).trustworthy
        aec.enqueue([RenderPacket("tts", 1, 2, 10.02, 16000, 1, reason="output_stopping")])
        if terminal:
            aec.enqueue([RenderPacket("tts", 1, 3, 10.03, 16000, 1, reason=terminal)])
        processed = aec.process_frame(bytes(640), 10.02)
        assert not processed.trustworthy
        assert aec.status()["state"] != "active"
    finally:
        aec.close()


@pytest.mark.parametrize(
    "failure",
    ["trust", "gap", "mute", "device", "scope", "expired", "token", "aec", "verifier"],
)
def test_barge_handoff_invalidations_do_not_keep_partial_audio(barge_harness, monkeypatch, failure):
    h = barge_harness
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())
    h.worker._on_wake(candidate(h))
    token = barge_token(h, tts=True)
    if failure == "trust":
        h.feed(bytes(320), trusted=False)
    elif failure == "gap":
        h.feed(bytes(320), discontinuity=True)
    elif failure == "mute":
        h.worker._microphone_muted = True
    elif failure == "device":
        h.capture.generation += 1
    elif failure == "scope":
        h.worker.voice_context({"tts": True, "session_id": "other", "request_generation": 3})
    elif failure == "expired":
        h.worker._barge_in_pending["created_at"] -= 13
    elif failure == "token":
        token["barge_in_position"] += 1
    elif failure == "aec":
        # Статус изменился после проверки имени, новых PCM-кадров ещё нет.
        h.aec_status["physical_acceptance"] = False
    elif failure == "verifier":
        h.worker._wake_verifier = None
    assert h.worker.voice_context(token)["barge_in_handoff"] is False
    assert not h.worker._segments and h.worker._speech_start is None
    assert not any(p.get("handoff_replay") for _, p in h.events)


def test_trust_loss_after_handoff_cancels_only_new_scope(barge_harness):
    h = barge_harness
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())
    h.worker._on_wake(candidate(h))
    assert h.worker.voice_context(barge_token(h, tts=True))["barge_in_handoff"]
    h.feed(bytes(320), trusted=False)
    flushes = [
        (p, scope)
        for kind, p, scope in h.scoped_events
        if kind == "speech_ended" and p.get("reason") == "flush"
    ]
    assert len(flushes) == 1 and flushes[0][1] == RequestScope("new", 2)
    assert not h.worker._segments and h.worker._speech_start is None


def test_aec_loss_at_output_end_revokes_handoff_without_next_frame(barge_harness):
    h = barge_harness
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())
    h.worker._on_wake(candidate(h))
    assert h.worker.voice_context(barge_token(h, tts=True))["barge_in_handoff"]
    h.aec_status["physical_acceptance"] = False
    h.worker.voice_context(
        {"tts": False, "generation": 3, "session_id": "new", "request_generation": 2}
    )
    flushes = [
        scope
        for kind, payload, scope in h.scoped_events
        if kind == "speech_ended" and payload.get("reason") == "flush"
    ]
    assert flushes == [RequestScope("new", 2)]
    assert not h.worker._segments and h.worker._speech_start is None


@pytest.mark.parametrize("ready", [True, False])
def test_runtime_barge_status_reads_existing_worker_only(barge_harness, ready):
    calls = []
    expected = barge_harness.worker._barge_in_status_locked()

    def call(*args: object, **kwargs: object) -> dict[str, object]:
        calls.append((args, kwargs))
        return {"running": True, "barge_in": expected}

    control = SimpleNamespace(is_ready=lambda _: ready, call_sync=call)
    status = barge_in_runtime_status(control)
    if ready:
        assert status == expected
        assert calls == [(("audio", "status", {}), {"timeout": 2.0, "autostart": False})]
    else:
        assert status["available"] is False and status["fallback"] == "ptt"
        assert calls == []


@pytest.mark.parametrize(
    "failure", ["worker", "offline", "missing", "string_bool", "reason", "address", "fallback"]
)
def test_runtime_barge_status_fails_closed(barge_harness, failure):
    result = barge_harness.worker._barge_in_status_locked()
    if failure == "string_bool":
        result["available"] = "true"
    elif failure == "reason":
        result["reason"] = "unknown"
    elif failure == "address":
        result["requires_address"] = False
    elif failure == "fallback":
        result["fallback"] = ""

    def call(*_args: object, **_kwargs: object) -> dict[str, object]:
        if failure == "worker":
            raise RuntimeError("worker stopped")
        return {
            "running": failure != "offline",
            "barge_in": None if failure == "missing" else result,
        }

    control = SimpleNamespace(is_ready=lambda _: True, call_sync=call)
    status = barge_in_runtime_status(control)
    assert status["available"] is False
    assert status["fallback"] == "ptt" and "PTT" in status["message"]


@pytest.mark.parametrize("change", ["trust", "tts", "mute", "device"])
def test_late_barge_verifier_cannot_interrupt_old_output(barge_harness, change):
    h = barge_harness
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())

    def verify(*_: object) -> VerifiedWake:
        if change == "trust":
            h.feed(bytes(320), trusted=False)
        elif change == "tts":
            h.worker.voice_context({"tts": False, "generation": 2})
        elif change == "mute":
            h.worker._microphone_muted = True
        elif change == "device":
            h.capture.generation += 1
        return VerifiedWake("айрис", 0.95, 1.6, 2.0)

    h.verifier.verify = verify
    h.worker._on_wake(candidate(h))
    assert not any(kind == "barge_in" for kind, _ in h.events)


@pytest.mark.parametrize("outcome", ["name", "old_name", "low_score", "lost_reference", "error"])
def test_partial_vosk_during_tts_verifies_early_on_trusted_audio(barge_harness, outcome):
    from ayris.audio.stt.base import TranscriptSegment

    h = barge_harness
    h.feed(bytes(32000 * 3) + bytes(6400))
    decoded = []
    ordinary = []

    def transcribe(audio) -> SimpleNamespace:
        decoded.append(len(audio.pcm))
        if outcome == "lost_reference":
            h.feed(bytes(320), trusted=False)
        if outcome == "error":
            raise RuntimeError("decoder failed")
        end = 2500 if outcome == "old_name" else 3080
        score = 0.79 if outcome == "low_score" else 0.94
        return SimpleNamespace(segments=(TranscriptSegment("айрис", end - 320, end, score),))

    h.worker._wake_fallback_verifier = GigaAmWakeVerifier(SimpleNamespace(transcribe=transcribe))
    h.verifier.verify = lambda *_: ordinary.append(True) or VerifiedWake("айрис", 0.95, 2.7, 3.0)
    detection = WakeDetection(
        "айрис", 0.7, timestamp=3.0, engine="vosk", generation=h.worker._wake.generation
    )
    h.worker._on_wake(detection)
    assert decoded == [round(3.2 * 32000)]
    assert bool(ordinary) == (outcome in {"old_name", "low_score", "error"})
    assert sum(kind == "barge_in" for kind, _ in h.events) == int(outcome != "lost_reference")


def test_barge_in_worker_event_translation():
    from ayris.core.events import BargeInDetected
    from ayris.workers.audio_worker import translate_audio_event

    event = translate_audio_event(
        "barge_in",
        {
            "phrase": "айрис",
            "confidence": 0.91,
            "engine": "vosk",
            "input_generation": 4,
            "monotonic_ns": 123,
            "position": 48000,
        },
    )
    assert isinstance(event, BargeInDetected)
    assert event == BargeInDetected(
        phrase="айрис",
        confidence=0.91,
        engine="vosk",
        input_generation=4,
        monotonic_ns=123,
        sample_position=48000,
        at=event.at,
    )


def test_endpoint_retry_preserves_active_pcm_and_updates_next_capture(harness):
    worker = harness.worker
    original = worker.endpoint({})["actual"]
    voice = array("h", [12000, -12000] * 4000).tobytes()
    harness.feed(voice)
    request = {"endpoint_profile": "dictation", "silence_ms": 1440, "max_utterance_sec": 47}
    status = worker.endpoint(request)
    assert status["actual"] == original
    assert status["pending"]["profile"] == "dictation"
    assert worker.params["endpoint_profile"] == "dictation"
    assert not any(p.get("reason") == "flush" for _, p in harness.events)
    harness.feed(bytes(original["silence_ms"] * 32))
    events = [p for kind, p in harness.events if kind == "speech_ended"]
    assert len(events) == 1
    pcm = worker.segment({"segment_id": events[0]["segment_id"]})["pcm"]
    assert pcm.startswith(voice)
    status = worker.endpoint({})
    assert status["actual"]["profile"] == "dictation" and status["pending"] is None
    request["endpoint_profile"] = "custom"
    status = worker.endpoint(request)
    assert status["actual"]["silence_ms"] == 1440
    assert status["actual"]["max_utterance_ms"] == 47000
    worker._configure_detection(worker.params)
    assert worker.endpoint({}) == status


@pytest.mark.parametrize(
    "field,value",
    [
        ("endpoint_profile", "unknown"),
        ("silence_ms", True),
        ("silence_ms", 50),
        ("max_utterance_sec", float("nan")),
        ("max_utterance_sec", True),
    ],
)
def test_invalid_endpoint_retry_is_atomic(harness, field, value):
    worker = harness.worker
    previous = worker.endpoint({})
    params = dict(worker.params)
    request = {
        "endpoint_profile": "custom",
        "silence_ms": 1440,
        "max_utterance_sec": 47,
        field: value,
    }
    with pytest.raises(ValueError):
        worker.endpoint(request)
    assert worker.endpoint({}) == previous
    assert worker.params == params


def test_paused_music_keeps_shortcuts_and_requires_wake_confirmation(harness):
    worker = harness.worker
    worker.voice_context({"enabled": True, "music": True, "music_playing": False, "generation": 2})
    harness.feed(bytes(96000))
    worker._on_wake(candidate(harness))
    assert len(harness.calls) == 1
    assert any(kind == "wake_word" for kind, _ in harness.events)
    worker._on_music(WakeDetection("продолжай", 0.95, generation=worker._music.generation))
    assert any(kind == "music_command" for kind, _ in harness.events)


@pytest.mark.parametrize("music,playing", [(False, False), (True, False), (True, True)])
def test_every_voice_wake_requires_confirmation(harness, music, playing):
    worker = harness.worker
    worker.voice_context(
        {"enabled": True, "music": music, "music_playing": playing, "generation": 2}
    )
    harness.feed(bytes(96000))
    worker._on_wake(candidate(harness))
    assert len(harness.calls) == 1
    assert any(kind == "wake_word" for kind, _ in harness.events)


@pytest.mark.parametrize("music,playing", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("failure", ["unconfirmed", "missing", "names", "vocabulary", "decoder"])
def test_high_score_without_confirmed_address_never_opens_listening(
    harness, music, playing, failure
):
    worker = harness.worker
    worker.voice_context(
        {"enabled": True, "music": music, "music_playing": playing, "generation": 2}
    )
    harness.feed(bytes(96000))

    def broken(*_args: object) -> Never:
        raise RuntimeError("verification unavailable")

    if failure == "missing":
        worker._wake_verifier = None
    elif failure == "names":
        harness.verifier.phrases = lambda _: ()
    elif failure == "vocabulary":
        harness.verifier.phrases = broken
    elif failure == "decoder":
        harness.verifier.verify = broken
    else:
        harness.verifier.verify = lambda *_: None
    worker._on_wake(replace(candidate(harness), score=0.9499))
    stored_segment(harness, start=2.5, end=3.0)
    assert not any(kind == "wake_word" for kind, _ in harness.events)
    assert not any(p["after_wake"] for kind, p in harness.events if kind == "speech_ended")
    assert worker._listen_until == 0


def test_manual_activation_does_not_require_verifier_or_captured_audio(harness):
    harness.worker._wake_verifier = None
    harness.worker._capture = None
    harness.worker.trigger_manual({})
    wakes = [p for kind, p in harness.events if kind == "wake_word"]
    assert len(wakes) == 1 and wakes[0]["manual"]
    assert not harness.calls


@pytest.mark.parametrize("failure", ["loading", "missing", "names", "vocabulary"])
def test_wake_readiness_includes_independent_confirmation(harness, failure):
    worker = harness.worker
    if failure in {"loading", "missing"}:
        worker._wake_verifier = None
        worker._music_loading = failure == "loading"
        worker._music_error = "" if worker._music_loading else "Vosk недоступен."
    elif failure == "names":
        harness.verifier.phrases = lambda _: ()
    else:

        def broken(*_args: object) -> Never:
            raise RuntimeError("vocabulary unavailable")

        harness.verifier.phrases = broken
    status = worker.wake({})
    assert status["detector_loaded"] is True
    assert status["loaded"] is False
    assert status["verification_required"] is True
    assert status["verification_ready"] is False
    assert status["error"] == status["verification_error"]
    assert status["error"]


def test_ready_verifier_and_ptt_status(harness):
    status = harness.worker.wake({})
    assert status["loaded"] and status["verification_ready"]
    assert status["verification_phrases"] == ["айрис"]
    assert not status["error"]
    harness.worker._wake.settings = WakeWordSettings(enabled=False)
    harness.worker._wake_verifier = None
    status = harness.worker.wake({})
    assert not status["verification_required"]
    assert not status["error"]


@pytest.mark.parametrize(
    "mode, wake_enabled, active, expected",
    [
        ("hybrid", True, False, True),
        ("hybrid", False, False, True),
        ("ptt", False, False, False),
        ("ptt", False, True, True),
    ],
)
def test_shortcut_detector_retries_without_music(
    harness, monkeypatch, mode, wake_enabled, active, expected
):
    from ayris.workers import audio_worker

    attempts = []
    monkeypatch.setattr(audio_worker, "monotonic", lambda: 100.0)
    worker = harness.worker
    worker.params["mic_mode"] = mode
    worker._wake.settings = WakeWordSettings(enabled=wake_enabled)
    if active:
        worker._input_scope = RequestScope("command", 1)
    worker._music_enabled = False
    worker._music = None
    worker._wake_verifier = None
    worker._music_retry_at = 101.0
    monkeypatch.setattr(worker, "_ensure_music_detector", lambda: attempts.append(True))
    harness.feed(bytes(640))
    assert attempts == []
    worker._music_retry_at = 100.0
    harness.feed(bytes(640))
    assert attempts == ([True] if expected else [])


@pytest.mark.parametrize("incomplete", ["missing", "empty", "gap", "changed"])
def test_incomplete_pcm_cannot_confirm_a_wake(harness, incomplete):
    worker = harness.worker
    worker._music_enabled = False
    worker._music_playing = False
    if incomplete == "missing":
        worker._capture = None
    elif incomplete != "empty":
        harness.feed(bytes(96000))
        harness.capture.read_from = lambda *_args, **_kwargs: SimpleNamespace(
            dropped=1 if incomplete == "gap" else 0,
            position=47999 if incomplete == "changed" else 48000,
            pcm=bytes(96000),
        )
    worker._on_wake(candidate(harness))
    assert not harness.calls
    assert not any(kind == "wake_word" for kind, _ in harness.events)
    assert worker._listen_until == 0


def test_input_ready_waits_for_a_real_frame_after_the_acoustic_tail(harness, monkeypatch):
    from ayris.core.events import AudioInputReady
    from ayris.workers import audio_worker

    now = [10.0]
    monkeypatch.setattr(audio_worker, "monotonic", lambda: now[0])
    worker = harness.worker
    worker.voice_context({"enabled": True, "tts": True, "generation": 2})
    harness.feed(bytes(640))
    worker.voice_context({"enabled": True, "tts": False, "generation": 3})
    now[0] += 0.5
    harness.feed(bytes(640))
    assert not any(kind == "input_ready" for kind, _ in harness.events)
    now[0] += 0.11
    assert not any(kind == "input_ready" for kind, _ in harness.events)
    harness.feed(bytes(640))
    harness.feed(bytes(640))
    ready = [payload for kind, payload in harness.events if kind == "input_ready"]
    assert ready == [{"generation": 3}]
    event = audio_worker.translate_audio_event("input_ready", ready[0])
    assert isinstance(event, AudioInputReady)
    assert event.generation == 3


def test_input_ready_waits_until_the_denoiser_has_a_complete_frame(harness):
    harness.worker._denoise = SimpleNamespace(push=lambda _: b"")
    harness.feed(bytes(640))
    assert not any(kind == "input_ready" for kind, _ in harness.events)
    harness.worker._denoise.push = lambda pcm: pcm
    harness.feed(bytes(640))
    assert any(kind == "input_ready" for kind, _ in harness.events)


def stored_segment(harness, *, start, end):
    worker = harness.worker
    worker._segment_origin = 0
    segment = SpeechSegment(
        pcm=array("h", [1200] * round((end - start) * 16000)).tobytes(),
        sample_rate=16000,
        frame_index=round(start / 0.02),
        pre_roll_ms=0,
        speech_ms=400,
        reason=EndReason.SILENCE,
    )
    worker._on_speech_ended(segment)
    return worker._segment_id


@pytest.mark.parametrize("music,playing", [(False, False), (True, False), (True, True)])
def test_wake_confirmation_does_not_block_capture(harness, music, playing):
    entered, release = threading.Event(), threading.Event()
    harness.worker._music_enabled = music
    harness.worker._music_playing = playing
    harness.feed(bytes(96000))

    def verify(_pcm, _phrases) -> VerifiedWake:
        entered.set()
        assert release.wait(3)
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    harness.verifier.verify = verify
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(harness.worker._on_wake, candidate(harness))
        try:
            assert entered.wait(3)
            assert not any(k == "wake_word" for k, _ in harness.events)
            harness.feed(bytes(640))
            segment_id = stored_segment(harness, start=1.6, end=2.4)
        finally:
            release.set()
        pending.result(timeout=3)
    wakes = [p for k, p in harness.events if k == "wake_word"]
    replay = [p for k, p in harness.events if k == "speech_ended" and p["after_wake"]]
    assert len(wakes) == 1 and wakes[0]["position"] == 48000
    assert [p["segment_id"] for p in replay] == [segment_id]
    assert harness.worker.segment({"segment_id": segment_id})["available"]
    assert segment_id not in harness.worker._segment_events


@pytest.mark.parametrize(
    "change", ["tts", "disabled", "manual", "music", "generation", "model", "device"]
)
def test_late_verification_cannot_reopen_a_cancelled_session(harness, change):
    harness.feed(bytes(96000))
    worker = harness.worker

    def verify(_pcm, _phrases) -> VerifiedWake:
        if change == "tts":
            worker.voice_context({"enabled": True, "tts": True})
        elif change == "disabled":
            worker.voice_context({"enabled": False})
        elif change == "manual":
            worker.trigger_manual({})
        elif change == "music":
            worker._on_music(WakeDetection("дальше", 0.99, generation=worker._music.generation))
        elif change == "generation":
            worker._wake.reset()
        elif change == "model":
            worker._configure_music({"music_model": "other"})
        else:
            worker._on_state(CaptureState.STOPPED, "")
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    harness.verifier.verify = verify
    worker._on_wake(candidate(harness))
    wakes = [p for k, p in harness.events if k == "wake_word"]
    assert [p["manual"] for p in wakes] == ([True] if change == "manual" else [])


@pytest.mark.parametrize("unavailable", [False, True])
def test_unconfirmed_wake_leaves_music_shortcuts_active(harness, unavailable):
    harness.feed(bytes(96000))
    harness.verifier.verify = lambda _pcm, _phrases: None
    if unavailable:
        harness.worker._wake_verifier = None
    harness.worker._on_wake(candidate(harness))
    harness.worker._on_music(
        WakeDetection("дальше", 0.95, generation=harness.worker._music.generation)
    )
    assert not any(k == "wake_word" for k, _ in harness.events)
    assert any(k == "music_command" for k, _ in harness.events)
    assert harness.worker._listen_until == 0


def test_consumed_unrelated_and_already_delivered_segments_are_not_replayed(harness):
    harness.feed(bytes(96000))
    old = stored_segment(harness, start=0.0, end=0.8)
    consumed = stored_segment(harness, start=1.8, end=2.4)
    harness.worker.segment({"segment_id": consumed})
    delivered = stored_segment(harness, start=1.8, end=2.4)
    harness.worker._segment_events[delivered]["after_wake"] = True
    harness.events.clear()
    harness.worker._on_wake(candidate(harness))
    assert not any(k == "speech_ended" for k, _ in harness.events)
    assert harness.worker.segment({"segment_id": old})["available"]


def test_name_and_immediate_command_completed_during_verification_are_both_retained(harness):
    harness.feed(bytes(96000))
    name = stored_segment(harness, start=1.6, end=2.3)
    command = stored_segment(harness, start=2.5, end=3.0)
    harness.events.clear()
    harness.worker._on_wake(candidate(harness))
    replay = [p["segment_id"] for k, p in harness.events if k == "speech_ended"]
    assert replay == [name, command]
    harness.events.clear()
    harness.worker._on_wake(candidate(harness))
    assert not any(k == "speech_ended" for k, _ in harness.events)


@pytest.mark.parametrize("rate", [8000, 48000])
def test_verifier_audio_is_resampled_and_cut_after_tts(harness, rate):
    capture = Capture(rate)
    harness.worker._capture = capture
    capture.ring.write(bytes(4 * rate * 2))
    harness.worker._wake_eligible_from = rate * 2
    harness.worker._on_wake(candidate(harness))
    pcm, phrases = harness.calls[0]
    assert abs(len(pcm) - 2 * 16000 * 2) <= 4
    assert phrases == ("айрис",)


def test_vad_positions_refer_to_pcm_not_the_callback_with_trailing_silence(harness):
    harness.feed(bytes(64000))
    voice = array("h", [12000, -12000] * 3200).tobytes()
    harness.feed(voice)
    harness.feed(bytes(32000))
    event = next(p for k, p in harness.events if k == "speech_ended" and p["accepted"])
    segment = harness.worker.segment({"segment_id": event["segment_id"], "keep": True})
    start, end = event["start_position"], event["end_position"]
    assert end < event["position"]
    assert end - start == segment["frames"]
    assert harness.capture.read_from(start, max_frames=end - start).pcm == segment["pcm"]


@pytest.mark.parametrize("reset", ["tts", "device"])
def test_vad_timeline_after_reset_does_not_include_older_capture(harness, reset):
    harness.feed(bytes(64000))
    worker = harness.worker
    if reset == "tts":
        with worker._detect_lock:
            worker._discard_audio_locked()
    else:
        worker._on_state(CaptureState.STOPPED, "")
    start = harness.capture.position
    voice = array("h", [12000, -12000] * 3200).tobytes()
    harness.feed(voice)
    harness.feed(bytes(32000))
    event = next(p for k, p in harness.events if k == "speech_ended" and p["accepted"])
    assert event["start_position"] >= start
    assert event["end_position"] < event["position"]


def test_music_detector_is_not_published_when_verifier_cannot_be_created(harness, monkeypatch):
    from ayris.audio.wake_word import vosk_music

    stopped = threading.Event()
    worker = harness.worker
    worker._music = None
    worker._wake_verifier = None
    monkeypatch.setattr("ayris.workers.audio_worker._music_model_path", lambda _: "fake-model")

    class BrokenEngine:
        def wake_verifier(self) -> Never:
            raise RuntimeError("no verifier")

    class Detector:
        stats = SimpleNamespace(loaded=True)

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def reset(self) -> None:
            pass

        def stop(self) -> None:
            stopped.set()

    monkeypatch.setattr(vosk_music, "VoskMusicEngine", BrokenEngine)
    monkeypatch.setattr("ayris.workers.audio_worker.WakeWordDetector", Detector)
    AudioWorker._ensure_music_detector(worker)
    assert stopped.wait(3)
    assert worker._music is None and worker._wake_verifier is None


@pytest.mark.parametrize("gigaam_available", [True, False])
def test_installed_gigaam_verifies_names_without_disabling_vosk_shortcuts(
    harness, monkeypatch, gigaam_available
):
    from ayris.audio.wake_word import vosk_music

    ready = threading.Event()
    worker = harness.worker
    worker._music = None
    worker._wake_verifier = None
    fallback = object()
    gigaam = object()
    monkeypatch.setattr("ayris.workers.audio_worker._music_model_path", lambda _: "vosk")
    monkeypatch.setattr("ayris.workers.audio_worker._wake_verifier_model_path", lambda _: "gigaam")

    class Engine:
        def wake_verifier(self) -> object:
            return fallback

    class Detector:
        stats = SimpleNamespace(loaded=True)

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def reset(self) -> None:
            ready.set()

        def stop(self) -> None:
            pass

    def load(_path: object) -> object:
        if not gigaam_available:
            raise RuntimeError("broken installed model")
        return gigaam

    monkeypatch.setattr(vosk_music, "VoskMusicEngine", Engine)
    monkeypatch.setattr("ayris.workers.audio_worker.WakeWordDetector", Detector)
    monkeypatch.setattr(GigaAmWakeVerifier, "load", load)
    AudioWorker._ensure_music_detector(worker)
    assert ready.wait(3)
    with worker._detect_lock:
        assert worker._music is not None
        assert worker._wake_verifier is fallback
        assert worker._wake_fallback_verifier is (gigaam if gigaam_available else None)
        assert worker._music_error == ""


def test_openwakeword_can_verify_with_gigaam_when_vosk_is_absent(harness, monkeypatch):
    worker = harness.worker
    worker.params.update(wake_engine="openwakeword", stt_identity={"engine": "gigaam"})
    worker._music = None
    worker._wake_verifier = None
    complete = threading.Event()
    verifier = GigaAmWakeVerifier(SimpleNamespace())

    def missing_music_model(_params: object) -> None:
        complete.set()

    monkeypatch.setattr("ayris.workers.audio_worker._music_model_path", missing_music_model)
    monkeypatch.setattr("ayris.workers.audio_worker._wake_verifier_model_path", lambda _: "gigaam")
    monkeypatch.setattr(GigaAmWakeVerifier, "load", lambda _: verifier)
    AudioWorker._ensure_music_detector(worker)
    assert complete.wait(3)
    status = worker.wake({})
    assert status["verification_ready"]
    assert status["verification_engine"] == "GigaAmWakeVerifier"
    assert status["verification_fallback_engine"] == ""
    assert worker._music is None


@pytest.mark.parametrize("phrase", ["айрис", "аирис", "зейра"])
def test_known_address_uses_vosk_and_custom_oov_uses_gigaam(harness, phrase):
    worker = harness.worker
    worker._wake.phrases = (WakePhrase("айрис"), WakePhrase("зейра"))
    fallback_calls = []

    def fallback(_pcm, names) -> VerifiedWake:
        fallback_calls.append(names)
        return VerifiedWake("зейра", 0.95, 1.8, 2.2)

    worker._wake_fallback_verifier = SimpleNamespace(
        sample_rate=16000,
        lookahead_sec=0.0,
        phrases=lambda _: ("айрис", "зейра"),
        verify=fallback,
    )
    harness.feed(bytes(96000))
    worker._on_wake(replace(candidate(harness), phrase=phrase))
    assert bool(fallback_calls) is (phrase == "зейра")
    assert bool(harness.calls) is (phrase != "зейра")
    assert sum(k == "wake_word" for k, _ in harness.events) == 1


def test_custom_oov_status_uses_loaded_fallback(harness):
    worker = harness.worker
    harness.verifier.phrases = lambda _: ()
    worker._wake_fallback_verifier = SimpleNamespace(
        sample_rate=16000, lookahead_sec=0.6, phrases=lambda _: ("зейра",)
    )
    result = worker.wake({})
    assert result["loaded"] and result["verification_ready"]
    assert result["verification_phrases"] == ["зейра"]
    assert result["verification_lookahead_ms"] == 600


@pytest.mark.parametrize("rate", [16000, 48000])
def test_rejected_primary_uses_original_capture_and_fixed_fallback_continuation(harness, rate):
    worker = harness.worker
    capture = Capture(rate)
    worker._capture = capture
    initial = array("h", [200, -200] * (rate * 3 // 2)).tobytes()
    tail = array("h", [8000, -8000] * (rate * 3 // 10)).tobytes()
    later = array("h", [1000, -1000] * rate).tobytes()
    capture.ring.write(initial)
    worker._on_frames(initial)
    primary_calls, fallback_calls = [], []

    def primary(pcm, names) -> None:
        primary_calls.append((pcm, names))
        capture.ring.write(tail + later)
        worker._on_frames(tail + later)
        return None

    def fallback(pcm, names) -> VerifiedWake:
        fallback_calls.append((pcm, names))
        return VerifiedWake("айрис", 0.92, 2.6, 3.0)

    harness.verifier.verify = primary
    worker._wake_fallback_verifier = SimpleNamespace(
        sample_rate=16000,
        lookahead_sec=0.6,
        phrases=lambda _: ("айрис",),
        verify=fallback,
    )
    worker._on_wake(candidate(harness))
    assert len(primary_calls) == len(fallback_calls) == 1
    assert abs(len(primary_calls[0][0]) - 96000) <= 4
    assert abs(len(fallback_calls[0][0]) - 115200) <= 4
    assert primary_calls[0][1] == fallback_calls[0][1] == ("айрис",)
    from ayris.audio.capture import Resampler

    assert fallback_calls[0][0] == Resampler(rate, 16000).process(initial + tail)
    wakes = [p for k, p in harness.events if k == "wake_word"]
    assert len(wakes) == 1 and wakes[0]["position"] == rate * 3


@pytest.mark.parametrize("failure", ["unconfirmed", "primary-error", "fallback-error", "no-names"])
def test_fallback_never_bypasses_failed_independent_recognition(harness, failure):
    worker = harness.worker
    calls = []
    harness.feed(bytes(96000))

    def primary(_pcm, _names) -> None:
        if failure == "primary-error":
            raise RuntimeError("decoder unavailable")
        return None

    def fallback(_pcm, _names) -> None:
        calls.append(True)
        if failure == "fallback-error":
            raise RuntimeError("decoder unavailable")
        return None

    harness.verifier.verify = primary
    worker._wake_fallback_verifier = SimpleNamespace(
        sample_rate=16000,
        lookahead_sec=0.0,
        phrases=lambda _: () if failure == "no-names" else ("айрис",),
        verify=fallback,
    )
    worker._on_wake(candidate(harness))
    assert bool(calls) is (failure in {"unconfirmed", "fallback-error"})
    assert not any(k == "wake_word" for k, _ in harness.events)


def test_fallback_incomplete_or_unadmitted_audio_cannot_confirm(harness, monkeypatch):
    harness.feed(bytes(96000))
    harness.capture.ring.write(bytes(19200))
    monkeypatch.setattr("ayris.workers.audio_worker._MAX_CONTINUATION_WAIT_SEC", 0.02)
    calls = []
    harness.verifier.verify = lambda _pcm, _names: None
    harness.worker._wake_fallback_verifier = SimpleNamespace(
        sample_rate=16000,
        lookahead_sec=0.6,
        phrases=lambda _: ("айрис",),
        verify=lambda _pcm, _names: calls.append(True),
    )
    harness.worker._on_wake(candidate(harness))
    assert not calls and not any(k == "wake_word" for k, _ in harness.events)


@pytest.mark.parametrize("during_fallback", [False, True])
@pytest.mark.parametrize(
    "change", ["tts", "mute", "manual", "generation", "device", "model", "expired"]
)
def test_cancelled_candidate_cannot_decode_or_deliver_fallback(
    harness, monkeypatch, change, during_fallback
):
    worker = harness.worker
    harness.feed(bytes(96000))
    calls = []

    def invalidate() -> None:
        if change == "tts":
            worker.voice_context({"tts": True})
        elif change == "mute":
            worker._microphone_muted = True
        elif change == "manual":
            worker.trigger_manual({})
        elif change == "generation":
            worker._wake.reset()
        elif change == "device":
            worker._on_state(CaptureState.STOPPED, "")
        elif change == "model":
            worker._configure_music({"music_model": "other"})
        else:
            monkeypatch.setattr("ayris.workers.audio_worker._MAX_VERIFICATION_SEC", -1)

    def primary(_pcm, _names) -> None:
        if not during_fallback:
            invalidate()
        return None

    def fallback(_pcm, _names) -> VerifiedWake:
        calls.append(True)
        invalidate()
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    harness.verifier.verify = primary
    worker._wake_fallback_verifier = SimpleNamespace(
        sample_rate=16000,
        lookahead_sec=0.0,
        phrases=lambda _: ("айрис",),
        verify=fallback,
    )
    worker._on_wake(candidate(harness))
    assert bool(calls) is during_fallback
    wakes = [p for k, p in harness.events if k == "wake_word"]
    assert [p["manual"] for p in wakes] == ([True] if change == "manual" else [])


def test_fallback_does_not_decode_same_verifier_twice(harness):
    harness.feed(bytes(96000))
    calls = []
    harness.verifier.verify = lambda _pcm, _names: calls.append(True)
    harness.worker._wake_fallback_verifier = harness.verifier
    harness.worker._on_wake(candidate(harness))
    assert calls == [True]
    assert not any(k == "wake_word" for k, _ in harness.events)


@pytest.mark.parametrize("invalidate", [False, True])
def test_background_verification_is_bounded_and_keeps_candidate_snapshot(harness, invalidate):
    worker = harness.worker
    harness.feed(bytes(96000))
    entered, release = threading.Event(), threading.Event()
    calls = []

    def verify(pcm, names) -> VerifiedWake:
        calls.append((pcm, names))
        entered.set()
        assert release.wait(3)
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    harness.verifier.verify = verify
    old = replace(candidate(harness), timestamp=3.0)
    try:
        worker._queue_wake(old)
        assert entered.wait(3)
        verification_thread = worker._wake_verify_thread
        for _ in range(10):
            worker._queue_wake(old)
        assert len(worker._wake_jobs) == 1
        assert worker._wake_verify_thread is verification_thread
        harness.feed(bytes(3200))
        if invalidate:
            worker._wake_revision += 1
        release.set()
        verification_thread.join(3)
        assert not verification_thread.is_alive()
        assert not worker._wake_jobs and worker._wake_verify_thread is None
    finally:
        release.set()
        thread = worker._wake_verify_thread
        if thread is not None:
            thread.join(3)
    assert len(calls) == 1
    assert len(calls[0][0]) == 96000
    wakes = [p for k, p in harness.events if k == "wake_word"]
    assert len(wakes) == (0 if invalidate else 1)
    if wakes:
        assert wakes[0]["position"] == 48000


def test_wake_detector_scores_continuation_while_independent_decoder_is_blocked(harness):
    from ayris.audio.wake_word import WakeWordCallbacks, WakeWordDetector, WakeWordEngine

    class Engine(WakeWordEngine):
        name = "scripted"

        def __init__(self) -> None:
            super().__init__()
            self.count = 0

        @property
        def frame_samples(self) -> int:
            return 160

        def load(self, spec: ModelSpec) -> None:
            self._spec = spec

        def process(self, frame) -> WakeDetection | None:
            self._check_frame(frame)
            self.count += 1
            return WakeDetection("айрис", 0.99) if self.count == 1 else None

        def unload(self) -> None:
            self._spec = None

    worker = harness.worker
    entered, release, scored = threading.Event(), threading.Event(), threading.Event()

    def verify(_pcm, _names) -> VerifiedWake:
        entered.set()
        assert release.wait(3)
        return VerifiedWake("айрис", 0.95, 0.002, 0.008)

    harness.verifier.verify = verify
    engine = Engine()
    detector = WakeWordDetector(
        WakeWordSettings(phrases=(WakePhrase("айрис"),)),
        callbacks=WakeWordCallbacks(on_detected=worker._queue_wake),
        engine=engine,
    )
    worker._wake = detector
    try:
        detector.start()
        harness.feed(bytes(320))
        assert entered.wait(3)
        original = engine.process

        def process(frame) -> WakeDetection | None:
            result = original(frame)
            if engine.count >= 101:
                scored.set()
            return result

        engine.process = process
        for _ in range(100):
            harness.feed(bytes(320))
        assert scored.wait(3)
        assert not release.is_set()
        assert detector.stats.dropped == detector.stats.errors == 0
    finally:
        release.set()
        thread = worker._wake_verify_thread
        if thread is not None:
            thread.join(3)
        detector.stop()


@pytest.mark.parametrize("gaps", [(), (300,), (900,), (900, 900)])
def test_real_pcm_arriving_during_verification_is_replayed_without_loss(harness, gaps):
    """Сигналы различимы побайтно: проверяется доставка PCM, а не число событий."""
    entered, release = threading.Event(), threading.Event()
    pieces = [array("h", [12000, -12000] * 4000).tobytes()]
    for index, gap in enumerate(gaps):
        pieces += [bytes(gap * 32), array("h", [6000 + index, -6000 - index] * 4000).tobytes()]
    initial = bytes(1600 * 32) + pieces[0]
    captured = initial + b"".join(pieces[1:]) + bytes(1000 * 32)
    harness.feed(initial)

    def verify(_pcm, _phrases) -> VerifiedWake:
        entered.set()
        assert release.wait(3)
        return VerifiedWake("айрис", 0.95, 1.6, 2.0)

    harness.verifier.verify = verify
    with ThreadPoolExecutor() as pool:
        future = pool.submit(harness.worker._on_wake, candidate(harness))
        try:
            assert entered.wait(3)
            harness.feed(captured[len(initial) :])
        finally:
            release.set()
        future.result(timeout=3)
    replay = [p for k, p in harness.events if k == "speech_ended" and p["after_wake"]]
    assert len(replay) == 1 + sum(gap >= 700 for gap in gaps)
    assert [p["handoff_pending"] for p in replay] == [True] * (len(replay) - 1) + [False]
    samples = []
    for event in replay:
        answer = harness.worker.segment({"segment_id": event["segment_id"]})
        assert answer["available"]
        assert answer["pcm"] == captured[event["start_position"] * 2 : event["end_position"] * 2]
        samples.append(answer["pcm"])
        assert not harness.worker.segment({"segment_id": event["segment_id"]})["available"]
    for piece in pieces[::2]:
        assert piece in b"".join(samples)


def test_short_first_word_is_kept_in_verified_handoff(harness):
    harness.feed(bytes(1600 * 32))
    short = array("h", [12000, -12000] * 1600).tobytes()
    harness.feed(short + bytes(900 * 32))
    harness.verifier.verify = lambda *_: VerifiedWake("айрис", 0.95, 1.6, 1.8)
    harness.worker._on_wake(candidate(harness))
    replay = [p for k, p in harness.events if k == "speech_ended" and p.get("handoff_replay")]
    assert len(replay) == 1 and replay[0]["reason"] == "too_short"
    answer = harness.worker.segment({"segment_id": replay[0]["segment_id"]})
    assert answer["available"] and short in answer["pcm"]


@pytest.mark.parametrize("action", ["add", "remove", "sensitivity"])
def test_mutating_wake_phrases_invalidates_inflight_verification(harness, action):
    harness.feed(bytes(96000))
    detector = harness.worker._wake
    detector.add_phrase = lambda _phrase: None
    detector.remove_phrase = lambda _phrase: False
    detector.set_sensitivity = lambda *_: False

    def verify(*_: object) -> VerifiedWake:
        harness.worker.wake_phrases({"action": action, "phrase": "айрис"})
        return VerifiedWake("айрис", 0.95, 1.8, 2.2)

    harness.verifier.verify = verify
    harness.worker._on_wake(candidate(harness))
    assert not any(k == "wake_word" for k, _ in harness.events)


@pytest.mark.parametrize(
    "operation",
    [
        {"action": "add", "phrase": "ирис", "sensitivity": 0.7, "model": "iris"},
        {"action": "remove", "phrase": "айрис"},
        {"action": "sensitivity", "phrase": "айрис", "sensitivity": 0.8},
    ],
)
def test_wake_changes_revoke_acceptance_and_update_digest_input(harness, operation):
    from ayris.audio.wake_word.manager import WakeWordDetector

    worker = harness.worker
    worker._wake = WakeWordDetector(WakeWordSettings(phrases=(WakePhrase("айрис"),)))
    worker._acoustic_acceptance._receipt = {"synthetic": True}
    worker._diagnostic_until = float("inf")
    worker.wake_phrases(operation)
    assert worker._acoustic_acceptance._receipt == {}
    assert worker._diagnostic_until == 0
    assert worker.params["wake_phrases"] == [
        {"phrase": p.text, "sensitivity": p.sensitivity, "model": p.engine_model}
        for p in worker._wake.phrases
        if p.enabled
    ]


@pytest.mark.parametrize(
    "operation",
    [
        {"action": "list"},
        {"action": "remove", "phrase": "несуществующее"},
        {"action": "sensitivity", "phrase": "айрис", "sensitivity": 0.6},
        {"action": "add", "phrase": "айрис", "sensitivity": 0.6},
    ],
)
def test_wake_noop_keeps_acceptance(harness, operation):
    from ayris.audio.wake_word.manager import WakeWordDetector

    worker = harness.worker
    worker._wake = WakeWordDetector(
        WakeWordSettings(phrases=(WakePhrase("айрис", sensitivity=0.6),))
    )
    receipt = {"synthetic": True}
    worker._acoustic_acceptance._receipt = receipt
    worker._diagnostic_until = 123
    before = dict(worker.params)
    worker.wake_phrases(operation)
    assert worker._acoustic_acceptance._receipt is receipt
    assert worker._diagnostic_until == 123
    assert worker.params == before


@pytest.mark.parametrize("failure", ["", "detection", "wake", "music", "capture"])
def test_configure_admits_only_after_all_hooks_succeed(harness, monkeypatch, failure):
    worker = harness.worker
    worker._acoustic_acceptance._receipt = {"old": True}
    worker._diagnostic_until = float("inf")
    applied = []

    def hook(name) -> Callable[..., None]:
        def apply(*_args: object, **_kwargs: object) -> None:
            assert worker._acoustic_acceptance._receipt == {}
            assert worker._diagnostic_until == 0
            applied.append(name)
            if name == failure:
                raise RuntimeError(name)

        return apply

    for name in ("detection", "wake", "music"):
        monkeypatch.setattr(worker, "_configure_" + name, hook(name))
    harness.capture.configure = hook("capture")
    params = {**worker.params, "gain": 2.0}

    def load(_path, options) -> None:
        assert applied == ["detection", "wake", "music", "capture"]
        assert options == params
        assert worker._capture_transitions == 0
        worker._acoustic_acceptance._receipt = {"new": True}

    monkeypatch.setattr(worker._acoustic_acceptance, "load", load)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            worker.on_configure(params)
        assert worker._acoustic_acceptance._receipt == {}
    else:
        worker.on_configure(params)
        assert worker._acoustic_acceptance._receipt == {"new": True}


@pytest.mark.parametrize(("field", "value"), [("device", "other"), ("gain", 2.0)])
@pytest.mark.parametrize("failure", [False, True])
def test_capture_rpc_tracks_applied_params_and_revokes_receipt(
    harness, monkeypatch, field, value, failure
):
    worker = harness.worker
    worker._acoustic_acceptance._receipt = {"synthetic": True}
    worker._diagnostic_until = float("inf")
    monkeypatch.setattr(worker, "status", lambda _: {})

    def apply(updated) -> None:
        assert worker._acoustic_acceptance._receipt == {}
        assert worker._diagnostic_until == 0
        harness.capture.settings = replace(harness.capture.settings, **{field: updated})
        if failure:
            raise RuntimeError("stream unavailable")

    setattr(harness.capture, "set_" + field, apply)
    if failure:
        with pytest.raises(RuntimeError, match="stream unavailable"):
            getattr(worker, "set_" + field)({field: value})
    else:
        getattr(worker, "set_" + field)({field: value})
    assert worker.params[field] == value
    assert worker._acoustic_acceptance._receipt == {}


@pytest.mark.parametrize("failure", [False, True])
def test_device_transition_blocks_old_pcm_even_when_capture_raises(harness, monkeypatch, failure):
    worker = harness.worker
    monkeypatch.setattr(worker, "status", lambda _: {})
    worker._configure_detection({**worker.params, "endpoint_profile": "dictation"})
    voice = array("h", [12000, -12000] * 4000).tobytes()
    harness.feed(voice)

    def change(_device) -> None:
        assert worker._input_blocked_locked()
        harness.feed(voice + bytes(2000 * 32))
        worker._on_wake(candidate(harness))
        assert not worker.segment({})["available"]
        if failure:
            raise RuntimeError("устройство отключено")

    harness.capture.set_device = change
    if failure:
        with pytest.raises(RuntimeError, match="устройство"):
            worker.set_device({"device": "other"})
    else:
        worker.set_device({"device": "other"})
    assert not worker._input_blocked_locked()
    assert worker._segmenter.settings.profile == "dictation"
    assert not any(k == "wake_word" for k, _ in harness.events)
    ended = [p for k, p in harness.events if k == "speech_ended"]
    assert len(ended) == 1 and ended[0]["reason"] == "flush"
    assert not ended[0]["accepted"]
    harness.feed(voice + bytes(2000 * 32))
    assert worker.segment({})["available"]


def test_equal_configuration_keeps_preroll_and_inflight_audio(harness):
    harness.feed(bytes(1600 * 32))
    voice = array("h", [12000, -12000] * 4000).tobytes()
    harness.feed(voice[:3200])
    harness.worker._configure_detection(harness.worker.params)
    harness.feed(voice[3200:] + bytes(1000 * 32))
    ended = [p for k, p in harness.events if k == "speech_ended"]
    assert len(ended) == 1 and ended[0]["reason"] == "silence"
    assert voice in harness.worker.segment({})["pcm"]


@pytest.mark.parametrize("phase", ["speech", "waiting", "handoff", "verification"])
def test_mute_invalidates_capture_and_verification(harness, monkeypatch, phase):
    worker = harness.worker
    monkeypatch.setattr(worker, "status", lambda _: {})
    harness.capture.mute = lambda _muted: None
    voice = array("h", [12000, -12000] * 4000).tobytes()
    harness.feed(bytes(1600 * 32) + voice)
    old = stored_segment(harness, start=1.6, end=2.1)
    if phase == "waiting":
        worker._segmenter.reset()
        worker._listen_until = 10.0
    elif phase == "handoff":
        worker._segmenter.reset()
        worker._segment_events[old]["handoff_pending"] = True

    def toggle(*_args: object) -> None:
        worker.mute({"muted": True})
        harness.feed(voice + bytes(1000 * 32))
        assert not worker.segment({"segment_id": old})["available"]
        worker.mute({"muted": False})
        return VerifiedWake("айрис", 0.95, 1.6, 2.0)

    if phase == "verification":
        harness.verifier.verify = toggle
        worker._on_wake(candidate(harness))
    else:
        toggle()
    assert not any(kind == "wake_word" for kind, _ in harness.events)
    rejected = [p for k, p in harness.events if k == "speech_ended" and p["reason"] == "flush"]
    assert rejected and all(not p["accepted"] for p in rejected)
    assert not worker.segment({})["available"]
    harness.feed(voice + bytes(1000 * 32))
    assert worker.segment({})["available"]


@pytest.mark.parametrize("failure", [False, True])
def test_manual_activation_during_capture_transition_cannot_open_a_session(harness, failure):
    from ayris.core.errors import AudioError

    worker = harness.worker
    try:
        with worker._capture_transition():
            with pytest.raises(AudioError, match="unavailable"):
                worker.trigger_manual({})
            worker._on_wake(WakeDetection(PTT_PHRASE, 1.0))
            assert not any(kind == "wake_word" for kind, _ in harness.events)
            if failure:
                raise RuntimeError("capture failed")
    except RuntimeError:
        assert failure
    assert not worker._manual_capture
    assert worker.trigger_manual({})["listening"]
    assert sum(kind == "wake_word" for kind, _ in harness.events) == 1


def test_evicted_beginning_cannot_activate_a_truncated_command(harness):
    from ayris.workers.audio_worker import _MAX_CACHED_SEGMENTS

    harness.feed(bytes(96000))
    for index in range(_MAX_CACHED_SEGMENTS + 1):
        stored_segment(harness, start=1.6 + index * 0.02, end=2.3 + index * 0.02)
    harness.worker._on_wake(candidate(harness))
    assert not any(k == "wake_word" for k, _ in harness.events)


@pytest.mark.parametrize("limit", ["segments", "duration"])
def test_eviction_after_barge_detection_rejects_delayed_handoff(barge_harness, limit):
    from ayris.workers.audio_worker import _MAX_CACHED_AUDIO_SEC, _MAX_CACHED_SEGMENTS

    h = barge_harness
    h.feed(bytes(1600 * 32) + array("h", [12000, -12000] * 4000).tobytes())
    h.worker._on_wake(candidate(h))
    token = barge_token(h, tts=True)
    pending = h.worker._barge_in_pending
    assert pending is not None
    h.feed(bytes(1000 * 32))
    if limit == "segments":
        for index in range(_MAX_CACHED_SEGMENTS + 1):
            stored_segment(h, start=2.5 + index * 0.02, end=3.0 + index * 0.02)
    else:
        stored_segment(h, start=3.0, end=4.0 + _MAX_CACHED_AUDIO_SEC)
    assert h.worker._evicted_through_position >= pending["wake_start"]
    assert h.worker.voice_context(token)["barge_in_handoff"] is False
    assert not h.worker._segments and h.worker._speech_start is None
    assert not any(p.get("handoff_replay") for _, p in h.events)


def test_last_accepted_pcm_is_not_confused_with_newer_rejection(harness):
    accepted = stored_segment(harness, start=1.6, end=2.3)
    harness.worker._on_speech_ended(
        SpeechSegment(
            pcm=b"\x01\x00" * 320,
            sample_rate=16000,
            frame_index=150,
            pre_roll_ms=0,
            speech_ms=20,
            reason=EndReason.TOO_SHORT,
            accepted=False,
        )
    )
    assert harness.worker.segment({})["available"]
    assert not harness.worker.segment({"segment_id": accepted})["available"]
    assert harness.worker.segment({"segment_id": accepted + 1})["available"]
