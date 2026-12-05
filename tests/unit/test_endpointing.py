"""Профили реплик: реальные кадры PCM, смена порогов и отказ на лимите."""

from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any

import pytest

from ayris.audio.endpoint_runtime import endpoint_status, endpoint_values
from ayris.audio.endpointing import endpoint_rules
from ayris.audio.segmenter import EndReason, Segmenter, SegmenterSettings
from ayris.audio.vad import VadEngine, VadSettings
from ayris.core.config import Settings
from ayris.core.errors import AudioError
from ayris.core.pipeline_states import PipelineTimeouts
from ayris.workers.audio_worker import _segmenter_settings_from_params

pytestmark = pytest.mark.unit


def voice(ms):
    return b"\xe0\x2e\x20\xd1" * (ms * 8)


def silence(ms):
    return bytes(ms * 32)


def segmenter(profile):
    return Segmenter(
        _segmenter_settings_from_params({"endpoint_profile": profile}),
        VadSettings(engine=VadEngine.ENERGY),
    )


@pytest.mark.parametrize("profile,pause", [("command", 300), ("normal", 600), ("dictation", 1200)])
def test_internal_pause_and_first_word_survive(profile, pause):
    machine = segmenter(profile)
    lead, first, last = silence(400), voice(220), voice(400)
    pcm = lead + first + silence(pause) + last
    assert not machine.push(pcm)
    (result,) = machine.push(silence(endpoint_rules(profile).silence_ms))
    assert result.accepted and result.reason is EndReason.SILENCE
    start = result.frame_index * 320
    assert start <= 6400
    assert result.pcm[6400 * 2 - start * 2 :][: len(first)] == first
    assert result.pcm.endswith(last + silence(endpoint_rules(profile).silence_ms))


@pytest.mark.parametrize("block_frames", [80, 319, 1600])
def test_classification_does_not_replace_recorded_words_or_tail(block_frames):
    """Границы считаются по VAD, весь PCM берётся до шумоподавления."""
    classified = silence(600) + voice(400) + silence(200) + voice(400) + silence(1200)
    recorded = b"\x40\x00\xc0\xff" * (len(classified) // 4)
    machine = segmenter("normal")
    results = []
    for offset in range(0, len(classified), block_frames * 2):
        results.extend(
            machine.push(
                classified[offset : offset + block_frames * 2],
                recording=recorded[offset : offset + block_frames * 2],
            )
        )
    (result,) = results
    assert result.accepted and result.speech_ms == 800
    first = result.frame_index * machine.vad.settings.frame_bytes
    assert result.pcm == recorded[first : first + len(result.pcm)]
    assert result.pcm != classified[first : first + len(result.pcm)]


def test_mismatched_recording_does_not_advance_frame_clock():
    machine = segmenter("normal")
    first = voice(10)
    assert not machine.push(first, recording=b"\x01\x00" * 160)
    with pytest.raises(AudioError, match="identical int16 bounds"):
        machine.push(first, recording=b"\x02\x00" * 159)
    assert machine.stats.frames == 0
    machine.push(first, recording=b"\x03\x00" * 160)
    assert machine.stats.frames == 1


def test_reset_discards_both_partial_recordings():
    machine = segmenter("normal")
    machine.push(voice(10), recording=b"\x7f\x00" * 160)
    machine.reset()
    classified = voice(400) + silence(1200)
    original = b"\x01\x00" * (len(classified) // 2)
    (result,) = machine.push(classified, recording=original)
    assert result.frame_index == 0 and result.pcm == original


def test_profile_change_during_speech_keeps_the_original_limits():
    machine = segmenter("dictation")
    machine.push(voice(500))
    machine.configure_endpoint(_segmenter_settings_from_params({"endpoint_profile": "command"}))
    assert not machine.push(silence(1000) + voice(16000))
    (result,) = machine.push(silence(1800))
    assert result.accepted and result.profile == "dictation"
    assert result.duration_ms > 15000
    assert result.max_utterance_ms == 120000
    assert machine.settings.profile == "command"
    machine.push(voice(400))
    assert not machine.push(silence(680))
    (next_result,) = machine.push(silence(20))
    assert next_result.profile == "command"


def test_limit_rejects_once_and_requires_a_continuous_pause():
    machine = segmenter("command")
    machine.configure_endpoint(replace(machine.settings, max_utterance_ms=1000))
    (cut,) = machine.push(voice(1400))
    assert cut.reason is EndReason.MAX_LENGTH and not cut.accepted
    machine.configure_endpoint(_segmenter_settings_from_params({"endpoint_profile": "normal"}))
    assert not machine.push(silence(300) + voice(600) + silence(680))
    assert machine.settings.profile == "command"
    assert not machine.push(silence(20))
    assert machine.settings.profile == "normal"
    assert not machine.push(voice(400))
    (whole,) = machine.push(silence(1200))
    assert whole.accepted and whole.reason is EndReason.SILENCE
    assert whole.speech_ms == 400


def test_limit_in_silence_preserves_the_already_accumulated_pause():
    machine = segmenter("command")
    machine.configure_endpoint(replace(machine.settings, max_utterance_ms=1000))
    assert not machine.push(voice(700))
    (cut,) = machine.push(silence(300))
    assert not cut.accepted
    machine.push(silence(400))
    machine.configure_endpoint(_segmenter_settings_from_params({"endpoint_profile": "command"}))
    machine.push(voice(400))
    (whole,) = machine.push(silence(700))
    assert whole.accepted


@pytest.mark.parametrize("profile", ["command", "normal", "dictation"])
def test_silence_never_allocates_an_utterance(profile):
    machine = segmenter(profile)
    assert not machine.push(silence(30000))
    assert not machine.is_speech
    assert machine.stats.current_ms == 0


@pytest.mark.parametrize("legacy", [{"silence_ms": 900}, {"max_utterance_sec": 45}])
def test_legacy_manual_values_keep_working_after_roundtrip(legacy):
    settings = Settings.model_validate({"voice": {"audio_input": legacy}})
    restored = Settings.model_validate_json(settings.model_dump_json())
    audio = restored.voice.audio_input
    assert audio.endpoint_profile == "custom"
    assert audio.endpoint_rules.silence_ms == legacy.get("silence_ms", 800)
    assert audio.endpoint_rules.max_utterance_ms == legacy.get("max_utterance_sec", 30) * 1000


@pytest.mark.parametrize("profile", ["command", "normal", "dictation", "custom"])
def test_worker_and_recording_deadline_follow_the_selected_profile(profile):
    settings = Settings.model_validate(
        {"voice": {"audio_input": {"endpoint_profile": profile, "silence_ms": 950}}}
    )
    audio = settings.voice.audio_input
    worker = _segmenter_settings_from_params(audio.model_dump())
    assert worker.silence_ms == audio.endpoint_rules.silence_ms
    assert worker.max_utterance_ms == audio.endpoint_rules.max_utterance_ms
    assert worker.reject_on_limit
    assert (
        PipelineTimeouts.from_settings(settings).recording
        == (worker.max_utterance_ms + worker.silence_ms) / 1000
    )


def test_standalone_chunking_remains_explicitly_available():
    machine = Segmenter(
        SegmenterSettings(max_utterance_ms=1000, reject_on_limit=False),
        VadSettings(engine=VadEngine.ENERGY),
    )
    (cut,) = machine.push(voice(1100))
    assert cut.reason is EndReason.MAX_LENGTH and cut.accepted


@pytest.mark.parametrize("profile", ["command", "normal", "dictation"])
def test_quiet_ending_below_vad_gate_is_kept_byte_for_byte(profile):
    machine = segmenter(profile)
    # 300 мс ниже порога всё ещё могут содержать последние согласные слова.
    quiet_ending = b"\x01\x00\xff\xff" * (300 * 8)
    pause = endpoint_rules(profile).silence_ms
    # Цифровой ноль перед речью опустил бы адаптивный noise floor до -120 dBFS
    # и сделал бы даже ±1 отсчёт «речью». Здесь сохраняем калиброванный порог.
    pcm = voice(600) + quiet_ending + silence(pause - 300)
    (result,) = machine.push(pcm)
    assert result.accepted
    assert result.pcm.endswith(quiet_ending + silence(pause - 300))
    assert result.pcm == pcm[result.frame_index * 640 :]


@pytest.mark.parametrize("state", ["applied", "pending", "mismatch", "unavailable", "error"])
def test_runtime_confirmation_checks_custom_thresholds_and_never_starts_audio(state):
    config = Settings.model_validate(
        {
            "voice": {
                "audio_input": {
                    "endpoint_profile": "custom",
                    "silence_ms": 1440,
                    "max_utterance_sec": 47,
                }
            }
        }
    ).voice.audio_input
    desired = asdict(config.endpoint_rules)
    previous = {**desired, "silence_ms": 800}
    calls = []

    def call(worker: str, method: str, params: object, **kwargs: object) -> dict[str, Any]:
        calls.append((worker, method, params, kwargs))
        if state == "error":
            raise TimeoutError("timeout")
        return {
            "running": True,
            "actual": desired if state == "applied" else previous,
            "pending": desired if state == "pending" else None,
        }

    control = SimpleNamespace(is_ready=lambda _: state != "unavailable", call_sync=call)
    result = endpoint_status(config, control)
    assert result["state"] == state
    assert result["saved"] == endpoint_values(config)
    assert result["can_retry"] == (state in {"mismatch", "error"})
    if calls:
        assert calls == [("audio", "endpoint", {}, {"timeout": 2.0, "autostart": False})]


def test_retry_sends_only_persisted_endpoint_fields():
    config = Settings().voice.audio_input
    received = []

    def call(_worker: str, _method: str, params: object, **_kwargs: object) -> dict[str, Any]:
        received.append(params)
        return {"running": True, "actual": asdict(config.endpoint_rules), "pending": None}

    control = SimpleNamespace(is_ready=lambda _: True, call_sync=call)
    assert endpoint_status(config, control, retry=True)["state"] == "applied"
    assert received == [endpoint_values(config)]
    assert endpoint_status(config, None, retry=True)["state"] == "unavailable"
