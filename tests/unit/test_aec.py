"""Контракт AEC: неизвестный эталон, native-отказ и сохранность near-end PCM."""

from __future__ import annotations

import math
from array import array
from dataclasses import replace
from typing import Never

import pytest

from ayris.audio.aec import AecSettings, EchoCanceller
from ayris.audio.aec_route import StreamRoute
from ayris.audio.render_reference import RenderPacket

pytestmark = pytest.mark.unit


class Native:
    def __init__(self, **_kwargs: object) -> None:
        self.calls = []
        self.resets = 0
        self.closed = False
        self.failure = ""

    def process(self, capture, render):
        self.calls.append((capture, render))
        if self.failure == "process":
            raise RuntimeError("DSP failed")
        if self.failure == "length":
            return b""
        return array("h", [123] * (len(capture) // 2)).tobytes()

    def reset(self):
        self.resets += 1
        if self.failure == "reset":
            raise RuntimeError("reset failed")

    def close(self):
        self.closed = True
        if self.failure == "close":
            raise RuntimeError("close failed")


def packet(source="tts", sequence=1, *, start=10.0, pcm=None, **kwargs: object):
    if pcm is None:
        pcm = array("h", [1000] * 160).tobytes()
    return RenderPacket(source, 1, sequence, start, 16000, 1, pcm, **kwargs)


def idle(source="ym", *, start=9.0, epoch=1, sequence=1):
    return RenderPacket(source, epoch, sequence, start, 16000, 1, reason="output_idle")


@pytest.fixture
def aec():
    instance = EchoCanceller(
        AecSettings(mode="speex", driver_aec="off", alignment_ms=0), factory=Native
    )
    yield instance
    instance.close()


@pytest.mark.parametrize("driver", ["on", "unknown"])
def test_driver_aec_never_stacks_with_software(driver):
    aec = EchoCanceller(AecSettings(mode="speex", driver_aec=driver), factory=Native)
    assert aec.status()["state"] == "blocked"
    assert aec.holdback_seconds == 0
    assert aec.process(b"\x01\x00" * 160, 10) == b"\x01\x00" * 160


@pytest.mark.parametrize(
    "settings",
    [
        AecSettings(),
        AecSettings(mode="other", driver_aec="off"),
        AecSettings(mode="speex", driver_aec="off", sample_rate=48000),
        AecSettings(mode="speex", driver_aec="off", holdback_ms=20),
    ],
)
def test_unavailable_has_no_delay_and_preserves_even_partial_pcm(settings):
    aec = EchoCanceller(settings, factory=Native)
    assert aec.holdback_seconds == 0
    assert aec.process(b"\x12\x34" * 179, 10) == b"\x12\x34" * 179


def test_missing_backend_fails_open():
    def fail(**_kwargs: object) -> Never:
        raise OSError("missing DLL")

    aec = EchoCanceller(AecSettings(mode="speex", driver_aec="off"), factory=fail)
    assert aec.status()["state"] == "unavailable"
    assert "missing DLL" in aec.status()["reason"]
    assert aec.process(b"abc", float("nan")) == b"abc"


def test_other_source_must_be_known_before_cancelling(aec):
    pcm = b"\x55\x00" * 160
    aec.enqueue([packet()])
    assert aec.process(pcm, 10) == pcm
    assert aec.status()["processed_samples"] == 0
    aec.enqueue([idle()])
    assert aec.process(pcm, 10) != pcm
    assert aec.status()["state"] == "active"
    assert aec.status()["physical_acceptance"] is False


def test_frame_trust_requires_every_sample_to_pass_aec(aec):
    aec.enqueue([packet(start=10.01), idle()])
    result = aec.process_frame(bytes(640), 10)
    assert aec.status()["state"] == "active"
    assert result.pcm[:320] == bytes(320)
    assert result.pcm[320:] == b"{\x00" * 160
    assert result.trustworthy is False
    assert aec.status()["physical_acceptance"] is False


@pytest.mark.parametrize(
    "change",
    ["same", "stream", "revision", "fingerprint", "raw", "missing", "gap", "unknown"],
)
def test_filter_survives_only_proven_resume_of_the_same_output(aec, monkeypatch, change):
    monkeypatch.setattr("ayris.audio.aec.time.perf_counter", lambda: 10.1)
    route = StreamRoute(
        "a" * 32, "b" * 64, 0, 10.0, 16000, 1, "int16", True, "reported_effects_off"
    )
    aec.enqueue([packet(route=route), idle()])
    assert aec.process_frame(bytes(320), 10.0).trustworthy
    aec.enqueue([replace(idle("tts", start=10.01, sequence=2), route=route)])
    assert aec.process_frame(bytes(320), 10.01).trustworthy
    native = aec._native
    before = native.resets
    changed_route = {
        "stream": replace(route, stream_id="c" * 32),
        "revision": replace(route, revision=1),
        "fingerprint": replace(route, fingerprint="c" * 64),
        "raw": replace(route, raw=False),
        "missing": None,
    }.get(change, route)
    begin = replace(
        packet(start=10.02, pcm=b"", reason="output_active", route=changed_route),
        epoch=2,
    )
    if change == "unknown":
        aec.enqueue([replace(begin, reason="reference_unknown")])
        assert not aec.process_frame(bytes(320), 10.02).trustworthy
    else:
        pcm = replace(
            packet(sequence=3 if change == "gap" else 2, start=10.02, route=changed_route),
            epoch=2,
        )
        aec.enqueue([begin, pcm])
        assert aec.process_frame(bytes(320), 10.02).trustworthy
    if change == "same":
        assert native.resets == before
    else:
        assert native.resets > before


def test_complete_continuous_aec_frame_can_be_trusted_without_physical_acceptance(aec):
    aec.enqueue([packet(pcm=bytes(640)), idle()])
    result = aec.process_frame(bytes(320), 10)
    assert result.trustworthy is True
    assert result.pcm == b"{\x00" * 160
    assert aec.status()["physical_acceptance"] is False
    assert aec.process_frame(bytes(320), 10.01, discontinuity=True).trustworthy is False


@pytest.mark.parametrize("end_reason", ["output_idle", "output_abort", "output_drained"])
def test_known_output_end_keeps_processing_while_stop_ack_is_delayed(aec, end_reason):
    """Синтетический DSP: проверяем непрерывность, а не подавление эха."""
    aec.enqueue([packet(pcm=bytes(640)), idle()])
    assert aec.process_frame(bytes(320), 10).trustworthy
    aec.enqueue([packet(sequence=2, start=10.02, pcm=b"", reason=end_reason)])
    for index in range(1, 80):
        frame = aec.process_frame(bytes(320), 10 + index / 100)
        assert frame.trustworthy
        assert frame.pcm == b"{\x00" * 160
    assert aec._native.calls[-1][1] == bytes(1280)
    assert aec.status()["bypassed_samples"] == 0
    assert aec.status()["physical_acceptance"] is False


@pytest.mark.parametrize("failure", ["restart", "overflow", "fault"])
def test_known_silence_does_not_hide_lost_reference_or_native_failure(aec, failure):
    aec.enqueue([idle("tts", start=10), idle()])
    assert aec.process_frame(bytes(320), 10).trustworthy
    if failure == "restart":
        aec.enqueue([replace(packet(start=10.01, pcm=b"", reason="output_active"), epoch=2)])
    elif failure == "overflow":
        aec.enqueue([], overflow=1)
    else:
        aec._native.failure = "process"
    assert aec.process_frame(bytes(320), 10.01).trustworthy is False
    assert aec.status()["physical_acceptance"] is False


@pytest.mark.parametrize("case", ["missing", "partial", "fault", "stale", "bad_clock"])
def test_unsafe_aec_frames_never_receive_trust(aec, case):
    pcm, timestamp = bytes(320), 10.0
    if case != "missing":
        aec.enqueue([packet(pcm=bytes(640)), idle()])
    if case == "partial":
        pcm += bytes(2)
    elif case == "fault":
        aec._native.failure = "process"
    elif case == "stale":
        timestamp = 11.0
    elif case == "bad_clock":
        timestamp = float("nan")
    assert aec.process_frame(pcm, timestamp).trustworthy is False


def test_stereo_and_sources_remain_four_independent_channels(aec):
    stereo = array("h", [1000, -1000] * 160).tobytes()
    ym = array("f", [0.25, -0.5] * 160).tobytes()
    aec.enqueue(
        [
            replace(packet(pcm=stereo), channels=2),
            replace(packet("ym", pcm=ym), channels=2, sample_format="float32"),
        ]
    )
    aec.process(bytes(320), 10)
    decoded = array("h")
    decoded.frombytes(aec._native.calls[0][1])
    assert list(decoded) == [1000, -1000, 8192, -16384] * 160


@pytest.mark.parametrize("stamp", [float("nan"), float("inf"), 0.0])
def test_bad_capture_timestamp_is_not_an_estimated_clock(aec, stamp):
    aec.enqueue([packet(), idle()])
    pcm = b"\x55\x00" * 160
    assert aec.process(pcm, stamp) == pcm
    assert aec.status()["reason"] == "capture_timestamp_or_format_unknown"


@pytest.mark.parametrize("failure", ["process", "length"])
def test_native_failure_returns_entire_original_buffer(aec, failure):
    native = aec._native
    native.failure = failure
    pcm = b"\x77\x00" * 320
    aec.enqueue([packet(pcm=bytes(640)), idle()])
    assert aec.process(pcm, 10) == pcm
    assert aec.status()["state"] == "fault"
    assert aec.status()["bypassed_samples"] == 320
    assert aec.holdback_seconds == 0
    assert native.closed


def test_native_reset_failure_is_also_fail_open(aec):
    aec.enqueue([packet(), idle()])
    aec.process(bytes(320), 10)
    aec._native.failure = "reset"
    pcm = b"\x77\x00" * 160
    assert aec.process(pcm, 11) == pcm
    assert aec.status()["state"] == "fault"


def test_close_failure_does_not_break_reconfiguration(aec):
    aec._native.failure = "close"
    aec.configure(AecSettings())
    assert aec.status()["state"] == "disabled"
    aec.close()


def test_partial_frame_has_original_tail_and_no_sample_loss(aec):
    aec.enqueue([packet(pcm=bytes(640)), idle()])
    original = b"\x42\x00" * 181
    cleaned = aec.process(original, 10)
    assert len(cleaned) == len(original)
    assert cleaned[:320] != original[:320]
    assert cleaned[320:] == original[320:]
    assert aec.status()["resets"] == 1


@pytest.mark.parametrize("reason", ["reference_unknown", "output_latency_unknown", "output_error"])
def test_unknown_cuts_future_pcm_and_is_never_silence(aec, reason):
    aec.enqueue(
        [
            packet(pcm=bytes(960)),
            idle(),
            replace(packet(sequence=2, start=10.01, pcm=b""), reason=reason),
        ]
    )
    pcm = b"\x33\x00" * 160
    assert aec.process(pcm, 10) != pcm
    assert aec.process(pcm, 10.01) == pcm
    assert aec.process(pcm, 10.02) == pcm
    assert aec.status()["reason"] == reason


def test_lost_packets_between_active_markers_do_not_become_silence(aec):
    aec.enqueue([packet(), idle()])
    aec.process(bytes(320), 10)
    aec.enqueue(
        [
            replace(packet(sequence=3, start=10.04, pcm=b""), reason="output_active"),
            packet(sequence=4, start=10.06),
        ]
    )
    pcm = b"\x33\x00" * 160
    assert aec.process(pcm, 10.02) == pcm
    # begin -> PCM: ещё не писали новых samples, этот интервал известен.
    assert aec.process(pcm, 10.04) != pcm


def test_abort_discards_queued_tail_then_allows_new_epoch(aec):
    aec.enqueue(
        [
            packet(pcm=bytes(1600)),
            idle(),
            replace(packet(sequence=2, start=10.01, pcm=b""), reason="output_abort"),
        ]
    )
    aec.process(bytes(320), 10.02)
    assert aec._native.calls[-1][1] == bytes(1280)
    aec.enqueue([replace(packet(start=10.04), epoch=2)])
    aec.process(bytes(320), 10.04)
    assert aec._native.calls[-1][1] != bytes(1280)


def test_stale_epoch_cannot_replace_latest_idle(aec):
    aec.enqueue([idle("tts", start=10, epoch=3), idle()])
    aec.enqueue([packet()])
    aec.process(bytes(320), 10)
    assert aec.status()["sources"]["tts"]["epoch"] == 3
    assert aec.status()["sources"]["tts"]["ended"]
    assert aec.status()["stale_packets"] == 1


def test_overflow_invalidates_reference_until_both_sources_resync(aec):
    aec.enqueue([packet(pcm=bytes(960)), idle()])
    aec.process(bytes(320), 10)
    aec.enqueue([], overflow=1)
    pcm = b"\x33\x00" * 160
    assert aec.process(pcm, 10.01) == pcm
    aec.enqueue([packet(sequence=2, start=10.02), idle(sequence=2, start=10.02)])
    assert aec.process(pcm, 10.02) != pcm
    assert aec.status()["reference_overflows"] == 1


def test_drain_render_during_mute_keeps_queue_bounded_and_retains_latest_audio(aec, monkeypatch):
    now = 10.0
    monkeypatch.setattr("ayris.audio.aec.time.perf_counter", lambda: now)
    aec.enqueue([idle()])
    native = aec._native
    assert native is not None
    for sequence in range(1, 301):
        now = 10.0 + sequence * 0.01
        aec.enqueue([packet(sequence=sequence, start=now)])
        aec.drain_render()
    assert not native.calls
    assert aec.process_frame(bytes(320), now).trustworthy
    assert aec.status()["reference_overflows"] == 0


def test_resync_accepts_duplicate_silence_snapshots_without_overflow(aec):
    states = [idle("tts", start=10), idle()]
    aec.enqueue(states)
    assert aec.process_frame(bytes(320), 10).trustworthy
    aec.enqueue([], resync=True)
    assert not aec.process_frame(bytes(320), 10.01).trustworthy
    aec.enqueue(states, resync=True)
    assert aec.process_frame(bytes(320), 10.02).trustworthy
    assert aec.status()["reference_overflows"] == 0


def test_resync_discards_old_pcm_and_keeps_active_source_unknown(aec):
    aec.enqueue([packet(pcm=bytes(960)), idle()])
    assert aec.process_frame(bytes(320), 10).trustworthy
    aec.enqueue([replace(packet(pcm=b""), reason="reference_unknown"), idle()], resync=True)
    pcm = b"\x33\x00" * 160
    assert not aec.process_frame(pcm, 10.01).trustworthy
    assert aec.status()["reference_overflows"] == 0
    aec.enqueue([packet(sequence=2, start=10.02)])
    assert aec.process_frame(pcm, 10.02).trustworthy


def test_queue_bound_and_enable_snapshot_keeps_active_source_unknown(aec):
    for i in range(200):
        aec.enqueue([packet(sequence=i + 1, start=10 + i * 0.01)])
    assert len(aec._queue) <= 128
    assert aec._queue_bytes <= 512 * 1024
    aec.configure(AecSettings())
    aec.enqueue([idle(), packet(sequence=201, start=12)])
    aec.configure(AecSettings(mode="speex", driver_aec="off", alignment_ms=0))
    assert aec.process(bytes(320), 12) == bytes(320)
    assert aec.status()["processed_samples"] == 0


@pytest.mark.parametrize("ok", [False, True])
def test_self_test_cli_precedes_bootstrap_and_writes_windowed_report(monkeypatch, tmp_path, ok):
    import json

    from ayris import __main__ as entrypoint
    from ayris.audio import aec_self_test

    destination = tmp_path / "aec.json"
    report = {"ok": ok, "physical_acceptance": False, "error": "тест"}
    monkeypatch.setattr(aec_self_test, "run_self_test", lambda: report)
    monkeypatch.setattr(entrypoint, "_bootstrap", lambda _options: pytest.fail("bootstrap"))
    monkeypatch.setattr(entrypoint.sys, "stdout", None)
    monkeypatch.setattr(entrypoint.sys, "stderr", None)
    result = entrypoint.main(["--aec-self-test", "--aec-self-test-report", str(destination)])
    assert result == (entrypoint.EXIT_OK if ok else entrypoint.EXIT_FAILURE)
    assert json.loads(destination.read_text(encoding="utf-8")) == report


def test_self_test_cli_rejects_report_without_run():
    from ayris.__main__ import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--aec-self-test-report", "unused.json"])


def test_nonfinite_render_float_faults_without_destroying_microphone(aec):
    aec.enqueue(
        [
            replace(
                packet(pcm=array("f", [math.nan] * 160).tobytes()),
                sample_format="float32",
            ),
            idle(),
        ]
    )
    pcm = b"\x33\x00" * 160
    assert aec.process(pcm, 10) == pcm
    assert aec.status()["state"] == "fault"
