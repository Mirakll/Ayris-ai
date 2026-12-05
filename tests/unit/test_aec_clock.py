"""Callback jitter не должен постоянно обнулять адаптацию; gaps не скрываем."""

from itertools import pairwise

import pytest

from ayris.audio.clock import CaptureClock, LegacyWasapiCaptureClock, RenderClock


@pytest.mark.parametrize("drift_ppm", [-300, 0, 300])
def test_render_clock_ignores_prefill_and_tracks_rate_with_jitter(drift_ppm):
    clock = RenderClock()
    speed = 1 + drift_ppm / 1_000_000
    now = 100.0
    durations = []
    # Первые 40 мс помещаются в очередь сразу; offset не является дрейфом.
    for _ in range(2):
        durations.append(clock.duration(0.02, now, now + 0.0001))
        now += 0.0001
    for index in range(3000):
        after = 100.0002 + (index + 1) * 0.02 * speed + (0.003 if index % 2 else 0)
        durations.append(clock.duration(0.02, now, after))
        now = after
    assert durations[-1] / 0.02 == pytest.approx(speed, abs=0.00004)
    assert abs(sum(durations) - len(durations) * 0.02 * speed) < 0.003


def test_callback_jitter_keeps_sample_timeline(monkeypatch):
    clock = CaptureClock()
    now = [100.0]
    monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: now[0])
    timestamps = []
    for index in range(300):
        now[0] = 100 + index * 0.02 + (0.008 if index % 2 else 0)
        timestamps.append(clock.timestamp(50, 50, 960, 48000, False))
    assert timestamps[-1] == pytest.approx(105.98, abs=0.001)
    assert max(abs(b - a - 0.02) for a, b in pairwise(timestamps)) <= 0.000021


@pytest.mark.parametrize("overflow,jump", [(True, 0.01), (False, 0.2)])
def test_overflow_and_large_clock_jump_reanchor(monkeypatch, overflow, jump):
    clock = CaptureClock()
    now = [100.0]
    monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: now[0])
    assert clock.timestamp(50, 50, 960, 48000, False) == 100
    now[0] += 0.02 + jump
    assert clock.timestamp(50, 50, 960, 48000, overflow) == now[0]


def test_unknown_clock_stays_unknown_and_recovery_reanchors(monkeypatch):
    import math

    clock = CaptureClock()
    monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: 100.0)
    assert clock.timestamp(50, 50.03, 960, 48000, False) == pytest.approx(99.97)
    assert math.isnan(clock.timestamp(0, 0, 960, 48000, False))
    assert clock.timestamp(50, 50, 960, 48000, False) == 100


def _legacy_clock(monkeypatch) -> LegacyWasapiCaptureClock:
    clock = LegacyWasapiCaptureClock()
    monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: 100.0)
    clock.synchronize(lambda: 50.0)
    return clock


@pytest.mark.parametrize("padding", [0.0, 0.01, 0.04])
def test_legacy_wasapi_reflects_padding_preserving_split_offsets(monkeypatch, padding):
    clock = _legacy_clock(monkeypatch)
    # NonAdaptingProcess делит host batch; currentTime остаётся прежним,
    # inputBufferAdcTime увеличивается после каждого callback на frames/rate.
    expected = 100.0 - padding
    elapsed = 0.0
    for frames in (240, 480, 960, 144):
        stamp = clock.timestamp(50 + padding + elapsed, 50, frames, 48000, False)
        assert stamp == pytest.approx(expected + elapsed, abs=0.000001)
        elapsed += frames / 48000


def test_legacy_clock_uses_stream_time_without_callback_scheduling_delay(monkeypatch):
    clock = _legacy_clock(monkeypatch)
    monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: 200.0)
    assert clock.timestamp(50.04, 50.0, 480, 48000, False) == pytest.approx(99.96)


@pytest.mark.parametrize("overflow,jump", [(True, 0.01), (False, 0.2)])
def test_legacy_overflow_and_large_metadata_jump_reanchor(monkeypatch, overflow, jump):
    clock = _legacy_clock(monkeypatch)
    assert clock.timestamp(50.01, 50, 480, 48000, False) == pytest.approx(99.99)
    assert clock.timestamp(50.02 + jump, 50.01 + jump, 480, 48000, overflow) == pytest.approx(
        100.0 + jump
    )


@pytest.mark.parametrize(
    "adc,current,frames,rate",
    [
        (0, 0, 480, 48000),
        (float("nan"), 50, 480, 48000),
        (49.99, 50, 480, 48000),
        (53, 50, 480, 48000),
        (50, 50, 0, 48000),
        (50, 50, 480, 0),
    ],
)
def test_legacy_unknown_metadata_is_not_invented(monkeypatch, adc, current, frames, rate):
    import math

    clock = _legacy_clock(monkeypatch)
    assert math.isnan(clock.timestamp(adc, current, frames, rate, False))
    assert clock.timestamp(50.02, 50.02, 480, 48000, False) == pytest.approx(100.02)


def test_legacy_rejects_split_with_unaccounted_sample_offset(monkeypatch):
    import math

    clock = _legacy_clock(monkeypatch)
    clock.timestamp(50.01, 50, 480, 48000, False)
    assert math.isnan(clock.timestamp(50.03, 50, 480, 48000, False))


def test_legacy_unknown_stream_clock_does_not_enable_capture_timing(monkeypatch):
    import math

    clock = LegacyWasapiCaptureClock()
    monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: 100)
    clock.synchronize(lambda: float("nan"))
    assert math.isnan(clock.timestamp(50, 50, 480, 48000, False))


def test_other_host_api_still_rejects_future_adc(monkeypatch):
    import math

    monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: 100)
    assert math.isnan(CaptureClock().timestamp(50.01, 50, 480, 48000, False))
