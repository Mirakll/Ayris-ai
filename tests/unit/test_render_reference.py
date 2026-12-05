"""Render-reference: точный PCM, clocks, bounded IPC и сбои/restart."""

from __future__ import annotations

import time
from concurrent.futures import Future
from dataclasses import asdict, replace
from itertools import pairwise
from types import SimpleNamespace
from typing import Never

import pytest

from ayris.audio.render_reference import (
    ReferenceBridge,
    RenderPacket,
    RenderTap,
    decode_batch,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(now=10.0, serial=100)

    def epoch() -> int:
        state.serial += 1
        return state.serial

    monkeypatch.setattr(
        "ayris.audio.render_reference.time",
        SimpleNamespace(perf_counter=lambda: state.now, perf_counter_ns=epoch),
    )
    return state


def pcm_packet(sequence=1, epoch=1, source="tts"):
    return RenderPacket(source, epoch, sequence, 10, 16000, 1, bytes(320), duration=0.01)


def batch_for(packet):
    data = asdict(packet)
    data.pop("pcm")
    return {"items": [dict(data, offset=0, size=len(packet.pcm))], "overflow": 0}


def test_batch_roundtrip_copies_all_metadata():
    p = pcm_packet()
    assert decode_batch(batch_for(p), p.pcm) == ([p], 0)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("epoch", True),
        ("sequence", 0),
        ("channels", 3),
        ("sample_rate", 0),
        ("start", float("nan")),
        ("latency", float("inf")),
        ("start", -1),
        ("offset", 1),
        ("size", 319),
        ("duration", 0.02),
        ("sample_format", "double"),
        ("reason", "anything"),
        ("source", "browser"),
    ],
)
def test_malformed_batch_rejected_before_enqueue(key, value):
    p = pcm_packet()
    batch = batch_for(p)
    batch["items"][0][key] = value
    with pytest.raises(ValueError):
        decode_batch(batch, p.pcm)


def test_trailing_pcm_overlapping_offsets_and_empty_marker_rejected():
    p = pcm_packet()
    with pytest.raises(ValueError):
        decode_batch(batch_for(p), p.pcm + bytes(2))
    batch = batch_for(p)
    batch["items"] *= 2
    with pytest.raises(ValueError):
        decode_batch(batch, p.pcm * 2)
    with pytest.raises(ValueError):
        decode_batch(batch_for(replace(p, pcm=b"", duration=0)), b"")


@pytest.mark.parametrize("resync", [0, 1, None, "true"])
def test_resync_marker_requires_boolean(resync):
    p = pcm_packet()
    batch = batch_for(p)
    batch["resync"] = resync
    with pytest.raises(ValueError):
        decode_batch(batch, p.pcm)


def test_tap_publishes_only_successful_pcm_and_preserves_queued_tail(clock):
    packets = []
    tap = RenderTap("tts", 16000, 1, packets.append)
    ticket = tap.begin()
    assert not any(p.pcm for p in packets)
    clock.now += 0.02
    pcm = b"\x33\x00" * 320
    tap.commit(ticket, pcm, SimpleNamespace(latency=0.05))
    assert packets[-1].pcm is pcm
    assert packets[-1].start == pytest.approx(10.05)
    assert packets[-1].duration == pytest.approx(0.02)
    tap.idle()
    assert packets[-1].start == pytest.approx(10.07)
    assert packets[-1].reason == "output_idle"
    snapshot = []
    tap.set_sink(snapshot.append)
    assert snapshot[-1].start == pytest.approx(10.07)


def test_abort_invalidates_inflight_write_and_can_confirm_stop_later(clock):
    packets = []
    tap = RenderTap("ym", 16000, 1, packets.append)
    ticket = tap.begin()
    tap.end(reason="reference_unknown")
    tap.commit(ticket, bytes(320), SimpleNamespace(latency=0.05))
    assert not any(p.pcm for p in packets)
    tap.end()
    assert packets[-1].reason == "output_abort"
    assert packets[-1].start == clock.now


def test_stop_keeps_previous_reference_and_invalidates_inflight_write(clock):
    packets = []
    tap = RenderTap("tts", 16000, 1, packets.append)
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
    previous = packets[-1]
    ticket = tap.begin()
    clock.now += 0.02
    tap.begin_stop()
    assert tap.closed
    assert packets[-1].reason == "output_stopping"
    assert packets[-1].epoch == previous.epoch
    tap.commit(ticket, bytes(320), SimpleNamespace(latency=0.05))
    assert len([p for p in packets if p.pcm]) == 1
    clock.now += 0.01
    tap.end(reason="output_abort")
    assert packets[-1].reason == "output_abort" and packets[-1].start == clock.now


def test_new_phrase_after_confirmed_idle_starts_without_output_gap(clock):
    packets = []
    tap = RenderTap("tts", 16000, 1, packets.append)
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
    tap.idle()
    previous = packets[-1]
    clock.now += 0.3
    ticket = tap.begin()
    active = packets[-1]
    tap.commit(ticket, bytes(320), SimpleNamespace(latency=0.05))
    assert active.reason == "output_active" and active.epoch > previous.epoch
    assert packets[-1].epoch == active.epoch and packets[-1].reason == ""
    assert packets[-1].start == pytest.approx(clock.now + 0.05)


@pytest.mark.parametrize("latency", [None, 0.0, float("nan"), 2.0])
def test_unknown_latency_is_not_working_aec(clock, latency):
    packets = []
    tap = RenderTap("tts", 16000, 1, packets.append)
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=latency))
    tap.idle()
    assert not any(p.pcm for p in packets)
    assert packets[-1].reason == "reference_unknown"


def test_drift_correction_keeps_spans_contiguous(clock):
    packets = []
    tap = RenderTap("tts", 16000, 1, packets.append)
    for _ in range(6):
        ticket = tap.begin()
        clock.now += 0.0105
        tap.commit(ticket, bytes(320), SimpleNamespace(latency=0.05))
    pcm = [p for p in packets if p.pcm]
    for left, right in pairwise(pcm):
        assert right.start == pytest.approx(left.start + left.duration, abs=1e-10)
        assert abs(right.duration / 0.01 - 1) <= 0.00101


def test_sink_failure_cannot_abort_playback(clock):
    def fail(_p) -> Never:
        raise RuntimeError("observer failed")

    tap = RenderTap("tts", 16000, 1, fail)
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
    tap.end()


def test_snapshot_failure_delivers_unknown_route_after_idle(clock):
    packets = []
    fail = False
    route = object()

    def snapshot() -> object:
        if fail:
            raise RuntimeError("route observer failed")
        return route

    tap = RenderTap("tts", 16000, 1, packets.append, route_snapshot=snapshot)
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
    tap.idle()
    old = packets[-1]
    assert old.route is route and old.reason == "output_idle"
    fail = True
    tap.begin()
    assert packets[-1].epoch > old.epoch
    assert packets[-1].reason == "output_active" and packets[-1].route is None


def test_transient_sink_failure_recovers_without_claiming_old_silence(clock):
    packets = []
    fail = False

    def sink(packet) -> None:
        if fail:
            raise RuntimeError("transport failed")
        packets.append(packet)

    tap = RenderTap("tts", 16000, 1, sink)
    tap.commit(tap.begin(), bytes(320), SimpleNamespace(latency=0.05))
    tap.idle()
    previous = packets[-1]
    fail = True
    ticket = tap.begin()
    fail = False
    tap.commit(ticket, bytes(320), SimpleNamespace(latency=0.05))
    assert tap.sink is sink
    assert packets[-1].pcm
    assert packets[-1].epoch > previous.epoch
    assert packets[-1].reason == "output_gap"


class Manager:
    def __init__(self) -> None:
        self.calls = []
        self.futures = []

    def call(self, *args: object, **kwargs: object) -> Future:
        future = Future()
        self.calls.append((args, kwargs))
        self.futures.append(future)
        return future


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


@pytest.mark.parametrize("ready_first", [False, True])
def test_startup_sends_resync_without_inventing_reference_loss(ready_first):
    manager = Manager()
    bridge = ReferenceBridge(manager)
    try:
        bridge.submit(pcm_packet())
        if ready_first:
            bridge.worker_ready(1)
        bridge.enable(True)
        if not ready_first:
            bridge.worker_ready(1)
        wait_for(lambda: len(manager.calls) == 1)
        params = manager.calls[0][0][2]
        assert params["overflow"] == 0
        assert params["resync"] is True
        assert params["items"][0]["reason"] == "reference_unknown"
        assert manager.calls[0][1]["audio"] is None
    finally:
        bridge.close()
        bridge._thread.join(timeout=3)


def test_reenable_keeps_pending_reference_loss_and_restores_latest_states():
    manager = Manager()
    bridge = ReferenceBridge(manager)
    try:
        bridge.submit(pcm_packet())
        bridge.worker_ready(1)
        bridge.enable(True)
        wait_for(lambda: len(manager.calls) == 1)
        bridge.submit(pcm_packet(sequence=2))
        bridge.enable(False)
        bridge.enable(True)
        manager.futures[0].set_result({})
        wait_for(lambda: len(manager.calls) == 2)
        params = manager.calls[1][0][2]
        assert params["overflow"] == 1  # queued PCM discarded on disable
        assert params["resync"] is True
        assert params["items"][0]["sequence"] == 2
        assert params["items"][0]["reason"] == "reference_unknown"
        manager.futures[1].set_result({})
        bridge.enable(False)
        bridge.enable(True)
        wait_for(lambda: len(manager.calls) == 3)
        assert manager.calls[2][0][2]["overflow"] == 0
        assert manager.calls[2][0][2]["resync"] is True
    finally:
        bridge.close()
        bridge._thread.join(timeout=3)


def test_sender_bounds_memory_and_timeout_blocks_same_incarnation():
    manager = Manager()
    bridge = ReferenceBridge(manager)
    try:
        bridge.submit(pcm_packet())
        bridge.worker_ready(1)
        bridge.enable(True)
        wait_for(lambda: len(manager.calls) == 1)
        for i in range(200):
            bridge.submit(pcm_packet(i + 2))
        assert bridge.status()["queued_bytes"] <= bridge.MAX_BYTES
        assert len(manager.calls) == 1  # один outstanding Future
        args, kwargs = manager.calls[0]
        assert args[:2] == ("audio", "render_reference")
        assert kwargs["autostart"] is False
        assert kwargs["worker_generation"] == 1
        manager.futures[0].set_exception(TimeoutError("worker still owns shared memory"))
        wait_for(lambda: bridge.status()["blocked"])
        bridge.enable(False)
        bridge.enable(True)
        bridge.worker_ready(1)
        assert bridge.status()["blocked"]
        bridge.worker_ready(2)
        wait_for(lambda: len(manager.calls) == 2)
        assert manager.calls[1][1]["worker_generation"] == 2
    finally:
        bridge.close()
        bridge._thread.join(timeout=3)


def test_late_old_future_failure_does_not_clear_new_epoch_snapshot():
    manager = Manager()
    bridge = ReferenceBridge(manager)
    try:
        bridge.submit(pcm_packet())
        bridge.worker_ready(1)
        bridge.enable(True)
        wait_for(lambda: len(manager.calls) == 1)
        bridge.worker_ready(2)
        bridge.submit(pcm_packet(sequence=2, epoch=2))
        manager.futures[0].set_exception(RuntimeError("old worker exited"))
        wait_for(lambda: len(manager.calls) == 2)
        assert manager.calls[1][1]["worker_generation"] == 2
        assert any(p["epoch"] == 2 for p in manager.calls[1][0][2]["items"])
        assert not bridge.status()["blocked"]
    finally:
        bridge.close()
        bridge._thread.join(timeout=3)


def test_failed_batch_preserves_undelivered_overflow_count_after_restart():
    manager = Manager()
    bridge = ReferenceBridge(manager)
    try:
        bridge.submit(pcm_packet())
        bridge.worker_ready(1)
        bridge.enable(True)
        wait_for(lambda: len(manager.calls) == 1)
        for i in range(200):
            bridge.submit(pcm_packet(i + 2))
        manager.futures[0].set_result({})
        wait_for(lambda: len(manager.calls) == 2)
        lost = manager.calls[1][0][2]["overflow"]
        assert lost > 0
        manager.futures[1].set_exception(TimeoutError("batch was not acknowledged"))
        wait_for(lambda: bridge.status()["blocked"])
        bridge.worker_ready(2)
        wait_for(lambda: len(manager.calls) == 3)
        assert manager.calls[2][0][2]["overflow"] >= lost + 1
        assert manager.calls[2][0][2]["resync"] is True
    finally:
        bridge.close()
        bridge._thread.join(timeout=3)


def test_stale_render_cannot_replace_new_snapshot_while_bridge_disabled():
    bridge = ReferenceBridge(Manager())
    newer = replace(pcm_packet(epoch=2), pcm=b"", duration=0, reason="output_idle")
    bridge.submit(newer)
    bridge.submit(pcm_packet())
    assert bridge._latest["tts"] == newer
    bridge.close()
