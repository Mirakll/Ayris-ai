"""Жизненный цикл ограниченной пробы без микрофона, моделей и воспроизведения."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ayris.audio.aec_webrtc import BACKEND
from ayris.audio.diagnostic_probe import (
    EXPECTED_REPLIES,
    BoundedProbeSession,
    active_ready,
    prepared_muted,
)

pytestmark = pytest.mark.unit


class Timer:
    def __init__(self, seconds: float, callback: Callable[[], None]) -> None:
        self.seconds = seconds
        self.callback = callback
        self.started = False
        self.cancelled = False
        self.cancel_error = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True
        if self.cancel_error:
            raise RuntimeError("timer cancellation failed")

    def fire(self) -> None:
        self.callback()


class Rig:
    def __init__(self, run: Path) -> None:
        self.now = 20_000_000_000
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.logs: list[tuple[str, dict[str, Any]]] = []
        self.timers: list[Timer] = []
        self.muted = True
        self.recording = False
        self.diagnostic = False
        self.running = True
        self.errors: set[str] = set()
        self.bad_results: set[str] = set()
        self.log_error = ""
        self.cancel_error = False
        self.session = BoundedProbeSession(
            run,
            "a" * 32,
            self.rpc,
            self.cancel,
            self.log,
            clock_ns=lambda: self.now,
            timer_factory=self.timer,
        )

    def timer(self, seconds: float, callback: Callable[[], None]) -> Timer:
        timer = Timer(seconds, callback)
        self.timers.append(timer)
        return timer

    def rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((method, params))
        key = f"{method}:{params.get('muted', params.get('enabled', params.get('stop', 'start')))}"
        if method in self.errors or key in self.errors:
            raise RuntimeError(key)
        if method == "mute":
            self.muted = params["muted"]
            result = {"muted": self.muted}
        elif method == "stop":
            self.running = False
            result = {"running": False}
        elif method == "record":
            self.recording = params["enabled"]
            result = {"recording": self.recording, "path": params.get("path", "closed.wav")}
        elif method == "acoustic_probe":
            self.diagnostic = params.get("stop") is not True
            result = {"diagnostic": self.diagnostic, "physical_acceptance": False}
        else:
            raise AssertionError(method)
        if method in self.bad_results or key in self.bad_results:
            return {}
        return result

    def cancel(self, reason: str) -> None:
        self.calls.append(("cancel", {"reason": reason}))
        if self.cancel_error:
            raise RuntimeError("cancel failed")

    def log(self, kind: str, data: dict[str, Any]) -> None:
        self.logs.append((kind, data))
        if self.log_error == kind:
            raise RuntimeError("log failed")

    def begin(self, phase: str = "near-one", **overrides: Any) -> dict[str, Any]:
        args = {"present": True, "issued_at_ns": self.now}
        args.update(overrides)
        return self.session.begin(phase, phase + ".wav", 15, **args)


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def reply(phase: str, request: str = "current") -> dict[str, Any]:
    text = EXPECTED_REPLIES[phase]
    return {
        "request_id": request,
        "text": text,
        "reason": "completed",
        "spoken_fragments": [text],
        "playback_tail_unknown": False,
    }


def test_pcm_opens_before_unmute_and_pause_closes_gate_first(rig: Rig) -> None:
    assert rig.session.phase == "idle" and rig.muted
    rig.begin()
    assert rig.calls[:4] == [
        ("mute", {"muted": True}),
        (
            "record",
            {"enabled": True, "path": str(rig.session.run / "near-one.wav"), "pre_roll_ms": 0},
        ),
        ("acoustic_probe", {"token": "a" * 32, "seconds": 15.0}),
        ("mute", {"muted": False}),
    ]
    assert rig.timers[0].started and not rig.muted
    rig.session.finish("complete")
    assert [method for method, _ in rig.calls[4:]] == ["mute", "cancel", "record", "acoustic_probe"]
    assert rig.muted and not rig.recording and not rig.diagnostic
    assert rig.session.phase == "paused" and not rig.session.closed
    assert rig.timers[0].cancelled
    calls = len(rig.calls)
    rig.session.finish("duplicate")
    assert len(rig.calls) == calls
    rig.session.finish("stop", terminal=True)
    assert rig.session.closed and rig.session.phase == "finished"


def test_record_boundaries_cover_only_the_real_rpc_and_keep_the_phase_lease(rig: Rig) -> None:
    rpc = rig.session.rpc
    boundaries = []

    def timed_rpc(method: str, params: dict[str, Any]) -> dict[str, Any]:
        rig.now += 10_000_000
        before = rig.now
        result = rpc(method, params)
        rig.now += 20_000_000
        if method == "record":
            # The outer timestamps include entry/return, not later gate setup
            # or output cancellation. Keep the actual scope across finish.
            boundaries.append((before - 10_000_000, rig.now, result))
        return result

    rig.session.rpc = timed_rpc
    rig.begin("echo-prepare")
    epoch = rig.session.active_epoch
    rig.session.echo_started()
    rig.session.finish("echo-complete")
    events = dict(rig.logs)
    start = events["probe_started"]["record_timing"]
    stop = events["probe_closed"]["record_timing"]
    path = str(rig.session.run / "echo-prepare.wav")
    assert start["path"] == stop["path"] == path
    assert start["lease_epoch"] == stop["lease_epoch"] == epoch
    assert events["probe_closed"]["source_phase"] == "echo-only"
    for timing, (before, after, result) in zip((start, stop), boundaries, strict=True):
        assert timing == {
            "before_ns": before,
            "after_ns": after,
            "result": result,
            "path": path,
            "lease_epoch": epoch,
        }
    assert start["after_ns"] < stop["before_ns"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"present": False},
        {"present": "yes"},
        {"issued_at_ns": True},
        {"issued_at_ns": 9_999_999_999},
        {"issued_at_ns": 20_000_000_001},
    ],
)
def test_stale_or_missing_presence_never_opens_input(rig: Rig, overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        rig.begin(**overrides)
    assert not rig.calls and rig.muted and not rig.timers


@pytest.mark.parametrize("seconds", [0, 91, True, float("nan"), float("inf"), "15"])
def test_invalid_budget_never_opens_input(rig: Rig, seconds: Any) -> None:
    with pytest.raises(ValueError):
        rig.session.begin("near-one", "test.wav", seconds, present=True, issued_at_ns=rig.now)
    assert not rig.calls


@pytest.mark.parametrize("name", ["../outside.wav", "record.txt", "already.wav"])
def test_recording_cannot_escape_or_overwrite_run(rig: Rig, name: str) -> None:
    (rig.session.run / "already.wav").touch()
    with pytest.raises(ValueError):
        rig.session.begin("near-one", name, 15, present=True, issued_at_ns=rig.now)
    assert not rig.calls


def test_timeout_works_without_polling_and_old_timer_cannot_close_new_phase(rig: Rig) -> None:
    rig.begin()
    first = rig.timers[0]
    rig.session.finish("complete")
    rig.begin("near-two")
    first.fire()
    assert not rig.muted and rig.session.phase == "near-two"
    rig.timers[1].fire()
    assert rig.muted and not rig.recording and not rig.diagnostic
    assert rig.session.closed and rig.session.phase == "finished"
    with pytest.raises(ValueError):
        rig.begin("double-one")


def test_followup_preserves_wav_deadline_and_ignores_unrelated_tts(rig: Rig) -> None:
    rig.begin("near-two")
    deadline, path = rig.session.deadline_ns, rig.session.recording_path
    current = reply("near-two")
    rig.session.observe("TtsStarted", current)
    rig.session.observe("TtsStarted", {"request_id": "other", "text": "Посторонняя речь"})
    assert rig.session.observe("TtsFinished", reply("near-two", "other")) is None
    assert rig.session.observe("TtsFinished", current) == "followup"
    assert rig.session.phase == "followup" and rig.session.recording_path == path
    assert rig.session.deadline_ns == deadline and len(rig.timers) == 1
    assert not rig.muted and rig.recording
    assert rig.session.observe("TtsFinished", current) is None
    followup = reply("followup", "next")
    rig.session.observe("TtsStarted", followup)
    assert rig.session.observe("TtsFinished", followup) == "pause"
    assert rig.session.observe("TtsStarted", followup) is None
    assert rig.session.observe("TtsFinished", followup) is None
    rig.session.finish("complete")
    assert rig.muted


def test_expired_or_old_phase_never_starts_queued_output(rig: Rig) -> None:
    rig.begin("double-one")
    first = rig.session.active_epoch
    assert first is not None and rig.session.output_allowed(first)
    rig.session.finish("phase-complete")
    rig.begin("double-two")
    second = rig.session.active_epoch
    assert second is not None and second != first
    assert not rig.session.output_allowed(first)
    assert rig.session.output_allowed(second)
    # The executor can wake before the timer callback has acquired its lock.
    rig.now = rig.session.deadline_ns or 0
    assert rig.session.active_epoch is None
    assert not rig.session.output_allowed(second)
    rig.session.expire()
    assert rig.muted and not rig.recording and not rig.diagnostic


def test_completed_reply_blocks_queued_output_before_pause_is_drained(rig: Rig) -> None:
    rig.begin("double-one")
    epoch = rig.session.active_epoch
    current = reply("double-one")
    rig.session.observe("TtsStarted", current)
    assert rig.session.observe("TtsFinished", current) == "pause"
    assert not rig.session.output_allowed(epoch)
    rig.session.finish("phase-complete")
    closed = next(data for kind, data in rig.logs if kind == "probe_closed")
    assert closed["source_phase"] == "double-one"


def test_queued_cleanup_from_old_phase_cannot_close_current_wav(rig: Rig) -> None:
    rig.begin("near-one")
    first = rig.session.active_epoch
    assert first is not None
    rig.session.finish("phase-complete")
    rig.begin("near-two")
    calls = len(rig.calls)
    rig.session.finish("late-error", terminal=True, _epoch=first)
    assert len(rig.calls) == calls
    assert not rig.session.closed and not rig.muted and rig.recording
    assert rig.session.phase == "near-two"


@pytest.mark.parametrize(
    "changed",
    [
        {"reason": "cancelled"},
        {"reason": "error"},
        {"request_id": "late"},
        {"text": "другой ответ"},
        {"spoken_fragments": []},
        {"spoken_fragments": ["Первая"]},
        {"spoken_fragments": [None]},
        {"playback_tail_unknown": True},
        {"playback_tail_unknown": None},
    ],
)
def test_incomplete_or_late_receipts_never_end_phase(rig: Rig, changed: dict[str, Any]) -> None:
    rig.begin()
    rig.session.observe("TtsStarted", reply("near-one"))
    finished = reply("near-one") | changed
    assert rig.session.observe("TtsFinished", finished) is None
    assert rig.session.phase == "near-one" and rig.recording
    rig.session.finish("stop", terminal=True)
    assert rig.session.observe("TtsFinished", reply("near-one")) is None


@pytest.mark.parametrize("key", ["mute:True", "record:True", "acoustic_probe:start", "mute:False"])
@pytest.mark.parametrize("bad_result", [False, True])
def test_start_failure_closes_all_resources(rig: Rig, key: str, bad_result: bool) -> None:
    (rig.bad_results if bad_result else rig.errors).add(key)
    with pytest.raises(RuntimeError):
        rig.begin()
    assert rig.session.closed and rig.session.failed
    assert not rig.recording and not rig.diagnostic
    assert rig.muted or not rig.running
    assert ("record", {"enabled": False}) in rig.calls
    assert ("acoustic_probe", {"stop": True}) in rig.calls


def test_cancel_error_and_timer_error_still_close_wav_and_lease(rig: Rig) -> None:
    rig.begin()
    rig.cancel_error = True
    rig.timers[0].cancel_error = True
    with pytest.raises(RuntimeError, match="timer:.*cancel:"):
        rig.session.finish("error")
    assert rig.muted and not rig.recording and not rig.diagnostic
    assert rig.session.closed and rig.session.failed


@pytest.mark.parametrize("kind", ["probe_started", "phase_transition", "probe_closed"])
def test_log_failure_leaves_input_closed(rig: Rig, kind: str) -> None:
    if kind == "probe_started":
        rig.log_error = kind
        with pytest.raises(RuntimeError, match="log failed"):
            rig.begin()
    else:
        rig.begin("near-two")
        rig.log_error = kind
        if kind == "phase_transition":
            rig.session.observe("TtsStarted", reply("near-two"))
            with pytest.raises(RuntimeError, match="log failed"):
                rig.session.observe("TtsFinished", reply("near-two"))
        else:
            with pytest.raises(RuntimeError, match="log failed"):
                rig.session.finish("complete")
    assert rig.muted and not rig.recording and not rig.diagnostic
    assert rig.session.closed and rig.session.failed


def test_start_error_is_preserved_when_cleanup_also_fails(rig: Rig) -> None:
    rig.errors.update({"record:True", "acoustic_probe:True"})
    with pytest.raises(RuntimeError, match="^record:True$"):
        rig.begin()
    assert rig.session.closed and rig.muted
    assert rig.logs[-1][0] == "probe_closed"
    assert rig.logs[-1][1]["errors"]


def test_timer_can_mute_while_start_log_blocks(rig: Rig) -> None:
    entered, release = threading.Event(), threading.Event()
    original_log = rig.session.log

    def blocked_log(kind: str, data: dict[str, Any]) -> None:
        if kind == "probe_started":
            entered.set()
            assert release.wait(3)
        original_log(kind, data)

    rig.session.log = blocked_log
    thread = threading.Thread(target=rig.begin)
    thread.start()
    try:
        assert entered.wait(3)
        rig.timers[0].fire()
        assert rig.muted and rig.session.closed
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive()


@pytest.mark.parametrize("echo", [False, True])
def test_transition_keeps_its_lease_when_timeout_closes_input_during_logging(
    rig: Rig, echo: bool
) -> None:
    rig.begin("echo-prepare" if echo else "near-two")
    epoch = rig.session.active_epoch
    path, deadline = rig.session.recording_path, rig.session.deadline_ns
    entered, release = threading.Event(), threading.Event()
    original_log = rig.session.log
    errors: list[BaseException] = []

    def blocked_log(kind: str, data: dict[str, Any]) -> None:
        if kind == "phase_transition":
            entered.set()
            assert release.wait(3)
        original_log(kind, data)

    def transition() -> None:
        try:
            if echo:
                rig.session.echo_started()
            else:
                rig.session.observe("TtsStarted", reply("near-two"))
                rig.session.observe("TtsFinished", reply("near-two"))
        except BaseException as exc:
            errors.append(exc)

    rig.session.log = blocked_log
    thread = threading.Thread(target=transition)
    thread.start()
    try:
        assert entered.wait(3)
        transition_ns = rig.now
        rig.now += 61_000_000_000
        rig.timers[0].fire()
        assert rig.muted and not rig.recording and rig.session.closed
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive() and not errors
    data = next(data for kind, data in rig.logs if kind == "phase_transition")
    assert data == {
        "phase": "echo-only" if echo else "followup",
        "automatic": not echo,
        "lease_epoch": epoch,
        "deadline_ns": deadline,
        "path": str(path),
        "transition_ns": transition_ns,
    }


def test_timeout_during_preparation_prevents_unmute(rig: Rig) -> None:
    original_rpc = rig.session.rpc

    def delayed_rpc(method: str, params: dict[str, Any]) -> dict[str, Any]:
        result = original_rpc(method, params)
        if method == "record" and params.get("enabled"):
            rig.now += 15_000_000_000
            rig.timers[0].fire()
        return result

    rig.session.rpc = delayed_rpc
    with pytest.raises(RuntimeError):
        rig.begin()
    assert ("mute", {"muted": False}) not in rig.calls
    assert rig.muted and not rig.recording and not rig.diagnostic


def test_terminal_finish_waits_for_cleanup_owned_by_timer(rig: Rig) -> None:
    rig.begin()
    entered, release = threading.Event(), threading.Event()
    original_rpc = rig.session.rpc

    def delayed_close(method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "record" and params.get("enabled") is False:
            entered.set()
            assert release.wait(3)
        return original_rpc(method, params)

    rig.session.rpc = delayed_close
    thread = threading.Thread(target=rig.timers[0].fire)
    thread.start()
    try:
        assert entered.wait(3)
        assert rig.muted and rig.session.closed
        rig.session.finish("shutdown", terminal=True)
        assert not rig.session.wait_quiescent(0)
        assert rig.recording
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive()
    assert rig.session.wait_quiescent(0)
    assert not rig.recording and not rig.diagnostic


def test_timeout_from_other_thread_during_rpc_does_not_unmute(rig: Rig) -> None:
    entered, release = threading.Event(), threading.Event()
    original_rpc = rig.session.rpc
    failures: list[str] = []

    def delayed_record(method: str, params: dict[str, Any]) -> dict[str, Any]:
        result = original_rpc(method, params)
        if method == "record" and params.get("enabled") is True:
            entered.set()
            assert release.wait(3)
        return result

    def start() -> None:
        try:
            rig.begin()
        except RuntimeError as exc:
            failures.append(str(exc))

    rig.session.rpc = delayed_record
    starter = threading.Thread(target=start)
    starter.start()
    assert entered.wait(3)
    timer = threading.Thread(target=rig.timers[0].fire)
    timer.start()
    try:
        # The timeout claims the phase before waiting for the serialized RPC.
        limit = time.monotonic() + 3
        while not rig.session.closed and time.monotonic() < limit:
            time.sleep(0.001)
        assert rig.session.closed
        rig.session.finish("shutdown", terminal=True)
        assert not rig.session.wait_quiescent(0)
    finally:
        release.set()
        starter.join(3)
        timer.join(3)
    assert not starter.is_alive() and not timer.is_alive()
    assert failures and rig.session.wait_quiescent(0)
    assert ("mute", {"muted": False}) not in rig.calls
    assert rig.muted and not rig.recording and not rig.diagnostic


def test_repeated_phase_is_a_failure_not_an_automatic_retry(rig: Rig) -> None:
    rig.begin()
    rig.session.finish("complete")
    with pytest.raises(ValueError):
        rig.begin()
    assert rig.muted and not rig.recording


def ready_status(*, muted: bool) -> dict[str, Any]:
    return {
        "audio": {
            "running": True,
            "muted": muted,
            "recording": not muted,
            "frames": 640,
            "dropped_blocks": 0,
            "overflows": 0,
            "aec": {
                "backend": BACKEND,
                "state": "awaiting_reference" if muted else "active",
                "driver_aec": "off",
                "route_problem": "" if not muted else "awaiting raw frames",
                "diagnostic": not muted,
            },
        },
        "wake": {"loaded": True, "running": True, "verification_ready": True},
        "stt": {"loaded": True},
    }


def test_startup_readiness_does_not_require_unmuted_aec_frames() -> None:
    muted = ready_status(muted=True)
    assert prepared_muted(muted, 320)
    assert not prepared_muted(muted, -1) and not prepared_muted(muted, 640)
    assert not active_ready(muted)
    active = ready_status(muted=False)
    assert active_ready(active) and not prepared_muted(active, 320)
    active["audio"]["aec"]["backend"] = "webrtc-aec3"
    muted["audio"]["aec"]["backend"] = "webrtc-aec3"
    assert not active_ready(active) and not prepared_muted(muted, 320)


@pytest.mark.parametrize("field", ["diagnostic", "route_problem", "driver_aec", "state"])
def test_active_readiness_rejects_unverified_route(field: str) -> None:
    status = ready_status(muted=False)
    status["audio"]["aec"][field] = None
    assert not active_ready(status)
