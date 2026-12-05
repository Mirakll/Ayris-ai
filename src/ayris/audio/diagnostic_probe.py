"""Bounded, explicitly started phases for the isolated voice diagnostic harness."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol

from ayris.audio.aec_webrtc import BACKEND

AudioRpc = Callable[[str, dict[str, Any]], dict[str, Any]]
ProbeLog = Callable[[str, dict[str, Any]], None]

EXPECTED_REPLIES = {
    "near-one": "Первая команда принята.",
    "near-two": "Вторая команда принята. Теперь скажите проверка три без имени.",
    "followup": "Третья команда принята.",
    "double-one": "Апельсин.",
    "double-two": "Карандаш.",
    "double-three": "Самолёт.",
}
START_PHASES = (set(EXPECTED_REPLIES) - {"followup"}) | {"echo-prepare"}


class ProbeTimer(Protocol):
    """An independently scheduled timeout, replaceable by a deterministic test."""

    def start(self) -> None: ...

    def cancel(self) -> None: ...


def _timer(seconds: float, callback: Callable[[], None]) -> ProbeTimer:
    timer = threading.Timer(seconds, callback)
    timer.daemon = True
    return timer


def _normalized(value: str) -> str:
    return " ".join(re.sub(r"[^\w ]", " ", value.casefold().replace("ё", "е")).split())


def prepared_muted(status: Mapping[str, Any], previous_frames: int) -> bool:
    """Prepared native code is distinct from an active, unmuted AEC route."""
    capture = status.get("audio", {})
    wake = status.get("wake", {})
    aec = capture.get("aec", {})
    return bool(
        capture.get("running") is True
        and capture.get("muted") is True
        and capture.get("recording") is False
        and capture.get("frames", 0) > max(previous_frames, 0)
        and previous_frames >= 0
        and wake.get("loaded") is True
        and wake.get("running") is True
        and wake.get("verification_ready") is True
        and status.get("stt", {}).get("loaded") is True
        and aec.get("backend") == BACKEND
        and aec.get("state") in {"awaiting_reference", "active"}
        and aec.get("driver_aec") == "off"
        and aec.get("diagnostic") is False
        and not capture.get("dropped_blocks")
        and not capture.get("overflows")
    )


def active_ready(status: Mapping[str, Any]) -> bool:
    """Active readiness requires current, verified RAW routes after unmuting."""
    capture = status.get("audio", {})
    aec = capture.get("aec", {})
    wake = status.get("wake", {})
    return bool(
        capture.get("running") is True
        and capture.get("muted") is False
        and capture.get("recording") is True
        and aec.get("backend") == BACKEND
        and aec.get("driver_aec") == "off"
        and aec.get("state") == "active"
        and aec.get("route_problem") == ""
        and aec.get("diagnostic") is True
        and wake.get("loaded") is True
        and wake.get("running") is True
        and wake.get("verification_ready") is True
        and status.get("stt", {}).get("loaded") is True
        and not capture.get("dropped_blocks")
        and not capture.get("overflows")
    )


class BoundedProbeSession:
    """Keep all phase PCM while refusing listening in idle and paused states.

    This class has no device or model dependencies. The caller supplies the
    isolated worker RPC and its existing pipeline cancellation path.
    """

    def __init__(
        self,
        run: Path,
        token: str,
        rpc: AudioRpc,
        cancel_output: Callable[[str], None],
        log: ProbeLog,
        *,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        timer_factory: Callable[[float, Callable[[], None]], ProbeTimer] = _timer,
    ) -> None:
        self.run = run.resolve()
        self.token = token
        self.rpc = rpc
        self.cancel_output = cancel_output
        self.log = log
        self.clock_ns = clock_ns
        self._timer_factory = timer_factory
        self._timer: ProbeTimer | None = None
        self._lock = threading.RLock()
        self._operations = threading.RLock()
        self._cleanup_done = threading.Event()
        self._cleanup_done.set()
        self.phase = "idle"
        self.deadline_ns: int | None = None
        self.recording_path: Path | None = None
        self.closed = False
        self.failed = False
        self._tts_request = ""
        self._used_phases: set[str] = set()
        self._epoch = 0
        self._quiescent = False
        self._ending = False
        self._starting = False
        self._completion_pending = False

    def begin(
        self,
        phase: str,
        name: str,
        seconds: float,
        *,
        present: bool,
        issued_at_ns: int,
    ) -> dict[str, Any]:
        with self._operations:
            with self._lock:
                now = self.clock_ns()
                if (
                    present is not True
                    or type(issued_at_ns) is not int
                    or not 0 <= now - issued_at_ns <= 10_000_000_000
                ):
                    raise ValueError("Нужно свежее подтверждение присутствия перед началом фазы")
                if (
                    self.closed
                    or self.failed
                    or self._ending
                    or self.deadline_ns is not None
                    or self.phase not in {"idle", "paused"}
                ):
                    raise ValueError("Сначала нужно завершить текущую фазу")
                if phase not in START_PHASES or phase in self._used_phases:
                    raise ValueError(
                        "Нужна новая объявленная фаза; повторная попытка требует новой пробы"
                    )
                if (
                    type(seconds) not in (int, float)
                    or not math.isfinite(seconds)
                    or not 1 <= seconds <= 90
                ):
                    raise ValueError("Фаза должна длиться от 1 до 90 секунд")
                destination = (self.run / name).resolve()
                if (
                    self.run not in destination.parents
                    or destination.suffix != ".wav"
                    or destination.exists()
                ):
                    raise ValueError("Нужен новый WAV внутри текущей пробы")
                self.phase = phase
                self._used_phases.add(phase)
                self._tts_request = ""
                self._completion_pending = False
                self._epoch += 1
                epoch = self._epoch
                self._quiescent = False
                self._cleanup_done.clear()
                self._starting = True
                deadline = now + round(seconds * 1_000_000_000)
                self.deadline_ns = deadline
                self.recording_path = destination
            try:
                # No unmuted sample may precede the WAV. Preparation consumes
                # the same budget as listening; follow-up never renews it.
                timer = self._timer_factory(seconds, lambda: self._timeout(epoch))
                with self._lock:
                    self._timer = timer
                timer.start()
                self._remaining(epoch)
                muted = self.rpc("mute", {"muted": True})
                if muted.get("muted") is not True:
                    raise RuntimeError("Выключение микрофона не подтверждено")
                self._remaining(epoch)
                record_before = self.clock_ns()
                recorded = self.rpc(
                    "record", {"enabled": True, "path": str(destination), "pre_roll_ms": 0}
                )
                record_after = self.clock_ns()
                if recorded.get("recording") is not True:
                    raise RuntimeError("Запись фазы не открылась")
                remaining = self._remaining(epoch)
                if remaining < 1:
                    raise RuntimeError("Фаза истекла во время подготовки")
                probe = self.rpc("acoustic_probe", {"token": self.token, "seconds": remaining})
                if (
                    probe.get("diagnostic") is not True
                    or probe.get("physical_acceptance") is not False
                ):
                    raise RuntimeError("Диагностический допуск не подтверждён")
                self._remaining(epoch)
                unmuted = self.rpc("mute", {"muted": False})
                if unmuted.get("muted") is not False:
                    raise RuntimeError("Микрофон остался выключен")
                self._remaining(epoch)
                with self._lock:
                    self._starting = False
            except BaseException:
                self.failed = True
                # Preserve the original startup error after attempting every
                # cleanup; cleanup failures are reported separately.
                with suppress(Exception):
                    self.finish("phase-start-error", terminal=True)
                raise
        # Logging and output operations cannot hold the gate lock: the timer
        # must still mute when a consumer or the main event loop blocks.
        try:
            self.log(
                "probe_started",
                {
                    "phase": phase,
                    "before_ns": now,
                    "deadline_ns": deadline,
                    "seconds": seconds,
                    "path": str(destination),
                    "result": probe,
                    "record_timing": {
                        "before_ns": record_before,
                        "after_ns": record_after,
                        "result": recorded,
                        "path": str(destination),
                        "lease_epoch": epoch,
                    },
                },
            )
        except Exception:
            self.failed = True
            with suppress(Exception):
                self.finish("phase-log-error", terminal=True)
            raise
        return recorded

    def _remaining(self, epoch: int) -> float:
        with self._lock:
            if epoch != self._epoch or self.deadline_ns is None or self.closed or self._ending:
                raise RuntimeError("Фаза уже завершена")
            remaining = (self.deadline_ns - self.clock_ns()) / 1_000_000_000
            if remaining <= 0:
                raise RuntimeError("Время фазы истекло")
            return remaining

    def _timeout(self, epoch: int) -> None:
        with self._lock:
            if epoch != self._epoch or self.deadline_ns is None or self.closed:
                return
        try:
            self.finish("phase-timeout", terminal=True, _epoch=epoch)
        except Exception:
            # The gate is already closed and every cleanup has been attempted.
            return

    @property
    def active_epoch(self) -> int | None:
        """Identify the current lease for queued status, output and cleanup."""
        with self._lock:
            if (
                self.closed
                or self._ending
                or self.deadline_ns is None
                or self.clock_ns() >= self.deadline_ns
            ):
                return None
            return self._epoch

    def output_allowed(self, epoch: int | None) -> bool:
        """Recheck the phase at actual pipeline start, not executor submission."""
        with self._lock:
            return bool(
                epoch is not None
                and self.active_epoch == epoch
                and not self._starting
                and not self._completion_pending
                and self.phase in {"double-one", "double-two", "double-three", "echo-only"}
            )

    def observe(self, kind: str, data: Mapping[str, Any]) -> str | None:
        """Advance follow-up only after a complete reply for the current request."""
        with self._lock:
            if (
                self._starting
                or self._completion_pending
                or self.deadline_ns is None
                or self.closed
                or self.clock_ns() >= self.deadline_ns
            ):
                return None
            expected = EXPECTED_REPLIES.get(self.phase)
            if kind == "TtsStarted":
                request = data.get("request_id")
                text = data.get("text")
                if (
                    not self._tts_request
                    and isinstance(request, str)
                    and request
                    and expected is not None
                    and isinstance(text, str)
                    and _normalized(text) == _normalized(expected)
                ):
                    self._tts_request = request
                return None
            fragments = data.get("spoken_fragments")
            text = data.get("text")
            if (
                kind != "TtsFinished"
                or expected is None
                or not self._tts_request
                or data.get("request_id") != self._tts_request
                or data.get("reason") != "completed"
                or data.get("playback_tail_unknown") is not False
                or not isinstance(text, str)
                or not isinstance(fragments, list | tuple)
                or not all(isinstance(fragment, str) for fragment in fragments)
                or _normalized(text) != _normalized(expected)
                or _normalized(" ".join(fragments)) != _normalized(expected)
            ):
                return None
            self._tts_request = ""
            if self.phase == "near-two":
                self.phase = "followup"
                step = "followup"
                transition = self._transition_locked(automatic=True)
            else:
                self._completion_pending = True
                step = "pause"
        if step == "followup":
            self._log_transition(transition)
        return step

    def _transition_locked(self, *, automatic: bool) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "automatic": automatic,
            "lease_epoch": self._epoch,
            "deadline_ns": self.deadline_ns,
            "path": str(self.recording_path) if self.recording_path else None,
            "transition_ns": self.clock_ns(),
        }

    def _log_transition(self, transition: dict[str, Any]) -> None:
        try:
            self.log("phase_transition", transition)
        except Exception:
            self.failed = True
            with suppress(Exception):
                self.finish("phase-log-error", terminal=True)
            raise

    def echo_started(self) -> None:
        with self._lock:
            if (
                self.phase != "echo-prepare"
                or self.deadline_ns is None
                or self.clock_ns() >= self.deadline_ns
            ):
                raise ValueError("Сначала нужна согласованная ограниченная подготовка echo-only")
            self.phase = "echo-only"
            transition = self._transition_locked(automatic=False)
        self._log_transition(transition)

    def finish(self, reason: str, *, terminal: bool = False, _epoch: int | None = None) -> None:
        """Close the listening gate first, including every exceptional exit."""
        with self._lock:
            if _epoch is not None and _epoch != self._epoch:
                return
            if self._ending or self._quiescent:
                if terminal:
                    self.closed = True
                    self.phase = "finished"
                return
            self._ending = True
            self._cleanup_done.clear()
            source_phase = self.phase
            lease_epoch = self._epoch
            self._epoch += 1
            timer, self._timer = self._timer, None
            deadline, self.deadline_ns = self.deadline_ns, None
            path, self.recording_path = self.recording_path, None
            self._tts_request = ""
            self._completion_pending = False
            self.closed |= terminal
            self.phase = "finishing"
        errors: list[str] = []
        results: dict[str, Any] = {}
        record_timing: dict[str, Any] | None = None
        with self._operations:
            try:
                # Mute before cancellation or WAV closure, even when the main
                # event loop is waiting on STT, status or a TTS operation.
                try:
                    muted = self.rpc("mute", {"muted": True})
                    if muted.get("muted") is not True:
                        raise RuntimeError("Выключение микрофона не подтверждено")
                    results["mute"] = muted
                except Exception as exc:
                    errors.append(f"mute: {exc}")
                    try:
                        stopped = self.rpc("stop", {})
                        if stopped.get("running") is not False:
                            raise RuntimeError("Остановка захвата не подтверждена")
                        results["stop"] = stopped
                    except Exception as stop_exc:
                        errors.append(f"stop: {stop_exc}")
                if timer is not None:
                    try:
                        timer.cancel()
                    except Exception as exc:
                        errors.append(f"timer: {exc}")
                try:
                    self.cancel_output(reason)
                except Exception as exc:
                    errors.append(f"cancel: {exc}")
                for method, params, field in (
                    ("record", {"enabled": False}, "recording"),
                    ("acoustic_probe", {"stop": True}, "diagnostic"),
                ):
                    try:
                        before = self.clock_ns()
                        result = self.rpc(method, params)
                        after = self.clock_ns()
                        if method == "record":
                            record_timing = {
                                "before_ns": before,
                                "after_ns": after,
                                "result": result,
                                "path": str(path) if path else None,
                                "lease_epoch": lease_epoch,
                            }
                        if result.get(field) is not False:
                            raise RuntimeError("Закрытие не подтверждено")
                        results[method] = result
                    except Exception as exc:
                        errors.append(f"{method}: {exc}")
            finally:
                with self._lock:
                    self.failed |= bool(errors)
                    self.closed |= terminal or self.failed
                    self.phase = "finished" if self.closed else "paused"
        try:
            self.log(
                "probe_closed",
                {
                    "reason": reason,
                    "phase": self.phase,
                    "source_phase": source_phase,
                    "errors": errors,
                    "results": results,
                    "deadline_ns": deadline,
                    "path": str(path) if path else None,
                    "record_timing": record_timing,
                },
            )
        except Exception as exc:
            errors.append(f"log: {exc}")
            with self._lock:
                self.failed = self.closed = True
                self.phase = "finished"
        finally:
            with self._lock:
                self._quiescent = True
                self._starting = False
                self._ending = False
                self._cleanup_done.set()
        if errors:
            raise RuntimeError("; ".join(errors))

    def wait_quiescent(self, seconds: float) -> bool:
        """Wait for cleanup already in progress, including a timer-owned exit."""
        return self._cleanup_done.wait(seconds)

    def expire(self) -> bool:
        with self._lock:
            if self.deadline_ns is None or self.clock_ns() < self.deadline_ns:
                return False
            epoch = self._epoch
        self.finish("phase-timeout", terminal=True, _epoch=epoch)
        return True
