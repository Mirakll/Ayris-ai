"""What happened during one pass, with a stopwatch on every stage.

Section 15 of the spec asks for one line per request in the form
``STT raw → NLU intent → Action → Result`` with the duration of each stage in
milliseconds. That line is not the whole story though: DevTools wants the same
data structured, and the ``history`` table wants a row. All three come from the
same object, filled in as the pass proceeds — writing the log line separately
from the history row is how the two drift apart.

:class:`PipelineTrace` is therefore mutable, which is unusual for this codebase.
It is owned by one session. Numeric marks are protected by a lock, since late
macro/TTS work can finish after the pipeline. DevTools retains a bounded set
of live traces for measurements, alongside the historical TraceRecord ring.

Timing goes through an injectable ``clock`` (``time.perf_counter`` by default) so
a test can assert on exact millisecond figures instead of on «greater than
zero», which is the only assertion a real clock allows.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from math import isfinite
from threading import RLock
from time import perf_counter, perf_counter_ns
from typing import Any, Final
from weakref import WeakValueDictionary

from ayris.core.models import ExecutionResult, HistoryEntry, JsonObject, utc_now
from ayris.core.request_scope import RequestLifetime, RequestScope, bind_lifetime

__all__ = [
    "STAGE_LABELS",
    "PipelineTrace",
    "Stage",
    "StageTiming",
    "TimingMark",
    "TraceRecord",
    "current_segment_id",
    "current_trace",
    "find_trace",
    "timing_span",
]

_CURRENT: ContextVar[PipelineTrace | None] = ContextVar("pipeline_trace", default=None)
_SEGMENT: ContextVar[int] = ContextVar("pipeline_segment", default=0)
_LIVE: WeakValueDictionary[str, PipelineTrace] = WeakValueDictionary()
_LIVE_LOCK = RLock()
_SPANS: Final = frozenset(
    {
        "stt",
        "llm",
        "action",
        "action_dispatch",
        "route",
        "tts",
        "model_load",
        "stt_inference",
        "provider_attempt",
        "macro",
        "tts_attempt",
        "tts_model_load",
        "tts_synthesis",
    }
)
_MARKS: Final = frozenset(
    {
        "request_started",
        "request_finished",
        "wake",
        "speech_started",
        "speech_ended",
        "audio_submitted",
        "endpoint_silence",
        "text_ready",
        "first_model_text",
        "rpc_submitted",
        "worker_started",
        "worker_finished",
        "rpc_received",
        "tts_enqueued",
        "tts_dequeued",
        "first_pcm",
        "first_audio_submitted",
        "first_sound_observed",
        "playback_finished",
        "route_selected",
        "rpc_failed",
        "model_response",
        "macro_enqueued",
        "macro_dequeued",
        "action_enqueued",
        "action_dequeued",
        "action_result",
        "effect_observed",
        "music_command_detected",
        "macro_result",
        "command_audio_selected",
    }
) | frozenset(f"{name}_{edge}" for name in _SPANS for edge in ("start", "end"))
_LANES: Final = frozenset({"", "audio", "stt", "llm", "tts", "action"})


@dataclass(frozen=True, slots=True)
class TimingMark:
    """Монотонная отметка без текста, путей и параметров команды.

    ``at_ns`` — perf_counter_ns одной загрузки ОС; аудиосекунды детектора
    сюда не попадают. ``attempt`` различает повторы, ``rpc_id`` и generation
    — обращения к конкретному процессу. Физический звук отмечает только
    внешний наблюдатель; запись PCM в драйвер имеет отдельное имя.
    """

    name: str
    at_ns: int
    attempt: int = 0
    lane: str = ""
    rpc_id: int = 0
    generation: int = 0
    segment_id: int = 0
    sample_position: int = 0
    value_ms: float | None = None
    ok: bool | None = None
    streaming: bool | None = None
    link_id: str = ""

    @classmethod
    def from_json(cls, point: Mapping[str, Any]) -> TimingMark:
        """Строгая граница импорта: никаких строк вместо чисел или личных полей."""
        if (
            not isinstance(point.get("name"), str)
            or not isinstance(point.get("lane", ""), str)
            or point["name"] not in _MARKS
            or point.get("lane", "") not in _LANES
        ):
            raise ValueError("unknown measurement mark or lane")
        for name in ("at_ns", "attempt", "rpc_id", "generation", "segment_id", "sample_position"):
            value = point.get(name, None if name == "at_ns" else 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid measurement {name}")
        value = point.get("value_ms")
        if value is not None and (
            type(value) not in (int, float) or not isfinite(value) or value < 0
        ):
            raise ValueError("invalid measurement value_ms")
        for name in ("ok", "streaming"):
            if point.get(name) is not None and type(point[name]) is not bool:
                raise ValueError(f"invalid measurement {name}")
        link = point.get("link_id", "")
        if (
            not isinstance(link, str)
            or len(link) > 64
            or any(c not in "0123456789abcdef" for c in link)
        ):
            raise ValueError("link_id must be opaque")
        return cls(**{k: v for k, v in point.items() if k in cls.__dataclass_fields__})

    def as_json(self) -> JsonObject:
        return {
            "name": self.name,
            "at_ns": self.at_ns,
            "attempt": self.attempt,
            "lane": self.lane,
            "rpc_id": self.rpc_id,
            "generation": self.generation,
            "segment_id": self.segment_id,
            "sample_position": self.sample_position,
            "value_ms": self.value_ms,
            "ok": self.ok,
            "streaming": self.streaming,
            "link_id": self.link_id,
        }


def current_trace() -> PipelineTrace | None:
    """Только текущий запрос; ContextVar не смешивает параллельные сессии."""
    return _CURRENT.get()


def current_segment_id() -> int:
    """Сегмент принятого аудио, в том числе у повторной попытки STT."""
    return _SEGMENT.get()


def find_trace(request_id: str) -> PipelineTrace | None:
    """Связать отложенный макрос с запросом; индекс не удерживает трассы в памяти."""
    with _LIVE_LOCK:
        return _LIVE.get(request_id)


def _opaque(value: str) -> str:
    if not value or (len(value) <= 64 and all(c in "0123456789abcdef" for c in value)):
        return value
    return sha256(value.encode("utf-8")).hexdigest()[:32]


@contextmanager
def timing_span(name: str) -> Iterator[None]:
    """Замерить существующий вызов, если его владелец установил trace."""
    trace = current_trace()
    if trace is None:
        yield
    else:
        with trace.span(name):
            yield


class Stage(StrEnum):
    """A timed step of one pass.

    Not the same list as :class:`~ayris.core.pipeline_states.PipelineState`: a
    state is where the pipeline *is*, a stage is what it *spent time on*.
    ``UNDERSTANDING`` covers both the matcher and the model, and the trace has to
    keep those apart — a hybrid pass that fell through to the LLM should show
    where the two seconds went.
    """

    RECORD = "record"
    STT = "stt"
    NLU = "nlu"
    LLM = "llm"
    ACTION = "action"
    TTS = "tts"

    @property
    def label(self) -> str:
        """Russian name for DevTools."""
        return STAGE_LABELS[self]


STAGE_LABELS: Final[Mapping[Stage, str]] = {
    Stage.RECORD: "запись",
    Stage.STT: "распознавание",
    Stage.NLU: "разбор",
    Stage.LLM: "модель",
    Stage.ACTION: "действие",
    Stage.TTS: "озвучка",
}

#: What goes in the log line where a stage produced nothing to show.
_EMPTY: Final = "—"


@dataclass(frozen=True, slots=True)
class StageTiming:
    """How long one stage took and whether it got where it was going."""

    stage: Stage
    duration_ms: int
    ok: bool = True
    detail: str = ""

    def describe(self) -> str:
        """``распознавание 240 мс``, with a marker when the stage failed."""
        mark = "" if self.ok else " ✗"
        return f"{self.stage.label} {self.duration_ms} мс{mark}"

    def as_json(self) -> JsonObject:
        return {
            "stage": self.stage.value,
            "duration_ms": self.duration_ms,
            "ok": self.ok,
            "detail": self.detail,
        }


@dataclass(slots=True, weakref_slot=True)
class PipelineTrace:
    """Everything one pass through the pipeline produced.

    Args:
        session_id: The identifier every event of this pass carries.
        source: How the pass started — a wake phrase, ``ptt``, ``text``.
        clock: Monotonic seconds. Injected so timeout and timing tests are exact.

    Fields are filled in by the pipeline as each stage completes; anything a pass
    never reached keeps its empty default, which is what makes a half-finished
    trace still loggable.
    """

    session_id: str
    source: str = ""
    clock: Callable[[], float] = perf_counter
    stt_raw: str = ""
    stt_engine: str = ""
    stt_confidence: float = 0.0
    mode: str = ""
    intent: str = ""
    command_id: int | None = None
    match_source: str = ""
    match_score: float = 0.0
    slots: JsonObject = field(default_factory=dict)
    action: str = ""
    action_result: str = ""
    action_outcome: ExecutionResult | None = None
    action_steps: list[JsonObject] = field(default_factory=list)
    answer: str = ""
    response_interrupted: bool = False
    response_interruption_reason: str = ""
    spoken_fragments: tuple[str, ...] = ()
    playback_tail_unknown: bool = False
    speech_failed: bool = False
    history_id: int | None = None
    outcome: ExecutionResult = ExecutionResult.OK
    error: str = ""
    user_message: str = ""
    stages: list[StageTiming] = field(default_factory=list)
    started_at: float = 0.0
    finished_at: float = 0.0
    # Separate clock: diagnostic marks must not advance deterministic stage clocks.
    mark_clock: Callable[[], int] = perf_counter_ns
    timing_enabled: bool = True
    marks: list[TimingMark] = field(default_factory=list)
    _mark_lock: RLock = field(default_factory=RLock, repr=False)
    _attempts: dict[str, int] = field(default_factory=dict, repr=False)
    dropped_marks: int = 0
    request_generation: int = 0
    lifetime: RequestLifetime = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.lifetime = RequestLifetime(RequestScope(self.session_id, self.request_generation))
        if self.started_at == 0.0:
            self.started_at = self.clock()
        self.mark("request_started")
        if self.session_id:
            with _LIVE_LOCK:
                _LIVE[self.session_id] = self

    @contextmanager
    def bound(self) -> Iterator[None]:
        """Передать корреляцию синхронным зависимостям, восстановить при выходе."""
        token = _CURRENT.set(self)
        try:
            with bind_lifetime(self.lifetime):
                yield
        finally:
            _CURRENT.reset(token)

    @contextmanager
    def segment(self, segment_id: int) -> Iterator[None]:
        token = _SEGMENT.set(segment_id)
        try:
            yield
        finally:
            _SEGMENT.reset(token)

    def mark(
        self,
        name: str,
        *,
        at_ns: int = 0,
        attempt: int = 0,
        lane: str = "",
        rpc_id: int = 0,
        generation: int = 0,
        segment_id: int = 0,
        sample_position: int = 0,
        value_ms: float | None = None,
        ok: bool | None = None,
        streaming: bool | None = None,
        link_id: str = "",
    ) -> None:
        """Дешёвая запись в память. Максимум 512 отметок на запрос; без I/O."""
        if not self.timing_enabled:
            return
        if name not in _MARKS or lane not in _LANES:
            raise ValueError("unknown measurement mark or lane")
        point = TimingMark(
            name=name,
            at_ns=at_ns or self.mark_clock(),
            attempt=attempt,
            lane=lane,
            rpc_id=rpc_id,
            generation=generation,
            segment_id=segment_id or current_segment_id(),
            sample_position=sample_position,
            value_ms=value_ms,
            ok=ok,
            streaming=streaming,
            link_id=_opaque(link_id),
        )
        with self._mark_lock:
            if (
                at_ns
                and segment_id
                and any(
                    p.name == name
                    and p.at_ns == at_ns
                    and p.segment_id == segment_id
                    and p.lane == lane
                    for p in self.marks
                )
            ):
                return
            if len(self.marks) < 512:
                self.marks.append(point)
            else:
                self.dropped_marks += 1

    @contextmanager
    def span(
        self, name: str, *, attempt: int = 0, lane: str = "", link_id: str = ""
    ) -> Iterator[int]:
        """Пара начало/конец и отдельный номер каждой попытки, включая ошибки."""
        if name not in _SPANS:
            raise ValueError("unknown measurement span")
        if not self.timing_enabled:
            yield 0
            return
        attempt = attempt or self.next_attempt(name)
        self.mark(f"{name}_start", attempt=attempt, lane=lane, link_id=link_id)
        ok = False
        try:
            yield attempt
            ok = True
        finally:
            self.mark(f"{name}_end", attempt=attempt, lane=lane, link_id=link_id, ok=ok)

    def next_attempt(self, name: str) -> int:
        """Номер вызова, в том числе когда очередь и действие в разных потоках."""
        with self._mark_lock:
            attempt = self._attempts.get(name, 0) + 1
            self._attempts[name] = attempt
            return attempt

    def merge_worker(
        self,
        points: Sequence[TimingMark],
        *,
        lane: str,
        rpc_id: int,
        generation: int,
        segment_id: int = 0,
    ) -> None:
        """Объединить только ответ ожидаемого RPC; поздние ответы manager отбрасывает."""
        for point in points:
            if point.name in {"request_started", "request_finished"}:
                continue
            self.mark(
                point.name,
                at_ns=point.at_ns,
                attempt=point.attempt,
                lane=lane,
                rpc_id=rpc_id,
                generation=generation,
                segment_id=segment_id or point.segment_id,
                sample_position=point.sample_position,
                value_ms=point.value_ms,
                ok=point.ok,
                streaming=point.streaming,
                link_id=point.link_id,
            )

    def measurement(self) -> JsonObject:
        """Безопасный экспорт baseline: ни STT raw, ни ответа, ни slots."""
        with self._mark_lock:
            return {
                "schema": 1,
                "request_id": _opaque(self.session_id),
                "clock": "perf_counter_ns",
                "outcome": self.outcome.value,
                "marks": [point.as_json() for point in self.marks],
                "dropped_marks": self.dropped_marks,
            }

    # ------------------------------------------------------------------
    # timing
    # ------------------------------------------------------------------

    @contextmanager
    def stage(self, stage: Stage) -> Iterator[None]:
        """Time the block and record it, whether it returns or raises.

        A stage that raises is recorded with ``ok=False`` before the exception
        continues upwards, so the trace of a failed pass still shows how long the
        failing stage took. That is the number that tells a timeout apart from a
        refusal.
        """
        started = self.clock()
        name = {Stage.NLU: "route", Stage.ACTION: "action_dispatch"}.get(stage, stage.value)
        ok = True
        try:
            if name in _SPANS:
                with self.span(name):
                    yield
            else:
                yield
        except BaseException:
            ok = False
            raise
        finally:
            self.record(stage, self._elapsed_ms(started), ok=ok)

    def record(self, stage: Stage, duration_ms: int, *, ok: bool = True, detail: str = "") -> None:
        """Add a timing measured elsewhere — a worker reports its own ms."""
        self.stages.append(StageTiming(stage=stage, duration_ms=duration_ms, ok=ok, detail=detail))

    def finish(self) -> None:
        """Stop the total stopwatch. Idempotent, so a cancel path may repeat it."""
        if self.finished_at == 0.0:
            self.finished_at = self.clock()
            self.mark("request_finished")

    @property
    def total_ms(self) -> int:
        """Wall time of the whole pass, still counting while it runs."""
        end = self.finished_at if self.finished_at > 0.0 else self.clock()
        return max(0, round((end - self.started_at) * 1000))

    def duration_of(self, stage: Stage) -> int:
        """Total ms spent in ``stage``, ``0`` when the pass never reached it."""
        return sum(timing.duration_ms for timing in self.stages if timing.stage is stage)

    def _elapsed_ms(self, started: float) -> int:
        return max(0, round((self.clock() - started) * 1000))

    # ------------------------------------------------------------------
    # output
    # ------------------------------------------------------------------

    def log_line(self) -> str:
        """The section 15 line: ``STT raw → NLU intent → Action → Result``."""
        stages = " | ".join(timing.describe() for timing in self.stages)
        parts = [
            f"[{self.session_id}]",
            f"STT raw: {self.stt_raw or _EMPTY}",
            "→",
            f"NLU intent: {self.intent or _EMPTY}",
            "→",
            f"Action: {self.action or _EMPTY}",
            "→",
            f"Result: {self.outcome.value}",
        ]
        line = " ".join(parts)
        if self.error:
            line = f"{line} ({self.error})"
        return f"{line} — {self.total_ms} мс" + (f" [{stages}]" if stages else "")

    def as_json(self) -> JsonObject:
        """Structured form for the DevTools pipeline tab."""
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "source": self.source,
            "mode": self.mode,
            "stt_raw": self.stt_raw,
            "stt_engine": self.stt_engine,
            "stt_confidence": round(self.stt_confidence, 3),
            "intent": self.intent,
            "command_id": self.command_id,
            "match_source": self.match_source,
            "match_score": round(self.match_score, 3),
            "slots": dict(self.slots),
            "action": self.action,
            "action_result": self.action_result,
            "answer": self.answer,
            "outcome": self.outcome.value,
            "error": self.error,
            "user_message": self.user_message,
            "total_ms": self.total_ms,
            "stages": [timing.as_json() for timing in self.stages],
            "measurement": self.measurement(),
            **self.response_params(),
        }
        return payload

    def response_params(self) -> JsonObject:
        """Факты о выводе отдельно от результата выполненного действия."""
        params: JsonObject = {
            "dialogue_outcome": self.outcome.value,
            "response_interrupted": self.response_interrupted,
            "response_interruption_reason": self.response_interruption_reason,
            "spoken_fragments": list(self.spoken_fragments),
            "playback_tail_unknown": self.playback_tail_unknown,
            "speech_failed": self.speech_failed,
        }
        if self.action_outcome is not None:
            params["action_outcome"] = self.action_outcome.value
            params["action_result"] = self.action_result
        if self.action_steps:
            params["action_steps"] = [dict(step) for step in self.action_steps]
        return params

    def to_history(self) -> HistoryEntry:
        """The ``history`` row for this pass.

        ``params`` carries the slots plus the few facts that make a row readable
        on its own — the mode it ran in, the answer that was spoken — because the
        table has no column for them and a history entry that cannot explain
        itself is not worth keeping.
        """
        params: JsonObject = dict(self.slots)
        params["session_id"] = self.session_id
        params.update(self.response_params())
        if self.source:
            params["source"] = self.source
        if self.mode:
            params["mode"] = self.mode
        if self.answer:
            params["answer"] = self.answer
        if self.match_source:
            params["match_source"] = self.match_source
        timings = {timing.stage.value: self.duration_of(timing.stage) for timing in self.stages}
        if timings:
            params["stages_ms"] = timings
        return HistoryEntry(
            ts=utc_now(),
            stt_raw=self.stt_raw,
            matched_command_id=self.command_id,
            intent=self.intent,
            params=params,
            result=(
                self.action_outcome
                if self.response_interrupted and self.action_outcome is not None
                else self.outcome
            ),
            error=self.error,
            duration_ms=self.total_ms,
        )

    def freeze(self) -> TraceRecord:
        """Immutable snapshot, safe to keep after the session ended."""
        return TraceRecord(
            session_id=self.session_id,
            source=self.source,
            mode=self.mode,
            stt_raw=self.stt_raw,
            intent=self.intent,
            command_id=self.command_id,
            action=self.action,
            answer=self.answer,
            outcome=self.outcome,
            error=self.error,
            user_message=self.user_message,
            total_ms=self.total_ms,
            stages=tuple(self.stages),
            payload=self.as_json(),
        )


@dataclass(frozen=True, slots=True)
class TraceRecord:
    """A finished :class:`PipelineTrace`. What DevTools keeps in its ring buffer."""

    session_id: str
    source: str = ""
    mode: str = ""
    stt_raw: str = ""
    intent: str = ""
    command_id: int | None = None
    action: str = ""
    answer: str = ""
    outcome: ExecutionResult = ExecutionResult.OK
    error: str = ""
    user_message: str = ""
    total_ms: int = 0
    stages: Sequence[StageTiming] = ()
    payload: JsonObject = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether the pass did what the user asked."""
        return self.outcome is ExecutionResult.OK

    def duration_of(self, stage: Stage) -> int:
        """Total ms spent in ``stage``."""
        return sum(timing.duration_ms for timing in self.stages if timing.stage is stage)
