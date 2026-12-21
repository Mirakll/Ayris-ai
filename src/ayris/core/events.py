"""Typed event bus and the event vocabulary of Ayris.

Architecture invariant 3: subsystems talk through events instead of importing
each other. Every event is a frozen dataclass, so a handler gets attribute
access and mypy checks the payload at both ends.

Delivery has one rule: **handlers run on the UI thread.** Audio levels arrive
from a worker reader thread, transcripts from a ``QThread``, timers from a
scheduler thread, and nearly every one of them ends up touching the overlay or
the tray. :meth:`EventBus.publish` is therefore safe to call from any thread: an
event published from the UI thread is delivered inline, an event published from
anywhere else is queued and handed over by the wake-up installed with
:meth:`EventBus.set_wakeup`.

This module does not import Qt — ``ayris.core`` has to stay importable inside
worker processes, which have no Qt event loop. The composition root installs a
wake-up that emits a Qt signal over a queued connection whose slot calls
:meth:`EventBus.drain`; a worker installs nothing and drains the queue in its
own loop.

Publishing is re-entrant. A handler that publishes another event does not
recurse: the nested event joins the queue and is delivered by the loop already
running, so ordering stays FIFO and the stack stays flat.

Subscriptions to bound methods are held weakly, so a closed window stops
receiving events even when it forgot to unsubscribe. Anything else — a module
level function, a lambda, a closure — is held strongly and has to be released
through the callable :meth:`EventBus.subscribe` returns, because a weak
reference to it would die immediately. Subscribing to a base class works: a
handler registered for :class:`Event` sees every event, which is what the
DevTools log view and the pipeline tracer use.
"""

from __future__ import annotations

import threading
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from types import MethodType
from typing import TYPE_CHECKING, Any, Final, TypeVar

from ayris.core.config import ConfigChanged as SettingsDiff
from ayris.core.models import ExecutionResult, JsonObject, utc_now
from ayris.core.request_scope import RequestScope, current_scope
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from datetime import datetime

    # Imported for annotations only: ayris.core.state publishes onto the bus, so
    # a runtime import here would close a cycle. ``from __future__ import
    # annotations`` keeps these names unevaluated, and no dataclass field needs
    # the real class at runtime.
    from ayris.core.paths import ModelKind
    from ayris.core.pipeline_states import PipelineState
    from ayris.core.state import AssistantState, MicMode

__all__ = [
    "COMMANDS_CHANGE_DELETED",
    "COMMANDS_CHANGE_RELOADED",
    "COMMANDS_CHANGE_SAVED",
    "DRAIN_BATCH",
    "TTS_REASON_CANCELLED",
    "TTS_REASON_COMPLETED",
    "TTS_REASON_ERROR",
    "VOICE_STOP_REASON",
    "ActionFailed",
    "ActionFinished",
    "ActionStarted",
    "ActiveModelChanged",
    "AgentStepFinished",
    "AgentStepStarted",
    "AgentTurnFinished",
    "AssistantReplied",
    "AudioInputReady",
    "AudioLevelChanged",
    "BargeInDetected",
    "CancelRequested",
    "CommandCompleted",
    "CommandReloaded",
    "CommandsChanged",
    "ConfigChanged",
    "ConfirmationWaiting",
    "DebugFinished",
    "DebugPaused",
    "DebugStepFinished",
    "Event",
    "EventBus",
    "Handler",
    "HotkeyTriggered",
    "IntentMatched",
    "LlmSentenceReady",
    "LlmUsageReported",
    "LogLine",
    "MacroBlockFinished",
    "MacroCancelled",
    "MacroEnded",
    "MacroFailed",
    "MacroFinished",
    "MacroSkipped",
    "MacroStarted",
    "MicModeRequested",
    "MicToggleRequested",
    "MicToggled",
    "ModeChanged",
    "ModelDownloadFailed",
    "ModelDownloadFinished",
    "ModelDownloadProgress",
    "ModelDownloadStarted",
    "ModelRemoved",
    "MusicCommandDetected",
    "NotificationRequested",
    "OnlineStatusChanged",
    "OpenCommandRequested",
    "OverlayToggleRequested",
    "OverlayVisibilityRequested",
    "PipelineRequestFinished",
    "PipelineStateChanged",
    "ProfileSwitchRequested",
    "PttPressed",
    "PttReleased",
    "RequestStopCompleted",
    "SpeechEnded",
    "SpeechStarted",
    "TimerFired",
    "TranscriptReady",
    "TtsFinished",
    "TtsStarted",
    "Unsubscribe",
    "VoiceStopDetected",
    "WakeToggleRequested",
    "WakeUp",
    "WakeWordDetected",
    "WorkerCrashed",
    "WorkerReady",
    "WorkerRestarted",
]

_log = get_logger(__name__)

#: Events delivered in one :meth:`EventBus.drain` before the loop yields, so a
#: burst of audio levels cannot starve the Qt event loop of paint events.
DRAIN_BATCH: Final = 256

#: Values :attr:`TtsFinished.reason` takes. Strings rather than an enum because
#: the same value crosses the worker pipe as JSON, and one representation on both
#: sides is worth more here than the type checking an enum would add.
TTS_REASON_COMPLETED: Final = "completed"
TTS_REASON_CANCELLED: Final = "cancelled"
TTS_REASON_ERROR: Final = "error"

#: Values :attr:`CommandsChanged.change` takes. ``SAVED`` covers a new command
#: and an edited one alike — the subscriber reloads that command either way, so
#: telling the two apart would only give it a distinction to ignore.
COMMANDS_CHANGE_SAVED: Final = "saved"
COMMANDS_CHANGE_DELETED: Final = "deleted"
#: The library as a whole moved: a profile switch, an import, an undo of a batch.
#: :attr:`CommandsChanged.command_id` is ``None`` and everything is re-read.
COMMANDS_CHANGE_RELOADED: Final = "reloaded"


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    """Base class for every event.

    ``at`` is keyword-only so subclasses can still declare positional fields
    despite the inherited default.
    """

    at: datetime = field(default_factory=utc_now)
    scope: RequestScope = field(default_factory=current_scope)

    @property
    def name(self) -> str:
        """Class name, used by the log and DevTools instead of ``repr``."""
        return type(self).__name__


# ----------------------------------------------------------------------
# audio and speech
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WakeWordDetected(Event):
    """The wake word engine matched one of the configured phrases."""

    phrase: str
    confidence: float = 0.0
    engine: str = ""
    monotonic_ns: int = 0
    sample_position: int = 0
    test: bool = False


@dataclass(frozen=True, slots=True)
class BargeInDetected(Event):
    """Проверенное обращение на пригодном AEC-сигнале во время ответа.

    Scope принадлежит прерываемому ответу. Координаты вместе с поколением
    входа адресуют сохранённую аудиоворкером новую реплику.
    """

    phrase: str
    confidence: float = 0.0
    engine: str = ""
    input_generation: int = -1
    monotonic_ns: int = 0
    sample_position: int = 0


@dataclass(frozen=True, slots=True)
class MusicCommandDetected(Event):
    """A verified playback shortcut; it never activates a conversation."""

    phrase: str
    confidence: float = 0.0
    generation: int = 0
    monotonic_ns: int = 0


@dataclass(frozen=True, slots=True)
class VoiceStopDetected(Event):
    """Проверенное отдельное «Стоп» в текущем контексте микрофона."""

    generation: int
    confidence: float


@dataclass(frozen=True, slots=True)
class AudioInputReady(Event):
    """Capture has accepted a fresh frame after applying this input context."""

    generation: int


@dataclass(frozen=True, slots=True)
class AudioLevelChanged(Event):
    """Input level for the overlay's sphere and the microphone meter.

    Published tens of times per second, so subscribers must stay cheap and the
    capture worker throttles it rather than emitting per frame.
    """

    rms: float
    peak: float = 0.0
    is_speech: bool = False
    gate_db: float | None = None
    vad_db: float | None = None


@dataclass(frozen=True, slots=True)
class SpeechStarted(Event):
    """VAD detected the start of an utterance."""

    source: str = "vad"
    monotonic_ns: int = 0
    sample_position: int = 0
    endpoint_profile: str = ""
    recording_timeout_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class SpeechEnded(Event):
    """VAD detected the end of an utterance."""

    duration_ms: int = 0
    reason: str = "silence"
    segment_id: int = 0
    monotonic_ns: int = 0
    sample_position: int = 0
    endpoint_silence_ms: int | None = None
    start_position: int | None = None
    end_position: int | None = None
    endpoint_profile: str = ""
    max_utterance_ms: int = 0
    #: Во время проверки имени уже накопилось продолжение; STT ждёт его целиком.
    handoff_pending: bool = False
    #: Часть проверенного обращения; даже короткий фрагмент сохраняет слова.
    handoff_replay: bool = False


@dataclass(frozen=True, slots=True)
class TranscriptReady(Event):
    """Recognised text. Partial results arrive with ``is_final=False``."""

    text: str
    is_final: bool = True
    confidence: float = 0.0
    engine: str = ""
    duration_ms: int = 0
    request_id: str = ""


# ----------------------------------------------------------------------
# understanding and execution
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IntentMatched(Event):
    """NLU resolved a phrase to a command.

    ``source`` says which stage matched — ``exact``, ``fuzzy``, ``regex`` or
    ``llm`` — which is what the pipeline log and the debugger display.
    """

    intent: str
    command_id: int | None = None
    confidence: float = 0.0
    source: str = "exact"
    slots: JsonObject = field(default_factory=dict)
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class CommandCompleted(Event):
    """Диспетчер закончил команду, включая отказы запуска и звуки макроса."""

    request_id: str = ""
    result: ExecutionResult = ExecutionResult.ERROR
    detail: str = ""
    error: str = ""
    executed_actions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PipelineRequestFinished(Event):
    """Фактический результат одного запроса, включая результат его действия."""

    text: str
    result: ExecutionResult
    action: str = ""
    action_result: ExecutionResult | None = None
    command_id: int | None = None
    from_text: bool = False
    executed_actions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HotkeyTriggered(Event):
    """A registered command hotkey fired; the dispatcher decides what runs."""

    command_id: int


@dataclass(frozen=True, slots=True)
class ActionStarted(Event):
    """A registered action began executing.

    ``params`` arrives already masked: the registry replaces anything the action's
    schema marks secret before publishing, because the bus is mirrored into the
    DevTools log view where a token would otherwise be readable on screen.
    """

    action: str
    command_id: int | None = None
    request_id: str = ""
    params: JsonObject = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ActionFinished(Event):
    """An action completed. ``result`` is the Russian summary for the history."""

    action: str
    result: str = ""
    duration_ms: int = 0
    request_id: str = ""
    ok: bool = True


@dataclass(frozen=True, slots=True)
class ActionFailed(Event):
    """An action raised. ``user_message`` is safe to show; ``error`` is for the log."""

    action: str
    error: str
    user_message: str = ""
    request_id: str = ""
    reason: str = ""


@dataclass(frozen=True, slots=True)
class MacroStarted(Event):
    """A command began running: the engine accepted it and gave it a thread.

    ``trigger`` is what set it going — ``voice``, ``hotkey``, ``timer``, ``call`` — and
    is wider than :class:`~ayris.core.models.TriggerType` because a run can also come
    from the editor's button or from inside another command.
    """

    run_id: str
    command: str = ""
    command_id: int | None = None
    trigger: str = ""
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class MacroBlockFinished(Event):
    """One block of a running command finished, with what it cost.

    Published per block, so the DevTools timeline can be drawn while the command is
    still running rather than only from the report it returns at the end. ``path`` is
    the reader's spelling of the position — ``actions[1].then[0]``.
    """

    run_id: str
    path: str
    block: str
    status: str = "ok"
    duration_ms: int = 0
    depth: int = 0
    message: str = ""
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class MacroEnded(Event):
    """A run is over, whichever way it ended.

    The base of the three below and an event in its own right: the history tab wants
    every finished run and subscribes here once, while the overlay only cares about
    failures and subscribes to :class:`MacroFailed`. The report with the per-block
    timings is returned by the engine, not published — it is too big for a bus that
    also carries audio levels.
    """

    run_id: str
    command: str = ""
    command_id: int | None = None
    outcome: str = ""
    duration_ms: int = 0
    steps: int = 0
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class MacroFinished(MacroEnded):
    """A command ran to its end. ``message_ru`` is the line the overlay may show."""

    message_ru: str = ""


@dataclass(frozen=True, slots=True)
class MacroFailed(MacroEnded):
    """A block failed and the policy stopped the chain, or a limit did.

    ``path`` is the block that broke, ``user_message`` is safe to show, ``error`` is
    for the log. A run that finished with a failed step under ``on_error = continue``
    is a :class:`MacroFinished`: the command did what it was asked to.
    """

    error: str = ""
    user_message: str = ""
    path: str = ""


@dataclass(frozen=True, slots=True)
class MacroCancelled(MacroEnded):
    """A run was stopped on purpose: the stop word, the hotkey, or a command with priority."""

    reason: str = ""


@dataclass(frozen=True, slots=True)
class MacroSkipped(Event):
    """A command was fired and did not run at all.

    ``reason`` is ``cooldown`` or ``disabled``. ``retry_after_ms`` is how long the
    cooldown still has to go, so the overlay can say "ещё 400 мс" instead of going
    silent on a user pressing a hotkey twice.
    """

    command: str
    command_id: int | None = None
    reason: str = "cooldown"
    retry_after_ms: int = 0
    trigger: str = ""
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class DebugPaused(Event):
    """A debugger worker stopped immediately before one block."""

    command_id: int | None
    block_path: str
    state: str = "paused"
    call_stack: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DebugStepFinished(Event):
    """A debugger completed a block and its execution record is available."""

    command_id: int | None
    block_path: str
    block: str
    duration_ms: int = 0
    status: str = "ok"


@dataclass(frozen=True, slots=True)
class DebugFinished(Event):
    """The debug run finished, failed or was stopped."""

    command_id: int | None
    outcome: str
    duration_ms: int = 0
    steps: int = 0


@dataclass(frozen=True, slots=True)
class AssistantReplied(Event):
    """Ayris has an answer, published the moment the words exist.

    Deliberately independent of speech. The window used to print answers off
    :class:`TtsStarted`, so a voice that failed to load silenced the chat too and
    a pass that had honestly run looked like it had been ignored; failures were
    worse still, because they were only ever spoken. This goes out from the
    pipeline whether or not anything will be said out loud, and before synthesis
    is attempted — a consumer that shows text never waits on audio.

    ``failed`` separates «что-то пошло не так» from a real answer, so the chat
    can colour it as an error; ``spoken`` says whether this text is also on its
    way to the speakers, which lets a consumer skip the :class:`TtsStarted` echo
    of the same phrase.
    """

    text: str
    failed: bool = False
    spoken: bool = True
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class TtsStarted(Event):
    """Sound began coming out of the speakers.

    Published by :class:`ayris.audio.tts.player.TtsPlayer` when a phrase reaches
    the device, not when synthesis was requested: the overlay's mouth animation
    has to line up with what the user hears, and the gap between the two is the
    whole point of the streaming path.

    ``duration_estimate_ms`` is how long the queued audio will take, so the
    overlay can plan an animation instead of polling. It is exact for a phrase
    already synthesized in full and a lower bound while more sentences are still
    coming, which the overlay treats as "at least this long".
    """

    text: str
    engine: str = ""
    duration_estimate_ms: int = 0
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class TtsFinished(Event):
    """Speaking stopped.

    ``reason`` is one of :data:`TTS_REASON_COMPLETED`,
    :data:`TTS_REASON_CANCELLED` or :data:`TTS_REASON_ERROR`. The overlay needs
    the distinction: a completed phrase fades out, an interrupt snaps back to
    idle, and an error shows the notification.
    """

    reason: str = "completed"
    text: str = ""
    request_id: str = ""
    #: Полностью доигранные фрагменты, подтверждённые выводом, не фактом write.
    spoken_fragments: tuple[str, ...] = ()
    #: Часть ответа могла остаться в буфере/оборваться; слова не угадываются.
    playback_tail_unknown: bool = False

    @property
    def interrupted(self) -> bool:
        """Whether «Айрис, стоп» - or anything else - cut this phrase short."""
        return self.reason == TTS_REASON_CANCELLED


@dataclass(frozen=True, slots=True)
class LlmSentenceReady(Event):
    """One finished sentence assembled from the LLM's token stream.

    Published while the model is still generating, not after: this is the event
    that lets TTS start speaking the first sentence before the answer is
    complete, which is the whole reason the LLM path streams at all.

    ``index`` counts sentences within one request from zero, so a consumer can
    tell order and detect gaps; ``final`` marks the last sentence of the answer,
    which is the tail flushed at stream end.
    """

    text: str
    index: int = 0
    final: bool = False
    engine: str = ""
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class LlmUsageReported(Event):
    """Token counts and estimated cost for one finished LLM request.

    Emitted once, after generation ends. ``cost_usd`` is a best-effort estimate
    from a local price table — the token counts are authoritative when the
    provider returned them and heuristic otherwise, which ``estimated`` records.
    The DevTools log shows model + tokens + cost from this event.
    """

    provider: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    session_cost_usd: float = 0.0
    estimated: bool = False
    request_id: str = ""

    @property
    def total_tokens(self) -> int:
        """Prompt plus completion, the figure shown next to the model name."""
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class AgentStepStarted(Event):
    """Агент начал шаг — вызов инструмента. ``args_preview`` уже замаскирован.

    Публикующая сторона пропускает аргументы через ``mask_params`` — тот же
    контракт, что у :class:`ActionStarted`: шина зеркалится в лог DevTools, где
    секрет иначе читался бы с экрана.
    """

    step: int
    tool: str
    args_preview: JsonObject = field(default_factory=dict)
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class AgentStepFinished(Event):
    """Шаг агента завершился: удачно или нет, с короткой строкой результата."""

    step: int
    tool: str
    ok: bool = True
    result_preview: str = ""
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class AgentTurnFinished(Event):
    """Ход агента закончен: сколько шагов пройдено и каким ответом он завершился."""

    steps: int = 0
    answer: str = ""
    stop_reason: str = ""
    request_id: str = ""


VOICE_STOP_REASON: Final = "голосовой стоп"


@dataclass(frozen=True, slots=True)
class CancelRequested(Event):
    """The stop word, the cancel hotkey or the overlay asked to abort.

    Every long-running subsystem subscribes: TTS stops speaking, the macro engine
    unwinds, the LLM request is dropped.
    """

    reason: str = ""
    # Завершённый ход уступает место следующему: остановить его поздние эффекты
    # и озвучку, сохранив вопрос, на который пользователь сейчас отвечает.
    completed_turn: bool = False


@dataclass(frozen=True, slots=True)
class RequestStopCompleted(Event):
    """RPC завершился после запроса остановки; outcome сообщает фактический исход.

    completed означает, что обработчик успел завершиться, а не откат действия.
    worker_lost означает потерю процесса: исход побочного эффекта неизвестен.
    """

    worker: str = ""
    rpc_id: int = 0
    outcome: str = ""


@dataclass(frozen=True, slots=True)
class ConfirmationWaiting(Event):
    """Ожидание решения пользователя в пределах конкретной попытки действия."""

    active: bool = True
    request_id: str = ""
    timeout_sec: float = 30.0
    confirmation_id: str = ""


@dataclass(frozen=True, slots=True)
class PttPressed(Event):
    """The push-to-talk key went down and recording may begin."""

    hotkey: str = ""


@dataclass(frozen=True, slots=True)
class PttReleased(Event):
    """The push-to-talk key went up; a long enough utterance may be processed."""

    hotkey: str = ""
    duration_ms: int = 0
    accepted: bool = True


@dataclass(frozen=True, slots=True)
class WakeToggleRequested(Event):
    """A hotkey asked the wake-word subsystem to toggle its armed state."""

    enabled: bool | None = None


@dataclass(frozen=True, slots=True)
class OverlayToggleRequested(Event):
    """A hotkey asked the overlay to switch between shown and hidden."""


@dataclass(frozen=True, slots=True)
class MicToggleRequested(Event):
    """A hotkey asked the state owner to mute or unmute the microphone."""


@dataclass(frozen=True, slots=True)
class MicModeRequested(Event):
    """The UI asked the state owner to select a microphone mode."""

    mode: MicMode


@dataclass(frozen=True, slots=True)
class OverlayVisibilityRequested(Event):
    """The UI asked the overlay owner for an explicit visibility state."""

    visible: bool


@dataclass(frozen=True, slots=True)
class ProfileSwitchRequested(Event):
    """The UI asked the profile owner to activate a stored profile."""

    profile_id: int


@dataclass(frozen=True, slots=True)
class OpenCommandRequested(Event):
    """The UI asked to open the «Команды» tab with one command revealed.

    Published by the «Горячие клавиши» tab (task 55) when the user follows the
    «Открыть команду» link next to a command hotkey. The main window switches to
    the commands section and asks its tree (task 51) to select the node.
    """

    command_id: int


# ----------------------------------------------------------------------
# assistant state
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModeChanged(Event):
    """The assistant moved between idle, listening, thinking, speaking or error.

    Published by :class:`ayris.core.state.StateMachine`; the overlay animates the
    sphere from it and the tray swaps its icon.
    """

    state: AssistantState
    previous: AssistantState
    mic_mode: MicMode
    detail: str = ""


@dataclass(frozen=True, slots=True)
class PipelineStateChanged(Event):
    """The dispatcher moved between the stages of one request.

    Finer-grained than :class:`ModeChanged`: the overlay only needs to know
    whether Ayris is listening or thinking, while DevTools and the trace want to
    see ``transcribing`` and ``understanding`` apart. ``session_id`` is empty
    only for the return to ``idle`` that ends a session, so a subscriber can
    always tell which attempt a state belongs to.

    Published by :class:`ayris.core.pipeline.Pipeline`.
    """

    state: PipelineState
    previous: PipelineState
    session_id: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class MicToggled(Event):
    """The microphone was muted or unmuted."""

    enabled: bool
    mic_mode: MicMode | None = None


@dataclass(frozen=True, slots=True)
class OnlineStatusChanged(Event):
    """Cloud reachability changed, which flips the STT and TTS routers."""

    online: bool
    detail: str = ""


# ----------------------------------------------------------------------
# models
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelDownloadStarted(Event):
    """A model download began, or resumed after an interruption.

    ``downloaded`` is non-zero when a ``.part`` file was picked up, so the
    progress bar can start where the previous attempt stopped instead of
    snapping back to zero.
    """

    model_id: str
    kind: ModelKind
    name: str = ""
    total: int = 0
    downloaded: int = 0
    resumed: bool = False


@dataclass(frozen=True, slots=True)
class ModelDownloadProgress(Event):
    """How far along a download is.

    Published a few times per second, not per chunk — same treatment as
    :class:`AudioLevelChanged`, and for the same reason: at a megabyte a second
    an unthrottled event per 64 KiB block would be sixteen repaints per second of
    a progress bar nobody can read that fast.

    ``total`` is ``0`` when the server sent no ``Content-Length``, which the UI
    should render as an indeterminate bar rather than as "0 %".
    """

    model_id: str
    downloaded: int
    total: int = 0
    speed_bps: float = 0.0
    eta_s: float = 0.0

    @property
    def fraction(self) -> float:
        """Progress in ``0.0..1.0``. ``0.0`` while the total is unknown."""
        if self.total <= 0:
            return 0.0
        return min(1.0, self.downloaded / self.total)


@dataclass(frozen=True, slots=True)
class ModelDownloadFinished(Event):
    """A model finished downloading, was verified and is installed on disk."""

    model_id: str
    kind: ModelKind
    path: str = ""
    size_bytes: int = 0
    duration_ms: int = 0


@dataclass(frozen=True, slots=True)
class ModelDownloadFailed(Event):
    """A download stopped short.

    ``cancelled`` separates "the user pressed отмена" from a real failure: the
    first needs no notification, the second does. ``resumable`` says whether the
    partial file was kept, so the UI can offer «продолжить» instead of
    «скачать заново».
    """

    model_id: str
    error: str = ""
    user_message: str = ""
    cancelled: bool = False
    resumable: bool = False


@dataclass(frozen=True, slots=True)
class ActiveModelChanged(Event):
    """The model a subsystem should be using changed.

    Published by :class:`ayris.models.registry.ModelRegistry` whenever the active
    row for a kind moves, including when it is cleared by a deletion — then
    ``name`` is empty. The STT, TTS and wake-word workers subscribe and reload;
    that is the whole point of the event, and it is why it carries ``path`` as
    well as ``name``, so a reload needs no second trip to the database.
    """

    kind: ModelKind
    name: str = ""
    engine: str = ""
    path: str = ""
    model_id: int | None = None
    catalog_id: str = ""

    @property
    def cleared(self) -> bool:
        """Whether this kind now has no active model at all."""
        return self.model_id is None


@dataclass(frozen=True, slots=True)
class ModelRemoved(Event):
    """An installed model was deleted, freeing ``freed_bytes`` on disk."""

    model_id: str
    kind: ModelKind
    name: str = ""
    freed_bytes: int = 0


# ----------------------------------------------------------------------
# workers, configuration, notifications
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WorkerCrashed(Event):
    """A worker process died. Section 14: restart, warn, fall back."""

    worker: str
    exit_code: int | None = None
    error: str = ""
    restarts: int = 0


@dataclass(frozen=True, slots=True)
class WorkerReady(Event):
    """A worker can accept calls, including after its first startup."""

    worker: str


@dataclass(frozen=True, slots=True)
class WorkerRestarted(Event):
    """A worker came back up after a crash or a settings change."""

    worker: str
    attempt: int = 1
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ConfigChanged(Event):
    """Settings changed on disk or through the settings window.

    Wraps the diff from :mod:`ayris.core.config` rather than repeating it, so a
    subscriber can ask ``event.touches("overlay")`` and reload only its own part.
    """

    diff: SettingsDiff

    @property
    def settings(self) -> Any:
        """The new settings (``ayris.core.config.Settings``).

        Typed loosely to keep the event payload import-light.
        """
        return self.diff.settings

    def touches(self, prefix: str) -> bool:
        """Whether anything under ``prefix`` changed, e.g. ``"voice.tts"``."""
        return self.diff.touches(prefix)


@dataclass(frozen=True, slots=True)
class CommandsChanged(Event):
    """The command library changed and anything derived from it is now stale.

    Published by the layer that writes commands, consumed by the trigger index:
    a saved or deleted command names itself in :attr:`command_id` so only its
    triggers get rebuilt, while ``reloaded`` leaves it ``None`` and means the
    whole library moved — a profile switch, an import, an undo of a batch.
    """

    command_id: int | None = None
    change: str = COMMANDS_CHANGE_SAVED


@dataclass(frozen=True, slots=True)
class CommandReloaded(Event):
    """One command was re-applied without a restart and is live in its new form.

    Published by :mod:`ayris.actions.macros.hot_reload` after a save has been
    written, its version recorded and its triggers re-registered — the point-fine
    counterpart of :class:`CommandsChanged`, which the trigger subsystems already
    reload from. The tree of task 51 and the overlay listen for this to drop the
    dirty mark and refresh a label; ``change`` says whether the command was saved,
    disabled or deleted, so a subscriber can tell «стало иначе» from «больше нет».
    """

    command_id: int
    change: str = COMMANDS_CHANGE_SAVED


@dataclass(frozen=True, slots=True)
class TimerFired(Event):
    """A timer, reminder or alarm came due."""

    timer_id: int
    label: str = ""
    kind: str = "timer"


@dataclass(frozen=True, slots=True)
class NotificationRequested(Event):
    """Something wants a tray balloon or an overlay toast.

    ``level`` is ``info``, ``warning`` or ``error``; the tray maps it to an icon.
    """

    title: str
    message: str = ""
    level: str = "info"
    timeout_ms: int = 5000
    icon: str = ""
    action: str = ""


@dataclass(frozen=True, slots=True)
class LogLine(Event):
    """One log record, mirrored onto the bus for the DevTools log view."""

    level: str
    message: str
    logger: str = ""
    request_id: str = ""


# ----------------------------------------------------------------------
# the bus
# ----------------------------------------------------------------------

E = TypeVar("E", bound=Event)

#: A subscriber. Must not raise; the bus logs and carries on if it does.
Handler = Callable[[E], None]

#: Returned by :meth:`EventBus.subscribe`. Idempotent.
Unsubscribe = Callable[[], None]

#: Installed by the composition root to wake the UI thread. Called from the
#: publishing thread, so it must be thread-safe and must not block — emitting a
#: Qt signal over a queued connection is exactly the intended implementation.
WakeUp = Callable[[], None]


class _Subscription:
    """One handler, held weakly when that is safe.

    A bound method is wrapped in :class:`weakref.WeakMethod`: widgets and
    controllers are the things that realistically outlive their subscription, and
    holding them strongly would keep a closed window alive and still call it.
    Everything else is held strongly, because a weak reference to a lambda or a
    local closure would be collected before the first event arrives.
    """

    __slots__ = ("_ref", "_strong", "weak")

    def __init__(self, handler: Callable[[Any], None], *, weak: bool) -> None:
        self._ref: weakref.WeakMethod[Any] | None = None
        self._strong: Callable[[Any], None] | None = handler
        self.weak = False
        if weak and isinstance(handler, MethodType):
            self._ref = weakref.WeakMethod(handler)
            self._strong = None
            self.weak = True

    def resolve(self) -> Callable[[Any], None] | None:
        """The handler, or ``None`` once its owner has been collected."""
        if self._ref is not None:
            return self._ref()
        return self._strong

    def matches(self, handler: Callable[[Any], None]) -> bool:
        """Whether this subscription wraps ``handler``."""
        return self.resolve() == handler


class EventBus:
    """Typed publish/subscribe with delivery on one designated thread.

    Args:
        thread_id: Identifier of the thread handlers run on. Defaults to the
            thread that constructs the bus, which in the main process is the UI
            thread. ``None`` disables marshalling entirely: every publish is
            delivered inline, which is what a worker process wants.
        wakeup: Callable that asks the delivery thread to call :meth:`drain`.
            Without one, a cross-thread publish waits in the queue until
            something drains it — a periodic timer, or the worker's own loop.

    Thread safety: subscriber bookkeeping and the queue are guarded by one lock.
    Handlers run outside it, so a handler may subscribe, unsubscribe or publish
    without deadlocking.
    """

    __slots__ = (
        "_cache",
        "_delivered",
        "_failed",
        "_local",
        "_lock",
        "_queue",
        "_subscriptions",
        "_thread_id",
        "_unbound",
        "_wake_pending",
        "_wakeup",
    )

    def __init__(self, *, thread_id: int | None = -1, wakeup: WakeUp | None = None) -> None:
        self._lock = threading.RLock()
        self._subscriptions: dict[type[Event], list[_Subscription]] = {}
        self._cache: dict[type[Event], tuple[type[Event], ...]] = {}
        self._queue: deque[Event] = deque()
        self._local = threading.local()
        self._wakeup = wakeup
        self._wake_pending = False
        self._delivered = 0
        self._failed = 0
        # -1 is the "not given" marker: None is a meaningful value that means
        # "deliver on whichever thread publishes".
        self._unbound = thread_id is None
        self._thread_id = threading.get_ident() if thread_id == -1 else thread_id

    # ------------------------------------------------------------------
    # wiring
    # ------------------------------------------------------------------

    def bind_to_thread(self, thread_id: int | None = None) -> None:
        """Declare which thread handlers run on. Defaults to the calling thread.

        Called from the UI thread once ``QApplication`` exists, because the bus is
        usually constructed before it.
        """
        with self._lock:
            self._unbound = False
            self._thread_id = threading.get_ident() if thread_id is None else thread_id

    def set_wakeup(self, wakeup: WakeUp | None) -> None:
        """Install (or remove) the callback that asks the UI thread to drain."""
        with self._lock:
            self._wakeup = wakeup
            pending = bool(self._queue)
            self._wake_pending = False
        if pending:
            self._wake()

    @property
    def thread_id(self) -> int | None:
        """Thread handlers run on, or ``None`` when marshalling is off."""
        with self._lock:
            return None if self._unbound else self._thread_id

    def _on_delivery_thread(self) -> bool:
        return self._unbound or threading.get_ident() == self._thread_id

    # ------------------------------------------------------------------
    # subscription
    # ------------------------------------------------------------------

    def subscribe(
        self,
        event_type: type[E],
        handler: Handler[E],
        *,
        weak: bool = True,
    ) -> Unsubscribe:
        """Register ``handler`` for ``event_type`` and its subclasses.

        Args:
            event_type: Event class to listen for. :class:`Event` itself matches
                everything.
            handler: Called on the delivery thread with the event.
            weak: Hold a bound method weakly, so its owner can be collected. Has
                no effect on plain functions, lambdas and closures — see the class
                docstring — and is worth turning off for a bound method on an
                object nothing else keeps alive.

        Returns:
            A callable that removes the subscription. Safe to call twice.
        """
        subscription = _Subscription(handler, weak=weak)
        with self._lock:
            self._subscriptions.setdefault(event_type, []).append(subscription)
            self._cache.clear()

        def unsubscribe() -> None:
            with self._lock:
                bucket = self._subscriptions.get(event_type)
                if bucket is None:
                    return
                if subscription in bucket:
                    bucket.remove(subscription)
                if not bucket:
                    del self._subscriptions[event_type]
                self._cache.clear()

        return unsubscribe

    def unsubscribe(self, event_type: type[E], handler: Handler[E]) -> bool:
        """Remove ``handler`` from ``event_type``.

        Returns:
            Whether anything was removed.
        """
        with self._lock:
            bucket = self._subscriptions.get(event_type)
            if bucket is None:
                return False
            remaining = [item for item in bucket if not item.matches(handler)]
            if len(remaining) == len(bucket):
                return False
            if remaining:
                self._subscriptions[event_type] = remaining
            else:
                del self._subscriptions[event_type]
            self._cache.clear()
            return True

    def subscriber_count(self, event_type: type[Event] | None = None) -> int:
        """Live subscriptions, for tests and the DevTools tab.

        Collected weak subscriptions are not counted, and are dropped on the way.
        """
        with self._lock:
            buckets = (
                list(self._subscriptions.values())
                if event_type is None
                else [self._subscriptions.get(event_type, [])]
            )
            total = 0
            for bucket in buckets:
                total += sum(1 for item in bucket if item.resolve() is not None)
            return total

    def clear(self) -> None:
        """Drop every subscription and every queued event. Used on shutdown."""
        with self._lock:
            self._subscriptions.clear()
            self._cache.clear()
            self._queue.clear()
            self._wake_pending = False

    # ------------------------------------------------------------------
    # publishing
    # ------------------------------------------------------------------

    def publish(self, event: Event) -> None:
        """Deliver ``event`` to its subscribers. Callable from any thread.

        On the delivery thread the handlers run before this returns, unless a
        delivery is already in progress — then the event is appended to the queue
        the running loop is draining, which keeps ordering FIFO and stops a
        handler that publishes from recursing.
        """
        if self._on_delivery_thread() and not getattr(self._local, "dispatching", False):
            self._queue_event(event, wake=False)
            self._run_queue()
            return
        self._queue_event(event, wake=not self._on_delivery_thread())

    def _queue_event(self, event: Event, *, wake: bool) -> None:
        with self._lock:
            self._queue.append(event)
            needs_wake = wake and not self._wake_pending
            if needs_wake:
                self._wake_pending = True
        if needs_wake:
            self._wake()

    def _wake(self) -> None:
        with self._lock:
            wakeup = self._wakeup
        if wakeup is None:
            return
        try:
            wakeup()
        except Exception:
            _log.exception("не удалось разбудить поток доставки событий")

    def drain(self, limit: int = DRAIN_BATCH) -> int:
        """Deliver queued events on the calling thread.

        Args:
            limit: Stop after this many events, leaving the rest for the next
                call. ``0`` drains everything. The default keeps a burst of audio
                levels from starving the Qt event loop.

        Returns:
            How many events were delivered.
        """
        if getattr(self._local, "dispatching", False):
            return 0
        return self._run_queue(limit)

    def _run_queue(self, limit: int = 0) -> int:
        """Pop and dispatch until the queue is empty or ``limit`` is reached."""
        self._local.dispatching = True
        delivered = 0
        try:
            while True:
                with self._lock:
                    if not self._queue or (limit and delivered >= limit):
                        # Cleared inside the lock in both exit cases: a publisher
                        # that arrives after this point must arm a fresh wake-up
                        # rather than assume this loop will pick its event up.
                        self._wake_pending = False
                        break
                    event = self._queue.popleft()
                self._dispatch(event)
                delivered += 1
        finally:
            self._local.dispatching = False
        # Whatever the limit left behind needs another pass.
        self._rearm()
        return delivered

    def _rearm(self) -> None:
        """Ask for another drain if events are still queued."""
        with self._lock:
            if self._wake_pending or not self._queue:
                return
            self._wake_pending = True
        self._wake()

    def _dispatch(self, event: Event) -> None:
        """Call every live subscriber of ``event``, surviving the ones that raise."""
        for subscription in self._subscriptions_for(type(event)):
            handler = subscription.resolve()
            if handler is None:
                continue
            try:
                handler(event)
            except Exception:
                self._failed += 1
                _log.exception("подписчик события %s завершился с ошибкой", event.name)
        self._delivered += 1

    def _subscriptions_for(self, event_type: type[Event]) -> list[_Subscription]:
        """Subscriptions for ``event_type``, walking up to its base classes.

        Dead weak subscriptions are pruned here rather than by a callback, which
        keeps the collection cost on the delivery thread instead of on whatever
        thread happened to run the garbage collector.
        """
        with self._lock:
            keys = self._cache.get(event_type)
            if keys is None:
                keys = tuple(
                    base
                    for base in event_type.__mro__
                    if isinstance(base, type)
                    and issubclass(base, Event)
                    and base in self._subscriptions
                )
                self._cache[event_type] = keys

            matched: list[_Subscription] = []
            for key in keys:
                bucket = self._subscriptions.get(key)
                if bucket is None:
                    continue
                live = [item for item in bucket if item.resolve() is not None]
                if len(live) != len(bucket):
                    if live:
                        self._subscriptions[key] = live
                    else:
                        del self._subscriptions[key]
                    self._cache.clear()
                matched.extend(live)
            return matched

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------

    @property
    def pending(self) -> int:
        """Events waiting for the delivery thread."""
        with self._lock:
            return len(self._queue)

    @property
    def delivered(self) -> int:
        """Events dispatched since the bus was created."""
        return self._delivered

    @property
    def failed(self) -> int:
        """Handler calls that raised. Shown in DevTools; never zero silently."""
        return self._failed

    def __repr__(self) -> str:
        return (
            f"EventBus(subscribers={self.subscriber_count()}, "
            f"pending={self.pending}, delivered={self._delivered})"
        )
