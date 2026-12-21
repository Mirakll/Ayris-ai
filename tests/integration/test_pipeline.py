"""Задача 18: пайплайн-диспетчер целиком — на подставных STT, действии и озвучке.

Модуль `core/pipeline.py` сам не делает ничего: он решает, в каком порядке
работают чужие узлы, что происходит, когда один из них падает, и кто побеждает,
когда пользователь заговорил во время ответа. Проверять такое можно только
целиком, поэтому здесь собирается настоящий пайплайн на настоящей шине событий —
подставлены только четыре узла по краям (распознавание, действие, озвучка,
модель) и два «источника времени».

Четыре решения этого файла стоит знать заранее.

**Ни одного `sleep` и ни одной секунды настоящего ожидания.** Дедлайны ждёт
:class:`ManualScheduler` — тест выстреливает их сам; время трейса идёт по
подставленным часам с шагом 250 мс, поэтому в утверждениях стоят точные
миллисекунды, а не «больше нуля». Файл задачи предупреждает про это прямым
текстом: тест на таймаут с настоящим ожиданием первым начнёт мигать на
windows-раннере, где планировщик грубее.

**Проход идёт на потоке теста.** :func:`inline_runner` вместо потока-по-сессию:
к моменту возврата из `submit_audio` проход уже закончен, и тест утверждает
результат, а не ждёт его. Это ровно тот шов, который в бою даёт «не блокировать
UI-поток», а в тесте — детерминизм.

**Все семь стадий видны только на шине.** Пайплайн публикует
``PipelineStateChanged`` на каждом переходе, и именно последовательность этих
событий — а не финальное состояние — проверяет, что цикл прошёл по спецификации.
Поэтому почти каждый тест смотрит на :meth:`Rig.stages`.

**Отмена проверяется изнутри стадии.** Отменить сессию «между стадиями» легко и
неинтересно; настоящий случай — пользователь сказал «стоп», пока STT уже считает
или действие уже выполняется. Подставные узлы поэтому умеют дёрнуть отмену
прямо из своего вызова, и тест проверяет, что следующая граница стадий её
поймала и ничего лишнего не сказала и не выполнила.

Группы:

* :class:`TestVoicePass` — полный голосовой цикл и события одного прохода.
* :class:`TestTextEntry` — ``run_text`` как вход без звука.
* :class:`TestModes` — три режима разбора и заглушка модели.
* :class:`TestSegment` — что делать с плохим или отсутствующим фрагментом.
* :class:`TestCancel` — отмена на каждой стадии, без утечки сессии.
* :class:`TestBargeIn` — активация во время ответа, гейт эха, отказ на занятом.
* :class:`TestTimeouts` — дедлайн стадии и что после него.
* :class:`TestStageErrors` — ошибка каждой стадии: фраза вслух и жизнь дальше.
* :class:`TestTrace` — тайминги, строка раздела 15, история, DevTools.
* :class:`TestWiring` — подписки, настройки на ходу, состояние оверлея.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace

import pytest

from ayris.audio.stt.base import AudioBuffer, TranscriptResult
from ayris.core.config import Settings
from ayris.core.errors import ActionError, SttError, TtsError
from ayris.core.events import (
    VOICE_STOP_REASON,
    ActionFailed,
    ActionFinished,
    ActionStarted,
    AssistantReplied,
    AudioInputReady,
    BargeInDetected,
    CancelRequested,
    CommandCompleted,
    ConfirmationWaiting,
    Event,
    EventBus,
    IntentMatched,
    MicToggled,
    ModeChanged,
    MusicCommandDetected,
    PipelineStateChanged,
    SpeechEnded,
    SpeechStarted,
    TranscriptReady,
    TtsFinished,
    TtsStarted,
    VoiceStopDetected,
    WakeWordDetected,
)
from ayris.core.models import ExecutionResult, HistoryEntry, JsonObject
from ayris.core.pipeline import (
    _MAX_FALSE_ONSET_REARMS,
    ACTION_FAILED_MESSAGE,
    CANCEL_REASON_BARGE_IN,
    GIBBERISH_QUIPS,
    NOT_HEARD_MESSAGE,
    NOT_MATCHED_MESSAGE,
    NOTHING_SAID_MESSAGE,
    SOURCE_BARGE_IN,
    SOURCE_FOLLOWUP,
    SOURCE_PTT,
    SOURCE_TEXT,
    TIMEOUT_MESSAGE,
    ActionOutcome,
    ActionRequest,
    NluMode,
    Pipeline,
    PipelineResult,
    Runner,
    inline_runner,
    mode_from_config,
)
from ayris.core.pipeline_states import (
    AudioInputState,
    AudioOutputState,
    ManualScheduler,
    PipelineState,
    PipelineTimeouts,
)
from ayris.core.pipeline_trace import Stage, TraceRecord
from ayris.core.power_events import SystemResumed, SystemSuspending
from ayris.core.request_scope import RequestScope
from ayris.core.state import AssistantState, StateMachine
from ayris.nlu.context import DialogContext, PendingKind, PendingRequest
from ayris.nlu.followup import CANCEL_REASON
from ayris.nlu.llm.base import (
    NOT_CONFIGURED_MESSAGE,
    FinishReason,
    LlmClient,
    LlmMessage,
    LlmResponse,
    LlmTool,
)
from ayris.nlu.matcher import Matcher, MatchResult, Trigger, TriggerKind
from ayris.utils.logger import PIPELINE_LOGGER_NAME, ROOT_LOGGER_NAME

pytestmark = pytest.mark.integration

#: Фраза, на которой проверяется всё: она матчится шаблонным триггером и отдаёт
#: слот, то есть проходит и матчер, и разбор слотов, и действие.
PHRASE = "громкость 50"

#: Команда, которой в библиотеке нет ни в каком виде.
UNKNOWN_PHRASE = "расскажи что-нибудь про черепах"

#: Слово активации, каким его сообщает движок wake word.
WAKE_PHRASE = "айрис"

#: …и то, что тот же движок присылает вместо фразы для горячей клавиши.
PTT_PHRASE = "<ptt>"

#: Длина «записанной» фразы. Она же — ожидаемый тайминг стадии записи: пайплайн
#: берёт его из самого буфера, а не по часам.
SEGMENT_MS = 640

#: Один тик подставленных часов, в миллисекундах: сколько показывает любая
#: стадия, время которой считается стопвотчем.
TICK_MS = 250


def speech(ms: int = SEGMENT_MS) -> AudioBuffer:
    """Буфер такой длины, будто в него говорили: 16 кГц, моно, int16."""
    return AudioBuffer(pcm=b"\x01\x00" * (16 * ms))


class Clock:
    """Монотонные секунды, которые двигает тест, а не машина.

    Каждое обращение прибавляет шаг, поэтому любая замеренная стопвотчем стадия
    показывает ровно :data:`TICK_MS` — число, которое видно в утверждении.
    """

    def __init__(self, *, step: float = TICK_MS / 1000.0) -> None:
        self.now = 1000.0
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


class Handle:
    """Фраза «в динамиках»: помнит, дождались её или сняли."""

    def __init__(self, *, on_wait: Callable[[], None] | None = None) -> None:
        self.cancelled = False
        self.waited = False
        self._done = False
        self._on_wait = on_wait

    @property
    def done(self) -> bool:
        return self._done

    def cancel(self) -> bool:
        self.cancelled = True
        self._done = True
        return True

    def wait(self, timeout: float | None = None) -> bool:
        self.waited = True
        if self._on_wait is not None:
            self._on_wait()
        self._done = True
        return True


class FakeTts:
    """Озвучка, которая ничего не произносит, но помнит каждую фразу.

    ``on_wait`` вызывается ровно там, где в бою идёт звук: это единственное
    место, куда можно вклиниться с barge-in, потому что только там пайплайн
    действительно ждёт.
    """

    def __init__(self, *, on_wait: Callable[[], None] | None = None, error: str = "") -> None:
        self.said: list[str] = []
        self.handles: list[Handle] = []
        self.on_wait = on_wait
        self.error = error

    def say(self, text: str) -> Handle:
        self.said.append(text)
        if self.error:
            raise TtsError(self.error)
        handle = Handle(on_wait=self.on_wait)
        self.handles.append(handle)
        return handle

    @property
    def last(self) -> str:
        """Последнее сказанное, или ``""`` — если Айрис промолчала."""
        return self.said[-1] if self.said else ""


class FakeStt:
    """Распознавание одной заранее известной фразы.

    ``before`` дёргается внутри :meth:`transcribe`, то есть внутри стадии
    распознавания: так проверяются отмена и таймаут «на середине», а не между
    стадиями.
    """

    def __init__(
        self,
        *,
        text: str = PHRASE,
        confidence: float = 0.9,
        error: str = "",
        before: Callable[[], None] | None = None,
    ) -> None:
        self.text = text
        self.confidence = confidence
        self.error = error
        self.before = before
        self.heard: list[AudioBuffer] = []
        self.warmed = 0
        self.warm_event = threading.Event()

    def warm(self) -> None:
        """Record an activation-time model warm (task: warm STT on wake)."""
        self.warmed += 1
        self.warm_event.set()

    def transcribe(self, audio: AudioBuffer) -> TranscriptResult:
        self.heard.append(audio)
        if self.before is not None:
            self.before()
        if self.error:
            raise SttError(self.error)
        return TranscriptResult(
            text=self.text,
            confidence=self.confidence,
            engine="mock",
            duration_ms=audio.duration_ms,
            inference_ms=7.0,
        )


class FakeActions:
    """Исполнитель одной команды: помнит запрос, отдаёт заданный итог."""

    def __init__(
        self,
        *,
        outcome: ActionOutcome | None = None,
        error: str = "",
        crash: str = "",
        before: Callable[[], None] | None = None,
    ) -> None:
        self.outcome = outcome if outcome is not None else ActionOutcome(speak="Готово.")
        self.error = error
        self.crash = crash
        self.before = before
        self.seen: list[ActionRequest] = []

    def __call__(self, request: ActionRequest) -> ActionOutcome:
        self.seen.append(request)
        if self.before is not None:
            self.before()
        if self.error:
            raise ActionError(self.error)
        if self.crash:
            raise RuntimeError(self.crash)
        return self.outcome

    @property
    def calls(self) -> int:
        return len(self.seen)

    @property
    def last(self) -> ActionRequest:
        return self.seen[-1]


class FakeLlm(LlmClient):
    """Настроенная модель, которая всегда отвечает одним и тем же.

    Задача 63 приносит восемь настоящих провайдеров; пайплайн не должен от этого
    измениться, поэтому здесь подставлен именно :class:`LlmClient`, а не что-то
    похожее по форме.
    """

    name = "fake"

    def __init__(self, text: str = "Сегодня вторник.") -> None:
        self.text = text
        self.prompts: list[tuple[LlmMessage, ...]] = []
        self.cancels: list[Callable[[], bool] | None] = []

    def complete(
        self,
        messages: Sequence[LlmMessage],
        tools: Sequence[LlmTool] = (),
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> LlmResponse:
        self.prompts.append(tuple(messages))
        self.cancels.append(cancel)
        return LlmResponse(text=self.text, engine=self.name, finish_reason=FinishReason.STOP)

    @property
    def asked(self) -> str:
        """Что модель услышала последней репликой пользователя."""
        return self.prompts[-1][-1].content if self.prompts else ""


class FakeHistory:
    """Таблица ``history`` в списке. ``error`` — сломанный приёмник."""

    def __init__(self, *, error: str = "") -> None:
        self.rows: list[HistoryEntry] = []
        self.error = error

    def add(self, entry: HistoryEntry) -> HistoryEntry:
        if self.error:
            raise RuntimeError(self.error)
        entry = replace(entry, id=len(self.rows) + 1)
        self.rows.append(entry)
        return entry

    def update_response(self, entry_id: int, session_id: str, params: JsonObject) -> bool:
        for index, row in enumerate(self.rows):
            if row.id == entry_id and row.params.get("session_id") == session_id:
                self.rows[index] = replace(row, params={**row.params, **params})
                return True
        return False

    @property
    def last(self) -> HistoryEntry:
        return self.rows[-1]


class FakePhrases:
    """Источник PCM: то, что «записал» аудио-воркер к концу фразы."""

    def __init__(self, buffer: AudioBuffer | None = None) -> None:
        self.buffer = buffer if buffer is not None else speech()
        self.calls = 0

    @classmethod
    def empty(cls) -> FakePhrases:
        """Источник, который к концу фразы так ничего и не отдал."""
        source = cls()
        source.buffer = None
        return source

    def __call__(self) -> AudioBuffer | None:
        self.calls += 1
        return self.buffer


class CancellingMatcher(Matcher):
    """Библиотека, которая отменяет сессию прямо во время разбора.

    Единственный способ попасть отменой внутрь стадии ``UNDERSTANDING``: разбор
    синхронный и целиком лежит внутри одного замера.
    """

    def __init__(self, matcher: Matcher, interrupt: Callable[[], None]) -> None:
        super().__init__(matcher.index, matcher.settings)
        self.interrupt = interrupt

    def match(self, text: object, **kwargs: object) -> MatchResult | None:
        self.interrupt()
        return super().match(text, **kwargs)  # type: ignore[arg-type]


def library() -> Matcher:
    """Библиотека из двух команд: одна со слотом, одна без."""
    return Matcher.from_triggers(
        [
            Trigger(
                id=1,
                command_id=7,
                pattern="громкость {value:volume}",
                kind=TriggerKind.TEMPLATE,
            ),
            Trigger(id=2, command_id=8, pattern="открой браузер"),
        ]
    )


def settings_with(**sections: object) -> Settings:
    """Настройки с изменённой секцией. Модели заморожены, копия — только так."""
    return Settings.model_validate(sections)


def commands_only() -> Settings:
    """«Только команды»: все три тумблера «ИИ» выключены."""
    return settings_with(ai={"fallback_to_llm": False})


def hybrid() -> Settings:
    """«Гибрид»: сначала библиотека, при промахе — модель."""
    return settings_with(ai={"fallback_to_llm": True})


def ai_only() -> Settings:
    """Свободный диалог с приоритетом явно назначенных пользовательских команд."""
    return settings_with(ai={"free_chat": True})


@dataclass
class AudioClock:
    """Акустическое время движется только явно, чтение часов его не меняет."""

    now: float = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass(slots=True)
class Rig:
    """Собранный пайплайн со всеми подставными узлами и записанными событиями."""

    bus: EventBus
    pipeline: Pipeline
    stt: FakeStt
    tts: FakeTts
    actions: FakeActions
    phrases: FakePhrases
    history: FakeHistory
    scheduler: ManualScheduler
    clock: Clock
    audio_clock: AudioClock = field(default_factory=AudioClock)
    audio_contexts: list[JsonObject] = field(default_factory=list)
    states: list[PipelineStateChanged] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    cancels: list[CancelRequested] = field(default_factory=list)

    def stages(self) -> list[str]:
        """Стадии, о которых пайплайн сообщил на шину, по порядку."""
        return [event.state.value for event in self.states]

    def event_names(self) -> list[str]:
        """Имена всех событий прохода — «партитура» одного запроса."""
        return [event.name for event in self.events]

    def replies(self) -> list[AssistantReplied]:
        """События «Айрис отвечает» прохода, по порядку."""
        return [event for event in self.events if isinstance(event, AssistantReplied)]

    def trace(self) -> TraceRecord:
        """Последний закрытый трейс."""
        return self.pipeline.traces()[-1]

    def wake(self, phrase: str = WAKE_PHRASE) -> None:
        """Сказать слово активации так, как это делает движок wake word."""
        self.bus.publish(WakeWordDetected(phrase=phrase, confidence=0.9))

    def spoke(self, *, duration_ms: int = SEGMENT_MS, reason: str = "silence") -> None:
        """Сообщить, что фраза закончилась, как это делает сегментатор."""
        self.bus.publish(SpeechEnded(duration_ms=duration_ms, reason=reason))

    def input_ready(self) -> None:
        """Аудиопроцесс применил последний контекст и получил чистый кадр."""
        context = next(c for c in reversed(self.audio_contexts) if "generation" in c)
        self.bus.publish(AudioInputReady(generation=int(str(context["generation"]))))

    def voice_stop(self) -> None:
        context = next(c for c in reversed(self.audio_contexts) if "generation" in c)
        self.bus.publish(
            VoiceStopDetected(generation=int(str(context["generation"])), confidence=0.95)
        )

    def voice_command(self, phrase: str = WAKE_PHRASE) -> None:
        """Отдельная команда после паузы: активация, чистый онсет, конец речи."""
        self.audio_clock.now += 1.0
        self.wake(phrase)
        if self.pipeline._audio_control is not None:
            self.input_ready()
        self.bus.publish(SpeechStarted())
        self.spoke()


def build(
    *,
    bus: EventBus | None = None,
    settings: Settings | None = None,
    stt: FakeStt | None = None,
    tts: FakeTts | None = None,
    actions: FakeActions | None = None,
    llm: LlmClient | None = None,
    history: FakeHistory | None = None,
    context: DialogContext | None = None,
    state: StateMachine | None = None,
    matcher: Matcher | None = None,
    phrases: FakePhrases | None = None,
    timeouts: PipelineTimeouts | None = None,
    runner: Runner = inline_runner,
) -> Rig:
    """Пайплайн на подставных узлах, подставных часах и ручном планировщике.

    ``llm``, ``context``, ``state`` и ``settings`` пробрасываются как есть:
    ``None`` для них — это осмысленная конфигурация («модель не настроена»,
    «контекст не подключён»), и половина тестов проверяет именно её.
    """
    bus = bus if bus is not None else EventBus()
    rig = Rig(
        bus=bus,
        pipeline=Pipeline(bus),  # переопределяется ниже, см. комментарий
        stt=stt if stt is not None else FakeStt(),
        tts=tts if tts is not None else FakeTts(),
        actions=actions if actions is not None else FakeActions(),
        phrases=phrases if phrases is not None else FakePhrases(),
        history=history if history is not None else FakeHistory(),
        scheduler=ManualScheduler(),
        clock=Clock(),
    )
    bus.subscribe(PipelineStateChanged, rig.states.append, weak=False)
    bus.subscribe(CancelRequested, rig.cancels.append, weak=False)
    bus.subscribe(Event, rig.events.append, weak=False)
    # Пайплайн создаётся после подписок, чтобы ни одно событие сборки не
    # проскочило мимо записи; поле в Rig перезаписывается, потому что dataclass
    # нужен раньше — на него ссылаются подставные узлы.
    rig.pipeline.close()
    rig.pipeline = Pipeline(
        bus,
        state=state,
        matcher=matcher if matcher is not None else library(),
        context=context,
        stt=rig.stt,
        tts=rig.tts,
        actions=rig.actions,
        llm=llm,
        phrase_source=rig.phrases,
        history=rig.history,
        settings=settings,
        timeouts=timeouts,
        scheduler=rig.scheduler,
        runner=runner,
        clock=rig.clock,
        audio_clock=rig.audio_clock,
        audio_control=rig.audio_contexts.append,
    )
    return rig


def pipeline_of(rig: Rig, **parts: object) -> Pipeline:
    """Второй пайплайн на той же шине, собранный ровно из перечисленных узлов.

    Нужен там, где проверяется отсутствие узла: «нет движка распознавания», «нет
    исполнителя действий». Через :func:`build` такое выражается только
    сентинелом, а через отдельный конструктор — списком того, что есть.
    """
    return Pipeline(
        rig.bus,
        runner=inline_runner,
        scheduler=rig.scheduler,
        clock=rig.clock,
        audio_clock=rig.audio_clock,
        **parts,  # type: ignore[arg-type]
    )


class TestUtteranceHandoff:
    """Целость PCM проверяется через публичные события и настоящий источник RPC."""

    @pytest.mark.parametrize("stage", ["listening", "recording", "handoff"])
    def test_mute_discards_incomplete_utterance_and_its_continuation(self, stage: str) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.wake()
        rig.input_ready()
        if stage != "listening":
            rig.bus.publish(SpeechStarted())
        if stage == "handoff":
            rig.bus.publish(SpeechEnded(segment_id=1, handoff_pending=True))
        rig.bus.publish(MicToggled(enabled=False))
        rig.bus.publish(MicToggled(enabled=True))
        rig.bus.publish(SpeechStarted())
        rig.bus.publish(SpeechEnded(segment_id=2))
        assert rig.pipeline.state is PipelineState.IDLE
        assert len(rig.cancels) == 1
        assert rig.stt.heard == []
        assert rig.actions.calls == 0
        rig.voice_command()
        assert len(rig.stt.heard) == 1
        assert rig.actions.calls == 1

    @pytest.mark.parametrize(
        "event",
        [
            MicToggled(enabled=False),
            SpeechEnded(reason="flush"),
            SpeechEnded(reason="max_length"),
        ],
    )
    def test_capture_interruption_after_complete_pcm_does_not_cancel_processing(
        self, event: Event
    ) -> None:
        queued: list[Callable[[], None]] = []
        rig = build(runner=queued.append)
        rig.stt.before = lambda: rig.bus.publish(event)
        rig.pipeline.attach()
        rig.voice_command()
        assert rig.pipeline.state is PipelineState.TRANSCRIBING
        queued.pop(0)()
        assert not queued
        assert len(rig.stt.heard) == 1
        assert rig.actions.calls == 1
        assert rig.cancels == []

    @pytest.mark.parametrize(
        "text,confidence", [("айрис", 0.9), ("", 0.9), ("а", 0.9), (PHRASE, 0.05)]
    )
    @pytest.mark.parametrize("interruption", ["mute", "flush", "max_length"])
    def test_interrupted_continuation_is_not_retried_after_name_stt(
        self,
        text: str,
        confidence: float,
        interruption: str,
    ) -> None:
        queued: list[Callable[[], None]] = []
        rig = build(
            stt=FakeStt(text=text, confidence=confidence),
            settings=settings_with(
                voice={"wake": {"continue_listening": False}, "stt": {"min_confidence": 0.4}}
            ),
            runner=queued.append,
        )

        def interrupt() -> None:
            assert rig.pipeline.state is PipelineState.TRANSCRIBING
            if len(rig.stt.heard) > 1:
                rig.stt.text = PHRASE
                rig.stt.confidence = 0.9
                return
            rig.bus.publish(SpeechStarted())
            rig.bus.publish(SpeechEnded(segment_id=2))
            rig.bus.publish(SpeechStarted())
            if interruption == "mute":
                rig.bus.publish(MicToggled(enabled=False))
                rig.bus.publish(MicToggled(enabled=True))
            else:
                rig.bus.publish(SpeechEnded(segment_id=3, reason=interruption))
            # Поздний endpoint из уже отменённого захвата тоже не продолжает запрос.
            rig.bus.publish(SpeechStarted())
            rig.bus.publish(SpeechEnded(segment_id=4))

        rig.stt.before = interrupt
        rig.pipeline.attach()
        rig.voice_command()
        # STT начинается после возврата из dispatch SpeechEnded: события внутри
        # transcribe доставляются до его результата, как при работе в потоке.
        queued.pop(0)()
        assert not queued
        assert len(rig.stt.heard) == 1
        assert rig.actions.calls == 0
        assert len(rig.cancels) == 1
        assert rig.pipeline.state is PipelineState.IDLE
        rig.stt.before = None
        rig.stt.text, rig.stt.confidence = PHRASE, 0.9
        rig.voice_command()
        queued.pop(0)()
        assert not queued
        assert len(rig.stt.heard) == 2
        assert rig.actions.calls == 1

    @pytest.mark.parametrize("text,actions", [("айрис", 0), (PHRASE, 1)])
    def test_lost_continuation_pcm_preserves_only_a_complete_command(
        self,
        text: str,
        actions: int,
    ) -> None:
        queued: list[Callable[[], None]] = []
        rig = build(stt=FakeStt(text=text), runner=queued.append)

        def lose_continuation() -> None:
            assert rig.pipeline.state is PipelineState.TRANSCRIBING
            rig.phrases.buffer = None
            rig.bus.publish(SpeechStarted())
            rig.bus.publish(SpeechEnded(segment_id=2))

        rig.stt.before = lose_continuation
        rig.pipeline.attach()
        rig.voice_command()
        queued.pop(0)()
        assert not queued
        assert len(rig.stt.heard) == 1
        assert rig.actions.calls == actions
        assert len(rig.cancels) == 1 - actions

    @pytest.mark.parametrize("offset", [-1600, 0, 1600])
    def test_overlap_gap_and_duplicate_are_resolved_once(self, offset: int) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.wake()
        rig.input_ready()
        first = speech()
        second = AudioBuffer(b"\x02\x00" * first.frames)
        start = first.frames + offset
        first_end = SpeechEnded(
            segment_id=1,
            start_position=0,
            end_position=first.frames,
            handoff_pending=True,
            handoff_replay=True,
        )
        rig.phrases.buffer = first
        rig.bus.publish(first_end)
        rig.bus.publish(first_end)
        assert rig.phrases.calls == 1
        assert rig.stt.heard == []
        rig.phrases.buffer = second
        rig.bus.publish(
            SpeechEnded(
                segment_id=2,
                start_position=start,
                end_position=start + second.frames,
                handoff_replay=True,
            )
        )
        expected = first.pcm + bytes(max(0, offset) * 2) + second.pcm[max(0, -offset) * 2 :]
        assert [a.pcm for a in rig.stt.heard] == [expected]
        assert rig.actions.calls == 1
        assert rig.phrases.calls == 2

    def test_real_worker_phrase_source_carries_the_current_request_scope(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock

        from ayris.audio.segmenter import EndReason, SpeechSegment
        from ayris.core.request_scope import current_scope
        from ayris.core.worker_speech import WorkerCaller, WorkerPhraseSource
        from ayris.workers.audio_worker import AudioWorker

        rig = build()
        rig.pipeline.attach()
        rig.wake()
        rig.input_ready()
        scope = rig.pipeline.scope
        audio = speech()
        worker = AudioWorker(
            SimpleNamespace(
                params={},
                logger=lambda: logging.getLogger("scoped-pcm-test"),
                emit=lambda *_args, **_kwargs: None,
            )
        )
        worker._input_scope = scope
        worker._on_speech_ended(
            SpeechSegment(
                audio.pcm,
                audio.sample_rate,
                0,
                0,
                SEGMENT_MS,
                EndReason.SILENCE,
            )
        )
        caller = Mock(spec=WorkerCaller)
        scopes = []

        def fetch(kind: str, method: str, params: JsonObject, **_kwargs: object) -> JsonObject:
            assert (kind, method) == ("audio", "segment")
            scopes.append(current_scope())
            return worker.segment(params)

        caller.call_sync.side_effect = fetch
        rig.pipeline._phrase_source = WorkerPhraseSource(caller)
        rig.bus.publish(SpeechEnded(segment_id=1, scope=scope))
        assert scopes == [scope]
        assert [a.pcm for a in rig.stt.heard] == [audio.pcm]
        assert rig.actions.calls == 1
        assert worker._segments == {}
        assert not current_scope().active

    def test_retry_waits_for_the_continuation_still_being_spoken(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        rig = build()
        rig.pipeline.attach()
        activation, first, second = speech(400), speech(700), speech(900)
        rig.phrases.buffer = activation
        work: list[Callable[[], None]] = []
        rig.pipeline._runner = work.append

        def transcribe(audio: AudioBuffer) -> TranscriptResult:
            rig.stt.heard.append(audio)
            if audio is activation:
                rig.phrases.buffer = first
                rig.bus.publish(SpeechStarted())
                rig.bus.publish(SpeechEnded(segment_id=2))
                rig.bus.publish(SpeechStarted())
                return TranscriptResult(text="Айрис", confidence=0.95, engine="mock")
            return TranscriptResult(text=PHRASE, confidence=0.95, engine="mock")

        monkeypatch.setattr(rig.stt, "transcribe", transcribe)
        rig.voice_command()
        # STT работает отдельно от доставки endpoint: вложенный publish у шины
        # ставится в очередь до возврата обработчика исходного SpeechEnded.
        work.pop(0)()
        assert rig.stt.heard == [activation]
        assert rig.actions.calls == 0
        rig.phrases.buffer = second
        rig.bus.publish(SpeechEnded(segment_id=3))
        work.pop(0)()
        assert [a.pcm for a in rig.stt.heard] == [activation.pcm, first.pcm + second.pcm]
        assert rig.actions.calls == 1

    def test_inline_stt_runs_without_holding_the_pipeline_lock(self) -> None:
        rig = build()
        acquired = threading.Event()

        def check_lock() -> None:
            def acquire() -> None:
                with rig.pipeline._lock:
                    acquired.set()

            thread = threading.Thread(target=acquire, daemon=True)
            thread.start()
            assert acquired.wait(2), "STT выполняется под pipeline lock"
            thread.join(2)

        rig.stt.before = check_lock
        rig.pipeline.attach()
        rig.voice_command()
        assert acquired.is_set()
        assert rig.actions.calls == 1

    @pytest.mark.parametrize("reason", ["flush", "max_length"])
    def test_incomplete_recording_never_reaches_stt_or_actions(self, reason: str) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.wake()
        rig.input_ready()
        rig.bus.publish(SpeechStarted())
        rig.spoke(reason=reason)
        assert rig.stt.heard == []
        assert rig.actions.calls == 0
        assert rig.tts.said == []
        assert rig.pipeline.state is PipelineState.IDLE

    def test_partial_is_visible_but_never_runs_an_action(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig = build()
        monkeypatch.setattr(
            rig.stt,
            "transcribe",
            lambda _audio: TranscriptResult(
                text=PHRASE,
                confidence=1.0,
                engine="streaming",
                partial=True,
            ),
        )
        rig.pipeline.attach()
        rig.voice_command()
        assert [(e.text, e.is_final) for e in rig.events if isinstance(e, TranscriptReady)] == [
            (PHRASE, False),
        ]
        assert rig.actions.calls == 0
        assert rig.tts.said == []
        assert rig.pipeline.state is PipelineState.IDLE

    def test_first_endpoint_keeps_its_limit_when_settings_change(self) -> None:
        rig = build(
            settings=settings_with(voice={"audio_input": {"endpoint_profile": "dictation"}})
        )
        rig.pipeline.attach()
        rig.wake()
        rig.input_ready()
        rig.phrases.buffer = speech(16_000)
        rig.bus.publish(SpeechEnded(segment_id=1, max_utterance_ms=120_000, handoff_pending=True))
        rig.pipeline.apply_settings(
            settings_with(voice={"audio_input": {"endpoint_profile": "command"}})
        )
        rig.phrases.buffer = speech(1000)
        rig.bus.publish(SpeechEnded(segment_id=2, max_utterance_ms=15_000))
        assert [a.duration_ms for a in rig.stt.heard] == [17_000]
        assert rig.actions.calls == 1

    def test_repeated_onsets_and_profile_changes_do_not_extend_the_active_deadline(self) -> None:
        rig = build(settings=Settings())
        rig.pipeline.attach()
        rig.wake()
        rig.input_ready()
        rig.bus.publish(SpeechStarted(recording_timeout_sec=31.2, endpoint_profile="normal"))
        active = tuple(h for h in rig.scheduler._pending if not h.cancelled)
        rig.pipeline.apply_settings(
            settings_with(voice={"audio_input": {"endpoint_profile": "dictation"}})
        )
        rig.bus.publish(SpeechStarted(recording_timeout_sec=121.8, endpoint_profile="dictation"))
        assert tuple(h for h in rig.scheduler._pending if not h.cancelled) == active
        rig.scheduler.fire_all()
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.stt.heard == []
        assert rig.actions.calls == 0


class Collect(logging.Handler):
    """Обработчик-список: на время теста единственный, поэтому без дублей."""

    def __init__(self, sink: list[logging.LogRecord]) -> None:
        super().__init__(level=logging.DEBUG)
        self.sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        self.sink.append(record)


def logs_of(name: str) -> Callable[[], Iterator[list[logging.LogRecord]]]:
    """Фикстура, ловящая записи одного логгера Ayris.

    ``caplog`` слушает корень интерпретатора, а ``setup_logging`` ставит
    ``propagate = False`` и на ``ayris``, и на ``ayris.pipeline`` — то есть
    утверждение о логе зависело бы от того, поднимал ли кто-то логирование
    раньше в прогоне. Свой обработчик прямо на нужном логгере, с выключенным на
    время теста подъёмом наверх, не зависит ни от того, ни от другого.
    """

    def fixture() -> Iterator[list[logging.LogRecord]]:
        logger = logging.getLogger(name)
        records: list[logging.LogRecord] = []
        handler = Collect(records)
        level, propagate = logger.level, logger.propagate
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.addHandler(handler)
        try:
            yield records
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)
            logger.propagate = propagate

    return fixture


pipeline_log = pytest.fixture(logs_of(PIPELINE_LOGGER_NAME))
ayris_log = pytest.fixture(logs_of(ROOT_LOGGER_NAME))


def said_in(records: list[logging.LogRecord]) -> list[str]:
    """Собранные сообщения, в порядке появления."""
    return [record.getMessage() for record in records]


class TestVoicePass:
    """Полный цикл: слово активации → запись → STT → NLU → действие → озвучка."""

    def test_state_sequence(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.stages() == [
            PipelineState.LISTENING.value,
            PipelineState.RECORDING.value,
            PipelineState.TRANSCRIBING.value,
            PipelineState.UNDERSTANDING.value,
            PipelineState.EXECUTING.value,
            PipelineState.RESPONDING.value,
            PipelineState.IDLE.value,
        ]

    def test_pass_ends_idle_without_a_session(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.pipeline.session_id == ""
        assert not rig.pipeline.busy

    def test_command_runs_with_its_slots(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.actions.calls == 1
        request = rig.actions.last
        assert request.command_id == 7
        assert request.slots == {"value": 50}
        assert request.phrase == PHRASE
        # Подтверждение просят только у повтора и у ответа на вопрос.
        assert not request.confirmed

    def test_answer_is_spoken_and_waited_for(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.tts.said == ["Готово."]
        assert rig.tts.handles[0].waited

    @pytest.mark.parametrize("address", ["айрид", "Айрид!"])
    def test_verified_wake_with_misheard_stt_address_keeps_the_command(self, address: str) -> None:
        raw = f"{address} {PHRASE}"
        rig = build(stt=FakeStt(text=raw))
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.actions.calls == 1
        assert rig.actions.last.phrase == PHRASE
        assert rig.actions.last.slots == {"value": 50}
        assert rig.trace().stt_raw == raw
        assert rig.trace().ok
        assert rig.tts.said == ["Готово."]
        assert [e.text for e in rig.events if isinstance(e, TranscriptReady)] == [PHRASE]

    @pytest.mark.parametrize(
        "address,raw,command",
        [
            ("айрис", "айриспроверка два", "проверка два"),
            ("айрис", "Айрискакая сегодня погода", "какая сегодня погода"),
            ("айрис", "привет Айрис50 процентов", "50 процентов"),
            ("аирис", "айирис проверка два", "проверка два"),
        ],
    )
    def test_confirmed_wake_separates_the_name_from_the_command(
        self, address: str, raw: str, command: str
    ) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), stt=FakeStt(text=raw), llm=llm)
        rig.pipeline.attach()

        rig.voice_command(address)

        assert llm.asked == command
        assert rig.trace().stt_raw == raw
        assert rig.trace().ok
        assert [e.text for e in rig.events if isinstance(e, TranscriptReady)] == [command]

    @pytest.mark.parametrize("entry", ["text", "ptt", "source", "unconfirmed"])
    @pytest.mark.parametrize(
        "raw", ["айриспроверка два", "айирис проверка два", "арис лежит на столе", "алис поёт"]
    )
    def test_text_is_preserved_without_a_confirmed_wake(self, entry: str, raw: str) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), stt=FakeStt(text=raw), llm=llm)
        rig.pipeline.attach()

        if entry == "text":
            rig.pipeline.run_text(raw)
        else:
            if entry == "unconfirmed":
                rig.bus.publish(WakeWordDetected(phrase=WAKE_PHRASE))
            else:
                rig.pipeline.activate(source=SOURCE_PTT if entry == "ptt" else WAKE_PHRASE)
            rig.pipeline.submit_audio(speech())

        assert llm.asked == raw
        assert rig.trace().ok
        if entry != "text":
            assert rig.trace().stt_raw == raw

    def test_confirmed_wake_does_not_strip_a_different_word_prefix(self) -> None:
        raw = "ириска лежит на столе"
        llm = FakeLlm()
        rig = build(settings=ai_only(), stt=FakeStt(text=raw), llm=llm)
        rig.pipeline.attach()

        rig.voice_command()

        assert llm.asked == raw
        assert rig.trace().stt_raw == raw

    def test_segment_reaches_recognition(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.phrases.calls == 1
        assert rig.stt.heard == [rig.phrases.buffer]

    def test_events_of_one_pass(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        names = rig.event_names()
        assert names.index(TranscriptReady.__name__) < names.index(IntentMatched.__name__)
        assert names.index(IntentMatched.__name__) < names.index(ActionStarted.__name__)
        assert names.index(ActionStarted.__name__) < names.index(ActionFinished.__name__)
        assert ActionFailed.__name__ not in names

    def test_every_event_carries_the_session(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        session_id = rig.trace().session_id
        tagged = [
            event
            for event in rig.events
            if isinstance(event, TranscriptReady | IntentMatched | ActionStarted | ActionFinished)
        ]
        assert tagged
        assert {event.request_id for event in tagged} == {session_id}

    def test_hotkey_activation_is_its_own_source(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command(PTT_PHRASE)

        assert rig.trace().source == SOURCE_PTT

    def test_two_passes_in_a_row(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()
        rig.voice_command()

        assert rig.actions.calls == 2
        assert len(rig.pipeline.traces()) == 2
        assert rig.pipeline.state is PipelineState.IDLE

    def test_submitted_audio_can_skip_the_bus(self) -> None:
        """Тесты и DevTools отдают фрагмент напрямую, минуя сегментатор."""
        rig = build()

        session_id = rig.pipeline.activate(source=SOURCE_PTT)
        assert rig.pipeline.submit_audio(speech()) == session_id
        assert rig.tts.said == ["Готово."]


class TestTextEntry:
    """``run_text`` — тот же пайплайн, начиная со стадии разбора."""

    def test_command_runs_without_audio(self) -> None:
        rig = build()

        result = rig.pipeline.run_text(PHRASE)

        assert result.ok
        assert result.command_id == 7
        assert result.spoken == "Готово."
        assert rig.stt.heard == []
        assert rig.phrases.calls == 0

    def test_states_start_at_understanding(self) -> None:
        rig = build()

        rig.pipeline.run_text(PHRASE)

        assert rig.stages() == [
            PipelineState.UNDERSTANDING.value,
            PipelineState.EXECUTING.value,
            PipelineState.RESPONDING.value,
            PipelineState.IDLE.value,
        ]

    def test_result_carries_a_frozen_trace(self) -> None:
        rig = build()

        result = rig.pipeline.run_text(PHRASE)

        assert result.trace is not None
        assert result.trace.source == SOURCE_TEXT
        assert result.trace.stt_raw == PHRASE
        assert result.trace.ok

    def test_empty_text_is_refused(self) -> None:
        rig = build()

        result = rig.pipeline.run_text("   ")

        assert result.outcome is ExecutionResult.ERROR
        assert result.error == "empty text"
        assert result.session_id == ""
        assert result.trace is None
        assert rig.tts.said == []
        assert rig.pipeline.traces() == ()

    def test_typed_command_outranks_a_voice_session(self) -> None:
        """Набранное в окне не может быть эхом, поэтому побеждает всегда."""
        rig = build()

        voice = rig.pipeline.activate(source=SOURCE_PTT)
        result = rig.pipeline.run_text(PHRASE)

        assert result.ok
        assert result.session_id != voice
        assert [record.outcome for record in rig.pipeline.traces()] == [
            ExecutionResult.CANCELLED,
            ExecutionResult.OK,
        ]
        assert rig.pipeline.state is PipelineState.IDLE

    def test_expired_queued_text_cannot_cancel_a_new_voice_request(self) -> None:
        rig = build()
        voice = rig.pipeline.activate(source=SOURCE_PTT)
        previous_stages = rig.stages()

        result = rig.pipeline.run_text(PHRASE, start_allowed=lambda: False)

        assert result.outcome is ExecutionResult.CANCELLED
        assert result.session_id == "" and result.trace is None
        assert rig.pipeline.state is PipelineState.LISTENING
        assert rig.stages() == previous_stages
        assert rig.cancels == [] and rig.tts.said == [] and rig.actions.calls == 0
        assert rig.pipeline.submit_audio(speech(), session_id=voice) == voice
        assert rig.tts.said == ["Готово."]

    def test_current_queued_text_uses_normal_request_and_cancellation(self) -> None:
        rig = build()
        voice = rig.pipeline.activate(source=SOURCE_PTT)

        result = rig.pipeline.run_text(PHRASE, start_allowed=lambda: True)

        assert result.ok and result.session_id != voice
        assert rig.tts.said == ["Готово."]
        assert [trace.outcome for trace in rig.pipeline.traces()] == [
            ExecutionResult.CANCELLED,
            ExecutionResult.OK,
        ]


class TestModes:
    """Три режима разбора из раздела 5.1 и заглушка модели."""

    @pytest.mark.parametrize(
        ("toggles", "expected"),
        [
            ({"fallback_to_llm": False}, NluMode.COMMANDS),
            ({"fallback_to_llm": True}, NluMode.HYBRID),
            ({"llm_understanding": True, "fallback_to_llm": False}, NluMode.HYBRID),
            ({"free_chat": True}, NluMode.AI),
            ({"free_chat": True, "fallback_to_llm": False}, NluMode.AI),
        ],
    )
    def test_mode_from_config(self, toggles: dict[str, bool], expected: NluMode) -> None:
        assert mode_from_config(settings_with(ai=toggles)) is expected

    def test_commands_only_says_the_command_was_not_found(self) -> None:
        rig = build(settings=commands_only(), llm=FakeLlm())

        result = rig.pipeline.run_text(UNKNOWN_PHRASE)

        assert rig.pipeline.mode is NluMode.COMMANDS
        assert result.outcome is ExecutionResult.UNMATCHED
        assert not result.matched
        assert rig.tts.said == [NOT_MATCHED_MESSAGE]
        assert rig.stages() == [PipelineState.UNDERSTANDING.value, PipelineState.IDLE.value]

    def test_commands_only_still_runs_a_known_command(self) -> None:
        rig = build(settings=commands_only())

        assert rig.pipeline.run_text(PHRASE).ok
        assert rig.actions.calls == 1

    def test_hybrid_matches_first(self) -> None:
        llm = FakeLlm()
        rig = build(settings=hybrid(), llm=llm)

        result = rig.pipeline.run_text(PHRASE)

        assert result.command_id == 7
        assert llm.prompts == []

    def test_hybrid_falls_back_to_the_model(self) -> None:
        llm = FakeLlm()
        rig = build(settings=hybrid(), llm=llm)

        result = rig.pipeline.run_text(UNKNOWN_PHRASE)

        assert rig.pipeline.mode is NluMode.HYBRID
        assert result.ok
        assert result.spoken == "Сегодня вторник."
        assert llm.asked == UNKNOWN_PHRASE
        assert rig.actions.calls == 0
        assert rig.trace().duration_of(Stage.LLM) == TICK_MS

    def test_ai_only_respects_explicit_library_assignments(self) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), llm=llm)

        result = rig.pipeline.run_text(PHRASE)

        assert rig.pipeline.mode is NluMode.AI
        assert result.command_id == 7
        assert llm.prompts == []
        assert rig.actions.calls == 1

    @pytest.mark.parametrize("settings", [hybrid(), ai_only()], ids=["hybrid", "ai"])
    def test_a_model_that_is_not_configured_says_so(self, settings: Settings) -> None:
        rig = build(settings=settings)

        result = rig.pipeline.run_text(UNKNOWN_PHRASE)

        assert rig.tts.said == [NOT_CONFIGURED_MESSAGE]
        assert result.outcome is ExecutionResult.ERROR
        assert result.error == "llm not configured"
        assert rig.pipeline.state is PipelineState.IDLE

    def test_an_empty_answer_is_a_miss(self) -> None:
        rig = build(settings=ai_only(), llm=FakeLlm(text="   "))

        result = rig.pipeline.run_text(UNKNOWN_PHRASE)

        assert result.outcome is ExecutionResult.UNMATCHED
        assert rig.tts.said == [NOT_MATCHED_MESSAGE]

    def test_the_model_gets_a_cancel_predicate(self) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), llm=llm)

        rig.pipeline.run_text(UNKNOWN_PHRASE)

        cancel = llm.cancels[-1]
        assert cancel is not None
        assert not cancel()

    def test_mode_changes_without_a_restart(self) -> None:
        rig = build(settings=commands_only(), llm=FakeLlm())
        assert rig.pipeline.mode is NluMode.COMMANDS

        rig.pipeline.apply_settings(ai_only())

        assert rig.pipeline.mode is NluMode.AI
        assert rig.pipeline.run_text(UNKNOWN_PHRASE).ok

    def test_mode_is_written_to_the_trace(self) -> None:
        rig = build(settings=ai_only(), llm=FakeLlm())

        rig.pipeline.run_text(UNKNOWN_PHRASE)

        assert rig.trace().mode == NluMode.AI.value


class TestGibberish:
    """Клавиатурный мусор получает короткий отклик, минуя модель."""

    def test_a_keyboard_mash_is_answered_without_the_model(self) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), llm=llm)

        result = rig.pipeline.run_text("фывп")

        assert result.ok
        assert result.spoken in GIBBERISH_QUIPS
        assert llm.prompts == []  # модель на шум не звали
        assert rig.trace().intent == "chat:gibberish"

    def test_a_real_reaction_still_reaches_the_model(self) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), llm=llm)

        rig.pipeline.run_text("нишево")

        assert llm.asked == "нишево"  # реплику-реакцию разбирает модель, не гейт

    def test_quips_rotate_so_a_run_does_not_repeat(self) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), llm=llm)

        first = rig.pipeline.run_text("фывп").spoken
        second = rig.pipeline.run_text("asdf").spoken

        assert first != second
        assert llm.prompts == []

    def test_a_typed_mash_in_commands_mode_is_untouched(self) -> None:
        """«Только команды» без ИИ не трогаем — там мусор и так короткое «не нашла»."""
        rig = build(settings=commands_only(), llm=FakeLlm())

        result = rig.pipeline.run_text("фывп")

        assert result.outcome is ExecutionResult.UNMATCHED
        assert rig.tts.said == [NOT_MATCHED_MESSAGE]


class TestSegment:
    """Фрагмент, которого нет, или который не стоило распознавать."""

    def test_a_rejected_segment_re_opens_the_window(self) -> None:
        """Короткий фрагмент после активации — ложный онсет (хвост слова или
        шум), а не фраза: окно переоткрывается, а не закрывается «не расслышала»,
        чтобы пользователь успел начать команду."""
        rig = build()
        rig.pipeline.attach()

        rig.wake()
        rig.spoke(duration_ms=90, reason="too_short")

        assert rig.tts.said == []
        assert rig.stt.heard == []
        assert rig.pipeline.state is PipelineState.LISTENING

    def test_the_real_phrase_arrives_after_a_false_onset(self) -> None:
        """После ложного онсета настоящая фраза в том же окне доходит до STT."""
        rig = build()
        rig.pipeline.attach()

        rig.wake()
        rig.spoke(duration_ms=90, reason="too_short")  # хвост слова активации
        rig.spoke()  # а теперь — реальная команда

        assert rig.actions.calls == 1
        assert rig.pipeline.state is PipelineState.IDLE

    @pytest.mark.parametrize("phrase", [WAKE_PHRASE, PTT_PHRASE])
    def test_constant_noise_eventually_gives_up(self, phrase: str) -> None:
        """Шум не крутит сессию вечно: после предела переоткрытий окно
        закрывается — тихо для слова активации, с фразой для PTT."""
        rig = build()
        rig.pipeline.attach()

        rig.wake(phrase)
        for _ in range(_MAX_FALSE_ONSET_REARMS + 1):
            rig.spoke(duration_ms=90, reason="too_short")

        assert rig.tts.said == ([NOT_HEARD_MESSAGE] if phrase == PTT_PHRASE else [])
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().error == "too_short"

    @pytest.mark.parametrize("phrase", [WAKE_PHRASE, PTT_PHRASE])
    def test_missing_buffer_ends_the_session(self, phrase: str) -> None:
        rig = build(phrases=FakePhrases.empty())
        rig.pipeline.attach()

        rig.voice_command(phrase)

        assert rig.tts.said == []
        assert rig.stt.heard == []
        assert rig.actions.calls == 0
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().error == "неполный PCM реплики"

    def test_audio_without_a_session_is_dropped(self) -> None:
        rig = build()

        assert rig.pipeline.submit_audio(speech()) == ""
        assert rig.stt.heard == []
        assert rig.pipeline.traces() == ()

    def test_empty_transcript_says_it_was_not_heard(self) -> None:
        rig = build(stt=FakeStt(text="  "))

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert rig.tts.said == [NOT_HEARD_MESSAGE]
        assert rig.actions.calls == 0
        assert rig.trace().outcome is ExecutionResult.ERROR

    def test_a_phrase_below_the_confidence_floor_is_dropped(self) -> None:
        rig = build(
            settings=settings_with(voice={"stt": {"min_confidence": 0.8}}),
            stt=FakeStt(confidence=0.4),
        )

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert rig.tts.said == [NOT_HEARD_MESSAGE]
        assert rig.trace().error == "confidence below threshold"

    def test_confidence_is_kept_when_no_floor_is_configured(self) -> None:
        rig = build(stt=FakeStt(confidence=0.05))

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert rig.actions.calls == 1


class TestVoiceMusicRegressions:
    """Живые границы: эхо, быстрое продолжение и фоновые команды плеера."""

    @staticmethod
    def dialogue() -> Rig:
        rig = build(settings=settings_with(voice={"wake": {"continue_listening": True}}))
        rig.pipeline.attach()
        return rig

    @staticmethod
    def music_event(rig: Rig, **changes: object) -> MusicCommandDetected:
        context = next(c for c in reversed(rig.audio_contexts) if "generation" in c)
        values = {"phrase": "дальше", "confidence": 0.95, "generation": context["generation"]}
        values.update(changes)
        return MusicCommandDetected(**values)

    def test_echo_that_ends_after_cooldown_does_not_become_a_followup(self) -> None:
        rig = self.dialogue()
        rig.tts.on_wait = lambda: rig.bus.publish(SpeechStarted())
        rig.voice_command()
        assert rig.pipeline.state is PipelineState.IDLE
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING

        rig.audio_clock.now += 2.0
        rig.spoke()  # Начало этой фразы пришлось на собственную озвучку.
        assert len(rig.stt.heard) == 1
        assert rig.actions.calls == 1
        assert rig.pipeline.state is PipelineState.LISTENING

        rig.tts.on_wait = None
        rig.bus.publish(SpeechStarted())
        rig.spoke()
        assert rig.actions.calls == 2

    def test_a_preview_finishing_while_detached_releases_the_gate(self) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.bus.publish(TtsStarted(text="Айрис", request_id="preview"))
        rig.pipeline.detach()
        rig.bus.publish(TtsFinished(request_id="preview"))
        rig.pipeline.attach()
        rig.wake()
        assert rig.pipeline.state is PipelineState.IDLE
        rig.audio_clock.now += 0.7
        rig.wake()
        assert rig.pipeline.state is PipelineState.LISTENING

    def test_overlapping_output_requests_keep_input_closed(self) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.bus.publish(TtsStarted(text="ответ", request_id="answer"))
        rig.bus.publish(TtsStarted(text="образец", request_id="preview"))
        rig.bus.publish(TtsFinished(request_id="answer"))
        rig.audio_clock.now += 2.0
        rig.wake()
        assert rig.pipeline.state is PipelineState.IDLE
        rig.bus.publish(TtsFinished(request_id="preview"))
        rig.voice_command()
        assert rig.actions.calls == 1

    def test_capture_gate_is_confirmed_before_say(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rig = build()
        original = rig.tts.say

        def say(text: str) -> Handle:
            assert rig.audio_contexts[-1] == {"wait": True}
            assert next(c for c in reversed(rig.audio_contexts) if "tts" in c)["tts"] is True
            return original(text)

        monkeypatch.setattr(rig.tts, "say", say)
        rig.pipeline.run_text(PHRASE)
        assert rig.tts.said
        assert rig.audio_contexts[-1]["tts"] is False

    def test_failed_capture_ack_suppresses_audio_and_allows_the_next_answer(self) -> None:
        rig = self.dialogue()

        def reject_wait(params: JsonObject) -> None:
            if params.get("wait"):
                raise RuntimeError("audio worker failed")
            rig.audio_contexts.append(params)

        rig.pipeline._audio_control = reject_wait
        rig.voice_command()
        assert rig.tts.said == []
        assert rig.actions.calls == 1
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.audio_contexts[-1]["tts"] is False

        rig.pipeline._audio_control = rig.audio_contexts.append
        rig.voice_command()
        assert len(rig.tts.said) == 1
        assert rig.actions.calls == 2
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING

    def test_late_pcm_from_a_cancelled_session_cannot_enter_a_new_one(self) -> None:
        rig = build()
        rig.pipeline.activate(source=SOURCE_PTT)
        previous_id = rig.pipeline.session_id
        rig.pipeline.cancel()
        rig.pipeline.activate(source=SOURCE_PTT)
        new_id = rig.pipeline.session_id
        assert previous_id != new_id
        rig.pipeline.submit_audio(speech(), session_id=previous_id)
        assert rig.stt.heard == []
        assert rig.pipeline.session_id == new_id
        assert rig.pipeline.state is PipelineState.LISTENING
        rig.pipeline.submit_audio(speech(), session_id=new_id)
        assert rig.actions.calls == 1

    def test_session_changed_while_fetching_pcm_does_not_inherit_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.wake()
        old_id = rig.pipeline.session_id

        def fetch(_self: Pipeline, _event: SpeechEnded) -> AudioBuffer:
            rig.pipeline.cancel()
            rig.pipeline.activate(source=SOURCE_PTT)
            return speech()

        monkeypatch.setattr(Pipeline, "_phrase_audio", fetch)
        rig.spoke()
        assert rig.pipeline.session_id not in ("", old_id)
        assert rig.stt.heard == []
        assert rig.actions.calls == 0

    @pytest.mark.parametrize("playing", [False, True])
    def test_music_context_distinguishes_playback_from_paused_shortcuts(
        self, playing: bool
    ) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.pipeline.music_state_changed(
            {"playing": playing, "paused": not playing, "track_id": "test"}
        )
        assert rig.audio_contexts[-1]["music"] is True
        assert rig.audio_contexts[-1]["music_playing"] is playing

        rig.wake()
        assert rig.pipeline.state is PipelineState.LISTENING
        assert rig.audio_contexts[-1]["music"] is False
        assert rig.audio_contexts[-1]["music_playing"] is playing

    def test_onset_before_wake_preserves_the_entire_command(self) -> None:
        rig = build(stt=FakeStt(text="айрис громкость 50"))
        rig.pipeline.attach()
        rig.bus.publish(SpeechStarted())
        rig.wake()
        assert rig.pipeline.state is PipelineState.RECORDING
        assert rig.scheduler.pending != (6.0,)
        rig.spoke()
        assert rig.stt.heard == [rig.phrases.buffer]
        assert rig.actions.calls == 1

    @pytest.mark.parametrize("during_transcription", [False, True])
    def test_verified_wake_replays_name_and_command_by_segment_id(
        self, monkeypatch: pytest.MonkeyPatch, during_transcription: bool
    ) -> None:
        """Задержка подтверждения имени не теряет следующую за ним команду."""
        from unittest.mock import Mock

        from ayris.core.worker_speech import WorkerCaller, WorkerPhraseSource
        from ayris.workers.audio_worker import translate_audio_event

        name, command = speech(400), speech()
        segments = {41: name, 42: command}
        fetched: list[int] = []

        def fetch(worker: str, method: str, params: JsonObject, **kwargs: object) -> JsonObject:
            assert (worker, method) == ("audio", "segment")
            segment_id = int(str(params["segment_id"]))
            fetched.append(segment_id)
            audio = segments.pop(segment_id)
            return {"available": True, "pcm": audio.pcm, "sample_rate": audio.sample_rate}

        caller = Mock(spec=WorkerCaller)
        caller.call_sync.side_effect = fetch
        rig = build()
        rig.pipeline.close()
        rig.pipeline = pipeline_of(
            rig,
            settings=settings_with(voice={"wake": {"continue_listening": False}}),
            stt=rig.stt,
            tts=rig.tts,
            actions=rig.actions,
            matcher=library(),
            history=rig.history,
            phrase_source=WorkerPhraseSource(caller),
        )

        def deliver(segment_id: int) -> None:
            event = translate_audio_event(
                "speech_ended",
                {
                    "segment_id": segment_id,
                    "duration_ms": 400 if segment_id == 41 else SEGMENT_MS,
                    "reason": "silence",
                    "after_wake": True,
                },
            )
            assert isinstance(event, SpeechEnded)
            rig.bus.publish(event)

        def recognize(audio: AudioBuffer) -> TranscriptResult:
            rig.stt.heard.append(audio)
            if audio == name and during_transcription:
                deliver(42)
            return TranscriptResult(
                text="Айрис" if audio == name else PHRASE,
                confidence=0.95,
                engine="mock",
                duration_ms=audio.duration_ms,
            )

        monkeypatch.setattr(rig.stt, "transcribe", recognize)
        rig.pipeline.attach()
        try:
            deliver(41)
            deliver(42)
            assert fetched == []  # До подтверждения обращения речь не уходит в STT.
            event = translate_audio_event("wake_word", {"phrase": "айрис", "score": 0.9})
            assert isinstance(event, WakeWordDetected)
            rig.bus.publish(event)
            session_id = rig.pipeline.session_id
            deliver(41)
            if not during_transcription:
                assert rig.pipeline.state is PipelineState.LISTENING
                assert rig.tts.said == []
                deliver(42)
            assert fetched == [41, 42]
            assert rig.stt.heard == [name, command]
            assert rig.actions.calls == 1
            assert rig.tts.said == ["Готово."]
            assert rig.pipeline.state is PipelineState.IDLE
            assert len(rig.pipeline.traces()) == 1
            assert rig.trace().session_id == session_id
            assert rig.trace().ok
        finally:
            rig.pipeline.close()

    @pytest.mark.parametrize(
        "text,confidence",
        [
            ("Айрис", 0.95),
            ("", 0.0),
            ("шум", 0.2),
            ("е", 0.95),
            ("е", 0.0),
            ("...", 0.95),
            ("?!", 0.95),
            ("Айрис, е", 0.95),
        ],
    )
    def test_split_activation_waits_silently_for_the_command(
        self, text: str, confidence: float
    ) -> None:
        llm = FakeLlm("Открываю настройки Bluetooth.")
        rig = build(
            settings=settings_with(
                voice={"wake": {"continue_listening": False}, "stt": {"min_confidence": 0.8}}
            ),
            stt=FakeStt(text=text, confidence=confidence),
            llm=llm,
        )
        rig.pipeline.attach()
        rig.voice_command()
        session_id = rig.pipeline.session_id
        assert session_id
        assert rig.pipeline.state is PipelineState.LISTENING
        assert rig.pipeline.traces() == ()
        assert rig.history.rows == []
        assert rig.tts.said == []
        assert rig.scheduler.pending == (6.0,)
        assert not any(isinstance(event, TranscriptReady) for event in rig.events)
        assert llm.prompts == []

        rig.stt.text, rig.stt.confidence = PHRASE, 0.95
        rig.bus.publish(SpeechStarted())
        rig.spoke()
        assert rig.actions.calls == 1
        assert len(rig.pipeline.traces()) == 1
        assert rig.trace().session_id == session_id
        assert rig.trace().ok

    @pytest.mark.parametrize("text", ["Айрис", "", "е", "?!"])
    def test_repeated_empty_activations_are_bounded(self, text: str) -> None:
        rig = build(stt=FakeStt(text=text))
        rig.pipeline.attach()
        rig.wake()
        for _ in range(_MAX_FALSE_ONSET_REARMS + 1):
            rig.bus.publish(SpeechStarted())
            rig.spoke()
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.tts.said == []
        assert len(rig.pipeline.traces()) == 1
        assert rig.trace().outcome is ExecutionResult.ERROR
        assert rig.scheduler.pending == ()

    @pytest.mark.parametrize("text", ["7", "да"])
    def test_short_valid_answers_reach_understanding(self, text: str) -> None:
        rig = build(stt=FakeStt(text=text))
        rig.pipeline.attach()
        rig.voice_command()
        assert [e.text for e in rig.events if isinstance(e, TranscriptReady)] == [text]

    def test_one_letter_answer_to_a_pending_question_is_kept(self) -> None:
        context = DialogContext()
        context.set_pending(
            PendingRequest(
                kind=PendingKind.SLOT,
                question="Какую букву?",
                command_id=7,
                slot="letter",
                slot_type="str",
            )
        )
        rig = build(stt=FakeStt(text="е"), context=context)
        rig.pipeline.attach()
        rig.voice_command()
        assert [e.text for e in rig.events if isinstance(e, TranscriptReady)] == ["е"]
        assert rig.actions.calls == 1
        assert rig.actions.seen[-1].slots == {"letter": "е"}
        assert context.pending() is None

    @pytest.mark.parametrize("typed", [False, True])
    def test_a_deliberate_one_letter_input_is_not_discarded(self, typed: bool) -> None:
        llm = FakeLlm("Буква е.")
        rig = build(settings=ai_only(), stt=FakeStt(text="е"), llm=llm)
        if typed:
            rig.pipeline.run_text("е")
        else:
            rig.pipeline.activate(source=SOURCE_PTT)
            rig.pipeline.submit_audio(speech())
        assert llm.asked == "е"
        assert rig.tts.said == ["Буква е."]

    @pytest.mark.parametrize(
        "address",
        [
            "айрит",
            "айрист",
            "айрыс",
            "айрет",
            "айри",
            "Ayris",
            "Айрис!",
            "айлис",
            "хайрис",
            "хайлис",
            "айлиса",
        ],
    )
    def test_typed_address_is_an_activation_not_an_app_name(self, address: str) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), llm=llm)
        result = rig.pipeline.run_text(address)
        assert result.ok
        assert result.spoken == "Я здесь, слушаю."
        assert rig.actions.calls == 0
        assert llm.prompts == []

    @pytest.mark.parametrize("ends_during_stt", [False, True])
    def test_command_spoken_while_wake_word_is_transcribed_is_kept(
        self, monkeypatch: pytest.MonkeyPatch, ends_during_stt: bool
    ) -> None:
        rig = build()
        rig.pipeline.attach()
        activation, command = speech(300), speech(1200)
        rig.phrases.buffer = activation

        def transcribe(audio: AudioBuffer) -> TranscriptResult:
            rig.stt.heard.append(audio)
            if audio is activation:
                rig.phrases.buffer = command
                rig.bus.publish(SpeechStarted())
                if ends_during_stt:
                    rig.spoke()
                return TranscriptResult(text="Айрис", confidence=0.95, engine="fake")
            return TranscriptResult(text=PHRASE, confidence=0.95, engine="fake")

        monkeypatch.setattr(rig.stt, "transcribe", transcribe)
        rig.voice_command()
        if not ends_during_stt:
            assert rig.pipeline.state is PipelineState.RECORDING
            rig.spoke()
        assert rig.stt.heard == [activation, command]
        assert rig.actions.calls == 1
        assert len(rig.pipeline.traces()) == 1

    def test_starting_music_closes_an_existing_followup(self) -> None:
        rig = self.dialogue()
        rig.voice_command()
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING
        rig.pipeline.music_state_changed({"playing": True, "track_id": "1"})
        assert rig.pipeline.state is PipelineState.IDLE
        rig.audio_clock.now += 2.0
        rig.bus.publish(SpeechStarted())
        rig.spoke()
        assert rig.actions.calls == 1

    @staticmethod
    def music_gateway(
        rig: Rig, monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[str, dict[str, object]]]:
        from collections.abc import Mapping

        from ayris.nlu.context import ContextObject, ContextSnapshot, ObjectKind
        from ayris.nlu.fast_commands import FastCommands
        from ayris.nlu.llm.tools import ActionReply
        from ayris.nlu.slot_types import SlotContext

        calls: list[tuple[str, dict[str, object]]] = []

        class Gateway:
            def run_action(
                self,
                name: str,
                params: Mapping[str, object],
                *,
                request_id: str,
                cancel: Callable[[], bool],
            ) -> ActionReply:
                assert request_id and not cancel()
                assert name in {"MusicCommand", "YMNext", "YMPause"}
                calls.append((name, dict(params)))
                spoken = "Включаю музыку." if name == "MusicCommand" else "Следующий трек."
                return ActionReply(
                    ok=True, spoken=spoken, data={"speak_aloud": name == "MusicCommand"}
                )

        class Provider:
            def targets(
                self, kind: str, query: str, snapshot: ContextSnapshot
            ) -> tuple[ContextObject, ...]:
                if kind != "player":
                    return ()
                assert query in {"next", "pause"}
                return (
                    ContextObject(
                        kind=ObjectKind.PLAYER,
                        name="Яндекс Музыка",
                        value="builtin:ym:1",
                        at=snapshot.at,
                        source="builtin:ym",
                        verified=True,
                        params={"player_id": "builtin:ym:1"},
                        profile_id=snapshot.profile_id,
                    ),
                )

            def slot_context(self, snapshot: ContextSnapshot) -> SlotContext:
                return SlotContext(now=snapshot.at)

        monkeypatch.setattr(rig.pipeline, "_gateway", Gateway())
        monkeypatch.setattr(rig.pipeline, "_fast_commands", FastCommands(Provider()))
        monkeypatch.setattr(
            "ayris.actions.media.ym_player.get_ym_player",
            lambda: pytest.fail("Пайплайн обратился к плееру в обход шлюза"),
        )
        return calls

    def test_music_request_never_opens_a_followup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        llm = FakeLlm()
        rig = build(
            settings=settings_with(
                ai={"fallback_to_llm": True},
                voice={"wake": {"continue_listening": True}},
            ),
            llm=llm,
        )
        rig.pipeline.attach()
        calls = self.music_gateway(rig, monkeypatch)
        rig.stt.text = "включи музыку"
        rig.voice_command()
        assert calls == [("MusicCommand", {"phrase": "включи музыку", "allow_search": True})]
        assert llm.prompts == []
        assert rig.tts.said == ["Включаю музыку."]
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()
        assert rig.trace().intent == "media"

    @pytest.mark.parametrize("rejected", [False, True])
    def test_false_wake_during_music_silently_restores_shortcuts(
        self, monkeypatch: pytest.MonkeyPatch, rejected: bool
    ) -> None:
        llm = FakeLlm()
        rig = build(settings=settings_with(voice={"wake": {"continue_listening": True}}), llm=llm)
        calls = self.music_gateway(rig, monkeypatch)
        rig.pipeline.attach()
        rig.stt.text = ""
        rig.pipeline.music_state_changed({"playing": True, "track_id": "1"})
        rig.wake()
        for _ in range(_MAX_FALSE_ONSET_REARMS + 1):
            rig.bus.publish(SpeechStarted())
            if rejected:
                rig.spoke(duration_ms=90, reason="too_short")
            else:
                rig.spoke()

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()
        assert rig.tts.said == []
        assert rig.actions.calls == 0
        assert llm.prompts == []
        assert calls == []

        rig.bus.publish(self.music_event(rig))
        assert calls == [("YMNext", {"player_id": "builtin:ym:1"})]
        assert rig.tts.said == []
        assert rig.pipeline.state is PipelineState.IDLE

    def test_shortcut_is_one_silent_action_without_a_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig = self.dialogue()
        calls = self.music_gateway(rig, monkeypatch)
        rig.pipeline.music_state_changed({"playing": True, "track_id": "1"})
        rig.bus.publish(self.music_event(rig))
        rig.bus.publish(SpeechStarted())
        rig.spoke()
        assert calls == [("YMNext", {"player_id": "builtin:ym:1"})]
        assert rig.stt.heard == []
        assert rig.tts.said == []
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.pipeline.traces() == ()
        assert [reply.text for reply in rig.replies()] == ["Следующий трек."]

    def test_voice_stop_pauses_music_when_idle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rig = self.dialogue()
        calls = self.music_gateway(rig, monkeypatch)
        rig.pipeline.music_state_changed({"playing": True, "track_id": "1"})
        rig.voice_stop()
        assert calls == [("YMPause", {"player_id": "builtin:ym:1"})]
        assert not rig.tts.said and not rig.stt.heard
        assert rig.pipeline.state is PipelineState.IDLE

    def test_shortcut_expiring_inside_gateway_preserves_cancelled_outcome(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from collections.abc import Mapping
        from datetime import UTC, datetime, timedelta

        from ayris.nlu.llm.tools import ActionReply

        now = [datetime(2026, 11, 9, tzinfo=UTC)]
        context = DialogContext(clock=lambda: now[0], window_probe=lambda: None)
        rig = build(context=context)
        rig.pipeline.attach()
        self.music_gateway(rig, monkeypatch)
        checked: list[bool] = []

        class Gateway:
            def run_action(
                self,
                name: str,
                params: Mapping[str, object],
                *,
                request_id: str,
                cancel: Callable[[], bool],
            ) -> ActionReply:
                assert name == "YMNext" and params == {"player_id": "builtin:ym:1"}
                assert request_id and not cancel()
                now[0] += timedelta(minutes=2)
                checked.append(cancel())
                assert checked == [True], "Истёкшая цель дошла бы до побочного эффекта"
                return ActionReply(ok=False, outcome=ExecutionResult.CANCELLED)

        monkeypatch.setattr(rig.pipeline, "_gateway", Gateway())
        rig.pipeline.music_state_changed({"playing": True, "track_id": "1"})
        rig.bus.publish(self.music_event(rig))
        assert checked == [True]
        assert rig.pipeline.measurements()[-1]["outcome"] == ExecutionResult.CANCELLED.value
        assert rig.tts.said == []
        assert rig.replies() == []
        assert rig.pipeline.state is PipelineState.IDLE

    @pytest.mark.parametrize(
        "case", ["old_track", "stopped", "tts", "tail", "dialogue", "low", "nan"]
    )
    def test_stale_or_unsafe_shortcuts_do_nothing(
        self, monkeypatch: pytest.MonkeyPatch, case: str
    ) -> None:
        rig = self.dialogue()
        calls = self.music_gateway(rig, monkeypatch)
        rig.pipeline.music_state_changed({"playing": True, "track_id": "1"})
        event = self.music_event(rig)
        if case == "old_track":
            rig.pipeline.music_state_changed({"playing": True, "track_id": "2"})
        elif case == "stopped":
            rig.pipeline.music_state_changed({"playing": False, "paused": False, "track_id": "1"})
        elif case in ("tts", "tail"):
            rig.bus.publish(TtsStarted(text="дальше", request_id="speech"))
            if case == "tail":
                rig.bus.publish(TtsFinished(request_id="speech"))
            event = self.music_event(rig)
        elif case == "dialogue":
            rig.wake()
            event = self.music_event(rig)
        else:
            event = self.music_event(rig, confidence=float("nan") if case == "nan" else 0.5)
        rig.bus.publish(event)
        assert calls == []
        assert rig.tts.said == []

    def test_only_one_shortcut_can_wait_for_execution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        queued: list[Callable[[], None]] = []
        rig = self.dialogue()
        calls = self.music_gateway(rig, monkeypatch)
        rig.pipeline._runner = queued.append
        rig.pipeline.music_state_changed({"playing": True, "track_id": "1"})
        event = self.music_event(rig)
        rig.bus.publish(event)
        rig.bus.publish(event)
        assert len(queued) == 1
        rig.wake()  # Новая адресованная фраза отменяет устаревшую фоновую команду.
        queued.pop()()
        assert calls == []
        rig.pipeline.cancel()
        rig.bus.publish(self.music_event(rig))
        queued.pop()()
        assert calls == [("YMNext", {"player_id": "builtin:ym:1"})]


class TestCancel:
    """«Отмена» на любой стадии: назад в ожидание, без остатков сессии."""

    @pytest.mark.parametrize(
        "stage",
        [
            PipelineState.LISTENING,
            PipelineState.RECORDING,
            PipelineState.TRANSCRIBING,
            PipelineState.EXECUTING,
            PipelineState.RESPONDING,
        ],
    )
    def test_voice_stop_aborts_the_active_turn(self, stage: PipelineState) -> None:
        work: list[Callable[[], None]] = []
        rig = build(runner=work.append)
        rig.pipeline.attach()

        def stop() -> None:
            assert rig.pipeline.state is stage
            rig.voice_stop()

        rig.wake()
        if stage is PipelineState.LISTENING:
            stop()
        else:
            rig.bus.publish(SpeechStarted())
            if stage is PipelineState.RECORDING:
                stop()
            else:
                if stage is PipelineState.TRANSCRIBING:
                    rig.stt.before = stop
                elif stage is PipelineState.EXECUTING:
                    rig.actions.before = stop
                else:
                    rig.tts.on_wait = stop
                rig.spoke()
                work.pop()()

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().outcome is ExecutionResult.CANCELLED
        assert [event.reason for event in rig.cancels] == [VOICE_STOP_REASON]
        assert not rig.cancels[0].scope.active
        if stage is PipelineState.RESPONDING:
            assert rig.tts.handles[0].cancelled
            rig.input_ready()
        else:
            assert not rig.tts.said
        rig.wake()
        assert rig.pipeline.state is PipelineState.LISTENING

    def test_voice_stop_cancels_the_model_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), llm=llm)
        rig.pipeline.attach()
        cancelled: list[bool] = []

        def complete(*_args: object, cancel: Callable[[], bool], **_kwargs: object) -> LlmResponse:
            assert not cancel()
            rig.voice_stop()
            cancelled.append(cancel())
            return LlmResponse(text="Старый ответ", engine=llm.name)

        monkeypatch.setattr(llm, "complete", complete)
        result = rig.pipeline.run_text(UNKNOWN_PHRASE)

        assert cancelled == [True]
        assert result.outcome is ExecutionResult.CANCELLED
        assert [event.reason for event in rig.cancels] == [VOICE_STOP_REASON]
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.tts.said == []

    def test_voice_stop_ignores_old_context_and_closes_followup(self) -> None:
        rig = build(settings=settings_with(voice={"wake": {"continue_listening": True}}))
        rig.pipeline.attach()
        generation = rig.pipeline._music_generation
        rig.voice_command()
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING
        rig.bus.publish(VoiceStopDetected(generation=generation, confidence=0.95))
        assert rig.pipeline.state is PipelineState.LISTENING
        rig.voice_stop()
        assert rig.pipeline.state is PipelineState.IDLE
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.IDLE

    def test_stt_fallback_treats_standalone_voice_stop_as_cancel(self) -> None:
        rig = build(stt=FakeStt(text="Стоп."), llm=FakeLlm())
        rig.pipeline.attach()
        rig.voice_command()
        assert rig.trace().outcome is ExecutionResult.CANCELLED
        assert [event.reason for event in rig.cancels] == [VOICE_STOP_REASON]
        assert not rig.cancels[0].scope.active
        assert not rig.tts.said and not rig.actions.calls

    def test_cancel_while_listening(self) -> None:
        rig = build()

        rig.pipeline.activate(source=SOURCE_PTT)
        assert rig.pipeline.cancel(reason="кнопка")

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.pipeline.session_id == ""
        assert rig.tts.said == []
        assert rig.trace().outcome is ExecutionResult.CANCELLED
        assert rig.trace().error == "кнопка"

    def test_cancel_during_recognition(self) -> None:
        rig = build()
        rig.stt.before = lambda: rig.pipeline.cancel(reason="кнопка")

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert rig.stages()[-1] == PipelineState.IDLE.value
        assert rig.actions.calls == 0
        assert rig.tts.said == []
        assert rig.trace().outcome is ExecutionResult.CANCELLED

    def test_cancel_during_understanding(self) -> None:
        rig = build()
        rig.pipeline.set_matcher(
            CancellingMatcher(library(), lambda: rig.pipeline.cancel(reason="кнопка"))
        )

        result = rig.pipeline.run_text(PHRASE)

        assert result.outcome is ExecutionResult.CANCELLED
        assert PipelineState.EXECUTING.value not in rig.stages()
        assert rig.actions.calls == 0

    def test_cancel_during_the_action(self) -> None:
        rig = build(actions=FakeActions())
        rig.actions.before = lambda: rig.pipeline.cancel(reason="кнопка")

        result = rig.pipeline.run_text(PHRASE)

        assert result.outcome is ExecutionResult.CANCELLED
        assert rig.tts.said == []
        assert rig.stages()[-1] == PipelineState.IDLE.value

    def test_cancel_during_speech_stops_the_sound(self) -> None:
        rig = build(tts=FakeTts())
        rig.tts.on_wait = lambda: rig.pipeline.cancel(reason="кнопка")

        result = rig.pipeline.run_text(PHRASE)

        assert rig.tts.handles[0].cancelled
        assert result.outcome is ExecutionResult.CANCELLED

    def test_cancel_arrives_as_an_event(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.bus.publish(CancelRequested(reason="кнопка"))

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().outcome is ExecutionResult.CANCELLED

    def test_the_pipelines_own_cancel_does_not_come_back(self) -> None:
        """Иначе barge-in закрыл бы сессию, которую сам только что открыл."""
        rig = build()
        rig.pipeline.attach()

        session_id = rig.pipeline.activate(source=SOURCE_PTT)
        rig.bus.publish(CancelRequested(reason=CANCEL_REASON_BARGE_IN))

        assert rig.pipeline.session_id == session_id
        assert rig.pipeline.state is PipelineState.LISTENING

    def test_cancel_with_nothing_in_flight(self) -> None:
        rig = build()

        assert not rig.pipeline.cancel(reason="кнопка")
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.pipeline.traces() == ()

    def test_a_cancel_phrase_cancels(self) -> None:
        rig = build(context=DialogContext(window_probe=lambda: None, autosave=False))

        result = rig.pipeline.run_text("отмена")

        assert result.outcome is ExecutionResult.CANCELLED
        assert [event.reason for event in rig.cancels] == [CANCEL_REASON]
        assert rig.actions.calls == 0
        assert rig.pipeline.state is PipelineState.IDLE

    def test_no_session_leaks_after_a_cancel(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.cancel(reason="кнопка")
        rig.voice_command()

        assert rig.actions.calls == 1
        assert rig.pipeline.state is PipelineState.IDLE
        assert [record.outcome for record in rig.pipeline.traces()] == [
            ExecutionResult.CANCELLED,
            ExecutionResult.OK,
        ]


class TestRequestOwnership:
    """Старое завершение не меняет новую реплику; порядок задают события теста."""

    @pytest.mark.parametrize("node", ["stt", "action", "llm"])
    def test_cancel_then_new_request_ignores_late_result(
        self, node: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only() if node == "llm" else None, llm=llm)
        scopes: list[RequestScope] = []

        def replace_request() -> None:
            scopes.append(rig.pipeline.scope)
            assert rig.pipeline.cancel(reason="отмена A")
            rig.pipeline.activate(source=SOURCE_PTT)
            scopes.append(rig.pipeline.scope)

        if node == "stt":
            rig.stt.before = replace_request
            rig.pipeline.activate(source=SOURCE_PTT)
            rig.pipeline.submit_audio(speech())
        elif node == "action":
            rig.actions.before = replace_request
            assert rig.pipeline.run_text(PHRASE).outcome is ExecutionResult.CANCELLED
        else:

            def late_answer(*args: object, **kwargs: object) -> LlmResponse:
                replace_request()
                return LlmResponse(text="Старый ответ", engine="fake")

            monkeypatch.setattr(llm, "complete", late_answer)
            assert rig.pipeline.run_text(UNKNOWN_PHRASE).outcome is ExecutionResult.CANCELLED

        assert scopes[1].generation > scopes[0].generation
        assert rig.pipeline.scope == scopes[1]
        assert rig.pipeline.state is PipelineState.LISTENING
        assert len(rig.pipeline.traces()) == 1
        assert rig.trace().outcome is ExecutionResult.CANCELLED
        assert rig.tts.said == []
        assert rig.replies() == []
        rig.pipeline.close()

    @pytest.mark.parametrize("start_next", [False, True])
    def test_cancelled_speech_cannot_start_late(self, start_next: bool) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.pipeline.activate(source=SOURCE_PTT)
        old_scope = rig.pipeline.scope
        rig.pipeline.cancel()
        if start_next:
            rig.pipeline.activate(source=SOURCE_PTT)
        expected_scope = rig.pipeline.scope
        rig.bus.publish(TtsStarted(text="Старый ответ", request_id="A", scope=old_scope))

        assert rig.pipeline.audio_output_state is AudioOutputState.IDLE
        assert rig.pipeline.visual_state is not AssistantState.SPEAKING
        assert rig.pipeline.scope == expected_scope
        rig.pipeline.close()

    def test_late_and_duplicate_finish_do_not_stop_new_speech(self) -> None:
        rig = build()
        rig.pipeline.activate(source=SOURCE_PTT)
        old_scope = rig.pipeline.scope
        rig.bus.publish(TtsStarted(text="A", request_id="A", scope=old_scope))
        rig.pipeline.cancel()
        rig.pipeline.activate(source=SOURCE_PTT)
        new_scope = rig.pipeline.scope
        rig.bus.publish(TtsStarted(text="B", request_id="B", scope=new_scope))

        rig.bus.publish(TtsFinished(request_id="A", scope=old_scope))
        rig.bus.publish(TtsFinished(request_id="A", scope=old_scope))
        rig.bus.publish(TtsFinished(request_id="B", scope=old_scope))
        assert rig.pipeline.audio_output_state is AudioOutputState.PLAYING
        assert rig.pipeline.scope == new_scope
        rig.bus.publish(TtsFinished(request_id="B", scope=new_scope))
        assert rig.pipeline.audio_output_state is AudioOutputState.IDLE
        rig.pipeline.close()

    @pytest.mark.parametrize("outcome", [ExecutionResult.OK, ExecutionResult.ERROR])
    def test_command_waits_for_its_first_completion(self, outcome: ExecutionResult) -> None:
        rig = build(bus=EventBus(thread_id=None))
        rig.pipeline.close()
        rig.pipeline = pipeline_of(rig, matcher=library(), wait_for_commands=True, tts=rig.tts)
        executing = threading.Event()
        rig.bus.subscribe(
            PipelineStateChanged,
            lambda event: executing.set() if event.state is PipelineState.EXECUTING else None,
            weak=False,
        )
        results: list[PipelineResult] = []
        worker = threading.Thread(target=lambda: results.append(rig.pipeline.run_text(PHRASE)))
        worker.start()
        try:
            assert executing.wait(3)
            scope = rig.pipeline.scope
            rig.bus.publish(
                CommandCompleted(
                    request_id=scope.session_id,
                    result=ExecutionResult.OK,
                    scope=RequestScope(scope.session_id, scope.generation - 1),
                )
            )
            assert rig.pipeline.state is PipelineState.EXECUTING
            assert results == []
            rig.bus.publish(
                CommandCompleted(
                    request_id=scope.session_id,
                    result=outcome,
                    error="ошибка" if outcome is ExecutionResult.ERROR else "",
                    scope=scope,
                )
            )
            rig.bus.publish(
                CommandCompleted(
                    request_id=scope.session_id,
                    result=ExecutionResult.CANCELLED,
                    scope=scope,
                )
            )
            worker.join(3)
            assert not worker.is_alive()
            assert len(results) == 1
            assert results[0].outcome is outcome
            assert len(rig.pipeline.traces()) == 1
        finally:
            rig.pipeline.cancel()
            worker.join(3)
            rig.pipeline.close()

    def test_overlapping_confirmations_and_late_close_keep_current_stage(self) -> None:
        rig = build()

        def ask_then_replace() -> None:
            old = rig.pipeline.scope
            for key in ("one", "one", "two"):
                rig.bus.publish(
                    ConfirmationWaiting(
                        request_id=old.session_id,
                        confirmation_id=key,
                        scope=old,
                    )
                )
            assert rig.pipeline.state is PipelineState.CONFIRMING
            rig.bus.publish(
                ConfirmationWaiting(
                    active=False,
                    request_id=old.session_id,
                    confirmation_id="one",
                    scope=old,
                )
            )
            assert rig.pipeline.state is PipelineState.CONFIRMING
            rig.bus.publish(
                ConfirmationWaiting(
                    active=False,
                    request_id=old.session_id,
                    confirmation_id="two",
                    scope=old,
                )
            )
            assert rig.pipeline.state is PipelineState.EXECUTING
            rig.pipeline.cancel()
            rig.pipeline.activate(source=SOURCE_PTT)
            new = rig.pipeline.scope
            rig.bus.publish(
                ConfirmationWaiting(
                    active=False,
                    request_id=old.session_id,
                    confirmation_id="two",
                    scope=old,
                )
            )
            rig.bus.publish(CommandCompleted(request_id=old.session_id, scope=old))
            assert rig.pipeline.scope == new
            assert rig.pipeline.state is PipelineState.LISTENING

        rig.actions.before = ask_then_replace
        assert rig.pipeline.run_text(PHRASE).outcome is ExecutionResult.CANCELLED
        assert rig.tts.said == []
        rig.pipeline.close()

    def test_resume_needs_fresh_audio_ready_and_does_not_revive_request(self) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.pipeline.activate(source=SOURCE_PTT)
        rig.input_ready()
        old_scope = rig.pipeline.scope
        old_generation = int(str(rig.audio_contexts[-1]["generation"]))
        assert rig.pipeline.visual_state is AssistantState.LISTENING

        rig.bus.publish(SystemSuspending())
        assert rig.pipeline.audio_input_state is AudioInputState.DISABLED
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().outcome is ExecutionResult.CANCELLED
        rig.bus.publish(SystemResumed())
        assert rig.pipeline.audio_input_state is AudioInputState.WAITING
        rig.bus.publish(AudioInputReady(generation=old_generation))
        assert rig.pipeline.audio_input_state is AudioInputState.WAITING
        rig.bus.publish(TtsStarted(text="старый ответ", request_id="old", scope=old_scope))
        assert rig.pipeline.audio_output_state is AudioOutputState.IDLE
        rig.input_ready()
        assert rig.pipeline.audio_input_state is AudioInputState.READY
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()
        rig.pipeline.close()


class TestBargeIn:
    """Ровно одна живая сессия: новая активация либо перебивает, либо отказ."""

    def test_activation_during_speech_starts_a_new_session(self) -> None:
        rig = build()
        rig.pipeline.attach()
        first = ""
        rig.tts.on_wait = lambda: rig.wake(PTT_PHRASE)

        result = rig.pipeline.run_text(PHRASE)
        first = result.session_id

        assert result.outcome is ExecutionResult.CANCELLED
        assert rig.pipeline.state is PipelineState.LISTENING
        assert rig.pipeline.session_id not in {"", first}
        assert rig.tts.handles[0].cancelled
        assert rig.trace().error == CANCEL_REASON_BARGE_IN

    def test_barge_in_does_not_wait_for_the_answer_to_end(self) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.tts.on_wait = lambda: rig.wake(PTT_PHRASE)

        rig.pipeline.run_text(PHRASE)

        assert rig.stages()[-2:] == [PipelineState.IDLE.value, PipelineState.LISTENING.value]
        assert [event.reason for event in rig.cancels] == [CANCEL_REASON_BARGE_IN]

    def test_the_echo_guard_drops_a_microphone_activation(self) -> None:
        """С выключенным «прерывать озвучку» микрофон во время ответа — это эхо."""
        rig = build(settings=settings_with(voice={"tts": {"interrupt_on_speech": False}}))
        rig.pipeline.attach()
        refused: list[str] = []
        rig.tts.on_wait = lambda: refused.append(rig.pipeline.activate(source=WAKE_PHRASE))

        result = rig.pipeline.run_text(PHRASE)

        assert refused == [""]
        assert result.ok
        assert not rig.tts.handles[0].cancelled

    def test_the_echo_guard_lets_a_hotkey_through(self) -> None:
        rig = build(settings=settings_with(voice={"tts": {"interrupt_on_speech": False}}))
        rig.pipeline.attach()
        started: list[str] = []
        rig.tts.on_wait = lambda: started.append(rig.pipeline.activate(source=SOURCE_PTT))

        rig.pipeline.run_text(PHRASE)

        assert started[0] != ""
        assert rig.pipeline.state is PipelineState.LISTENING

    def test_a_second_activation_while_listening_is_refused(self) -> None:
        rig = build()

        first = rig.pipeline.activate(source=SOURCE_PTT)

        assert rig.pipeline.activate(source=WAKE_PHRASE) == ""
        assert rig.pipeline.session_id == first
        assert rig.stages() == [PipelineState.LISTENING.value]

    def test_an_activation_during_recognition_is_refused(self) -> None:
        rig = build()
        refused: list[str] = []
        rig.stt.before = lambda: refused.append(rig.pipeline.activate(source=WAKE_PHRASE))

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert refused == [""]
        assert rig.actions.calls == 1

    def test_ptt_during_the_action_replaces_the_previous_session(self) -> None:
        rig = build()
        activated: list[str] = []
        rig.actions.before = lambda: activated.append(rig.pipeline.activate(source=SOURCE_PTT))

        assert rig.pipeline.run_text(PHRASE).outcome is ExecutionResult.CANCELLED
        assert activated == [rig.pipeline.session_id]
        assert activated[0]
        assert rig.pipeline.state is PipelineState.LISTENING


class TestVerifiedVoiceBargeIn:
    """Синтетические проверки обмена очищенного PCM; не приёмка акустики."""

    @pytest.mark.parametrize("succeeded", [True, False])
    def test_music_result_survives_interrupted_confirmation(
        self, monkeypatch: pytest.MonkeyPatch, succeeded: bool
    ) -> None:
        from collections.abc import Mapping

        from ayris.nlu.llm.tools import ActionReply

        calls: list[tuple[str, dict[str, object]]] = []

        class Gateway:
            def run_action(
                self,
                name: str,
                params: Mapping[str, object],
                *,
                request_id: str,
                cancel: Callable[[], bool],
            ) -> ActionReply:
                assert request_id and not cancel()
                calls.append((name, dict(params)))
                return ActionReply(
                    ok=succeeded,
                    spoken="Включаю мою волну." if succeeded else "Не удалось включить волну.",
                    data={"speak_aloud": True},
                )

        rig = build(settings=ai_only(), llm=FakeLlm())
        monkeypatch.setattr(rig.pipeline, "_gateway", Gateway())
        monkeypatch.setattr(
            "ayris.actions.media.ym_player.get_ym_player",
            lambda: pytest.fail("Пайплайн обратился к плееру в обход шлюза"),
        )
        rig.tts.on_wait = lambda: rig.pipeline.cancel(reason=CANCEL_REASON_BARGE_IN)
        try:
            result = rig.pipeline.run_text("включи мою волну")
            assert calls == [("MusicCommand", {"phrase": "включи мою волну", "allow_search": True})]
            assert result.outcome is ExecutionResult.CANCELLED
            expected = ExecutionResult.OK if succeeded else ExecutionResult.ERROR
            assert rig.history.last.result is expected
            assert rig.history.last.params["action_outcome"] == expected.value
            assert rig.history.last.params["response_interrupted"] is True
            assert rig.history.last.params["spoken_fragments"] == []
        finally:
            rig.pipeline.close()

    @staticmethod
    def interrupt(rig: Rig) -> tuple[RequestScope, RequestScope]:
        rig.pipeline.attach()
        scopes: list[RequestScope] = []

        def addressed() -> None:
            old = rig.pipeline.scope
            scopes.append(old)
            rig.bus.publish(TtsStarted(request_id="old-answer", text="Готово.", scope=old))
            context = next(c for c in reversed(rig.audio_contexts) if "generation" in c)
            generation = int(str(context["generation"]))
            before = len(rig.audio_contexts)
            rig.bus.publish(
                BargeInDetected(
                    phrase=WAKE_PHRASE,
                    confidence=0.95,
                    engine="verified",
                    scope=old,
                    input_generation=generation,
                    sample_position=1600,
                )
            )
            assert len(rig.audio_contexts) == before + 1
            payload = rig.audio_contexts[-1]
            assert payload["barge_in_generation"] == generation
            assert payload["barge_in_position"] == 1600
            assert payload["session_id"] == rig.pipeline.session_id
            scopes.append(rig.pipeline.scope)

        rig.tts.on_wait = addressed
        result = rig.pipeline.run_text(PHRASE)
        rig.tts.on_wait = None
        assert result.outcome is ExecutionResult.CANCELLED
        assert rig.tts.handles[0].cancelled
        assert result.trace.payload["action_outcome"] == "ok"
        assert result.trace.payload["response_interrupted"] is True
        assert rig.history.last.result is ExecutionResult.OK
        assert scopes[0] != scopes[1]
        return scopes[0], scopes[1]

    def test_saved_phrase_waits_for_exact_ack_and_survives_old_output(self) -> None:
        rig = build()
        old, new = self.interrupt(rig)
        pcm = speech(800)
        rig.phrases.buffer = pcm
        rig.bus.publish(SpeechStarted(scope=new))
        rig.pipeline.output_state_changed(True)
        # Неадресованный шум и старый Started не стирают новый онсет.
        rig.bus.publish(SpeechStarted())
        rig.bus.publish(TtsStarted(request_id="late-start", text="Поздний вывод.", scope=old))
        rig.bus.publish(SpeechEnded(scope=old, reason="flush"))
        rig.bus.publish(SpeechEnded(reason="flush"))
        assert rig.pipeline.state is PipelineState.RECORDING
        rig.bus.publish(SpeechEnded(scope=new, segment_id=17, duration_ms=800))
        assert rig.stt.heard == []
        assert rig.pipeline.audio_output_state is AudioOutputState.PLAYING
        rig.pipeline.audio_handoff_completed(old, accepted=True)
        assert rig.stt.heard == []
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        assert rig.stt.heard == [pcm]
        assert rig.actions.calls == 2
        assert rig.trace().source == SOURCE_BARGE_IN
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        rig.bus.publish(SpeechEnded(scope=new, segment_id=17, duration_ms=800))
        assert rig.stt.heard == [pcm]

    def test_barge_in_sends_saved_pcm_to_the_configured_stt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import Mock

        from ayris.core.worker_speech import WorkerCaller, WorkerSttSource

        settings = settings_with(voice={"stt": {"mode": "online", "cloud_enabled": True}})
        rig = build(settings=settings)
        caller = Mock(spec=WorkerCaller)
        caller.call_sync.return_value = TranscriptResult(
            text=f"{WAKE_PHRASE}, {PHRASE}", engine="yandex", confidence=0.9
        ).to_params()
        monkeypatch.setattr(rig.pipeline, "_stt", WorkerSttSource(caller))
        try:
            _, new = self.interrupt(rig)
            pcm = speech(800)
            rig.phrases.buffer = pcm
            rig.bus.publish(SpeechStarted(scope=new))
            rig.bus.publish(SpeechEnded(scope=new, segment_id=17, duration_ms=800))
            caller.call_sync.assert_not_called()

            rig.pipeline.audio_handoff_completed(new, accepted=True)

            caller.call_sync.assert_called_once_with(
                "stt",
                "transcribe",
                None,
                audio=pcm.pcm,
                sample_rate=pcm.sample_rate,
                channels=pcm.channels,
                sample_format="int16",
            )
            assert rig.actions.calls == 2
            assert rig.trace().source == SOURCE_BARGE_IN
            assert rig.trace().payload["stt_engine"] == "yandex"
        finally:
            rig.pipeline.close()

    @pytest.mark.parametrize(
        ("samples", "expected"),
        [
            ([300, -300] * 6400, [1200, -1200] * 6400),
            ([300] * 12799 + [-16384], [480] * 12799 + [-26214]),
            ([4096, -4096] * 6400, [4096, -4096] * 6400),
        ],
        ids=["quiet", "peak-limited", "loud"],
    )
    def test_barge_in_gains_quiet_pcm_for_stt(
        self, samples: list[int], expected: list[int]
    ) -> None:
        from array import array

        rig = build()
        try:
            _, new = self.interrupt(rig)
            original = AudioBuffer(array("h", samples).tobytes())
            rig.phrases.buffer = original
            rig.pipeline.audio_handoff_completed(new, accepted=True)

            rig.bus.publish(SpeechEnded(scope=new, segment_id=17, duration_ms=800))

            assert rig.stt.heard == [AudioBuffer(array("h", expected).tobytes())]
            assert rig.phrases.buffer == original
        finally:
            rig.pipeline.close()

    @pytest.mark.parametrize(
        "raw, command",
        [
            ("айриспроверка два", "проверка два"),
            ("Айирис, повтори слово апельсин", "повтори слово апельсин"),
            ("арис повтори слово апельсин", "повтори слово апельсин"),
            ("алис повтори слово апельсин", "повтори слово апельсин"),
            ("ариска лежит на столе", "ариска лежит на столе"),
        ],
    )
    def test_barge_in_separates_the_address_from_the_saved_command(
        self, raw: str, command: str
    ) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), stt=FakeStt(text=raw), llm=llm)
        _, new = self.interrupt(rig)
        rig.pipeline.audio_handoff_completed(new, accepted=True)

        rig.bus.publish(SpeechEnded(scope=new))

        assert llm.asked == command
        assert rig.trace().stt_raw == raw
        assert rig.trace().source == SOURCE_BARGE_IN
        assert rig.trace().ok

    @pytest.mark.parametrize(
        "raw, joined, profile, command",
        [
            (
                "айрис повтори слово карандаш айрис повтори слово карандаш",
                True,
                "custom",
                "повтори слово карандаш",
            ),
            (
                "Айрис, повтори слово карандаш. Айрис, повтори слово карандаш.",
                True,
                "custom",
                "повтори слово карандаш",
            ),
            (
                "айрис повтори слово карандаш айрис повтори слово самолёт",
                True,
                "custom",
                "повтори слово карандаш айрис повтори слово самолёт",
            ),
            (
                "айрис запиши айрис запиши",
                False,
                "custom",
                "запиши айрис запиши",
            ),
            (
                "айрис запиши слово карандаш слово карандаш",
                True,
                "custom",
                "запиши слово карандаш слово карандаш",
            ),
            (
                "айрис запиши айрис запиши",
                True,
                "dictation",
                "запиши айрис запиши",
            ),
        ],
    )
    def test_barge_in_collapses_only_exact_addressed_retries_in_joined_audio(
        self, raw: str, joined: bool, profile: str, command: str
    ) -> None:
        llm = FakeLlm()
        rig = build(settings=ai_only(), stt=FakeStt(text=raw), llm=llm)
        _, new = self.interrupt(rig)
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        if joined:
            rig.bus.publish(
                SpeechEnded(scope=new, segment_id=1, handoff_pending=True, endpoint_profile=profile)
            )
            assert rig.stt.heard == []

        rig.bus.publish(SpeechEnded(scope=new, segment_id=2, endpoint_profile=profile))

        assert len(rig.stt.heard) == 1
        assert llm.asked == command
        assert rig.trace().stt_raw == raw

    def test_rejected_ack_never_executes_saved_phrase(self) -> None:
        rig = build()
        _, new = self.interrupt(rig)
        rig.bus.publish(SpeechEnded(scope=new, segment_id=1))
        rig.pipeline.audio_handoff_completed(new, accepted=False)
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        assert rig.stt.heard == []
        assert rig.actions.calls == 1
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().outcome is ExecutionResult.CANCELLED

    def test_missing_ack_has_bounded_wait(self) -> None:
        rig = build()
        _, new = self.interrupt(rig)
        rig.bus.publish(SpeechEnded(scope=new, segment_id=1))
        rig.scheduler.fire_all()
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        assert rig.stt.heard == []
        assert rig.pipeline.state is PipelineState.IDLE

    @pytest.mark.parametrize("phrase", ["айрис стоп", "айрис хватит", "айрис останови ответ"])
    def test_addressed_stop_only_stops_response(self, phrase: str) -> None:
        rig = build(stt=FakeStt(text=phrase))
        _, new = self.interrupt(rig)
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        rig.bus.publish(SpeechEnded(scope=new))
        assert rig.actions.calls == 1
        assert rig.tts.said == ["Готово."]
        assert rig.pipeline.state is PipelineState.IDLE

    def test_pause_is_a_new_command_and_keeps_music_context(self) -> None:
        matcher = Matcher.from_triggers(
            [
                Trigger(id=1, command_id=7, pattern=PHRASE),
                Trigger(id=2, command_id=9, pattern="пауза"),
            ]
        )
        rig = build(stt=FakeStt(text="айрис пауза"), matcher=matcher)
        rig.pipeline.music_state_changed({"playing": True, "track_id": "music"})
        _, new = self.interrupt(rig)
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        rig.bus.publish(SpeechEnded(scope=new))
        assert [item.command_id for item in rig.actions.seen] == [7, 9]
        assert rig.audio_contexts[-1]["music_playing"] is True

    def test_late_finish_updates_own_history_without_changing_new_recording(self) -> None:
        rig = build()
        old, new = self.interrupt(rig)
        rig.bus.publish(SpeechStarted(scope=new))
        finished = TtsFinished(
            scope=old,
            request_id="old-answer",
            text="Первая фраза. Вторая фраза.",
            reason="cancelled",
            spoken_fragments=("Первая фраза.",),
            playback_tail_unknown=True,
        )
        rig.bus.publish(finished)
        rig.bus.publish(finished)
        assert rig.pipeline.scope == new
        assert rig.pipeline.state is PipelineState.RECORDING
        row = rig.history.rows[0]
        assert row.result is ExecutionResult.OK
        assert row.params["dialogue_outcome"] == "cancelled"
        assert row.params["response_interrupted"] is True
        assert row.params["spoken_fragments"] == ["Первая фраза."]
        assert row.params["playback_tail_unknown"] is True
        assert rig.pipeline.traces()[0].payload["spoken_fragments"] == ["Первая фраза."]

    @pytest.mark.parametrize("reason", ["error", "cancelled"])
    def test_failed_output_never_opens_followup(self, reason: str) -> None:
        rig = build(settings=settings_with(voice={"wake": {"continue_listening": True}}))
        rig.pipeline.attach()

        def failed() -> None:
            scope = rig.pipeline.scope
            event = TtsFinished(request_id=scope.session_id, scope=scope, reason=reason)
            rig.bus.publish(event)
            rig.bus.publish(event)

        rig.tts.on_wait = failed
        rig.voice_command()
        rig.input_ready()
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()

    def test_sleep_revokes_handoff_and_old_ready_after_resume(self) -> None:
        rig = build(settings=settings_with(voice={"wake": {"continue_listening": True}}))
        old, new = self.interrupt(rig)
        generation = int(str(rig.audio_contexts[-1]["generation"]))
        rig.bus.publish(SystemSuspending())
        rig.bus.publish(SystemResumed())
        rig.pipeline.audio_handoff_completed(new, accepted=True)
        rig.bus.publish(TtsFinished(request_id="old-answer", scope=old))
        rig.bus.publish(AudioInputReady(scope=new, generation=generation))
        rig.bus.publish(SpeechEnded(scope=new))
        assert rig.stt.heard == []
        assert rig.pipeline.state is PipelineState.IDLE


class TestTimeouts:
    """Дедлайн стадии: ручной планировщик, ни одной настоящей секунды."""

    def test_listening_deadline_comes_from_the_settings(self) -> None:
        rig = build(settings=settings_with(voice={"wake": {"listen_window_sec": 4.0}}))
        rig.pipeline.attach()

        rig.pipeline.activate(source=SOURCE_PTT)
        assert rig.scheduler.pending == ()
        rig.input_ready()

        assert rig.scheduler.pending == (4.0,)

    def test_a_hotkey_that_heard_nothing_says_so(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.input_ready()
        assert rig.scheduler.fire_all() == 1

        assert rig.tts.said == [NOTHING_SAID_MESSAGE]
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().outcome is ExecutionResult.TIMEOUT
        assert rig.trace().error == "timeout in listening"

    def test_cancel_between_timeout_and_detached_speech_stays_silent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig = build()
        rig.pipeline.attach()
        detached = Pipeline._speak_detached

        def cancel_before_speech(pipeline: Pipeline, text: str, **kwargs: object) -> None:
            pipeline.cancel(reason="отмена после таймаута")
            detached(pipeline, text, **kwargs)

        monkeypatch.setattr(Pipeline, "_speak_detached", cancel_before_speech)
        rig.pipeline.activate(source=SOURCE_PTT)
        rig.input_ready()
        rig.scheduler.fire_all()

        assert rig.tts.said == []
        assert rig.replies() == []
        assert rig.trace().outcome is ExecutionResult.TIMEOUT

    def test_a_wake_word_that_heard_nothing_stays_quiet(self) -> None:
        """Слово активации срабатывает само; озвучивать каждый ложный — хуже."""
        rig = build()
        rig.pipeline.attach()

        rig.wake()
        rig.input_ready()
        rig.scheduler.fire_all()

        assert rig.tts.said == []
        assert rig.trace().outcome is ExecutionResult.TIMEOUT

    def test_a_deadline_in_the_middle_of_recognition(self) -> None:
        rig = build()
        rig.stt.before = rig.scheduler.fire_all

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert rig.tts.said == [TIMEOUT_MESSAGE]
        assert rig.trace().error == "timeout in transcribing"
        assert rig.actions.calls == 0

    def test_the_next_activation_works_after_a_timeout(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.scheduler.fire_all()
        rig.voice_command()

        assert rig.actions.calls == 1
        assert rig.pipeline.state is PipelineState.IDLE

    def test_no_deadline_is_left_armed_after_a_pass(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.scheduler.pending == ()

    def test_new_deadlines_apply_from_the_next_session(self) -> None:
        rig = build(settings=settings_with(voice={"wake": {"listen_window_sec": 4.0}}))
        rig.pipeline.attach()

        rig.pipeline.apply_settings(settings_with(voice={"wake": {"listen_window_sec": 9.0}}))
        rig.pipeline.activate(source=SOURCE_PTT)
        rig.input_ready()

        assert rig.scheduler.pending == (9.0,)


class TestFollowUp:
    """Диалог без повторного слова активации и начало речи как граница записи."""

    @staticmethod
    def _settings(**wake: object) -> Settings:
        """«Только команды» плюс заданная настройка слова активации."""
        return settings_with(ai={"fallback_to_llm": False}, voice={"wake": wake})

    def test_a_spoken_answer_re_opens_the_window(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.tts.said == ["Готово."]
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING
        assert rig.pipeline.session_id != ""
        # Окно диалога — то же «ожидание начала речи», что и у слова активации.
        assert rig.scheduler.pending == ()
        rig.input_ready()  # Capture подтвердил нового владельца follow-up.
        assert rig.scheduler.pending == (6.0,)

    def test_the_re_opened_window_is_a_follow_up_session(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()

        rig.voice_command()
        rig.input_ready()

        assert rig.pipeline.state is PipelineState.LISTENING
        # Последний закрытый трейс — проход по слову активации; продолжение ещё открыто.
        assert rig.trace().source == WAKE_PHRASE

    def test_the_window_times_out_without_a_word(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()

        rig.voice_command()
        rig.input_ready()
        rig.input_ready()
        assert rig.scheduler.fire_all() == 1  # никто не заговорил — окно тихо закрылось

        assert rig.tts.said == ["Готово."]  # ни одного «не расслышала»
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().source == SOURCE_FOLLOWUP
        assert rig.trace().outcome is ExecutionResult.TIMEOUT

    def test_the_dialogue_continues_without_the_wake_word(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()

        rig.voice_command()  # «айрис, …» → ответ, окно снова открыто
        rig.input_ready()
        rig.bus.publish(SpeechStarted())
        assert rig.pipeline.state is PipelineState.RECORDING
        rig.spoke()  # вторая фраза — уже без слова активации

        assert rig.actions.calls == 2
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING

    def test_repeated_name_in_followup_keeps_the_recorded_command(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock

        from ayris.audio.capture import CaptureSettings
        from ayris.audio.ring_buffer import RingBuffer
        from ayris.audio.segmenter import EndReason, SpeechSegment, SpeechStart
        from ayris.audio.wake_word import WakeDetection, WakePhrase
        from ayris.audio.wake_word.verification import VerifiedWake
        from ayris.core.worker_speech import WorkerCaller, WorkerPhraseSource
        from ayris.workers.audio_worker import AudioWorker, translate_audio_event

        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()
        rig.voice_command()
        rig.input_ready()
        rig.input_ready()
        scope = rig.pipeline.scope
        cancels_before = list(rig.cancels)
        audio = speech()
        ring = RingBuffer(seconds=10, sample_rate=audio.sample_rate)
        ring.write(bytes(audio.sample_rate * 2 * 3))
        worker = AudioWorker(
            SimpleNamespace(
                params={},
                logger=lambda: logging.getLogger("repeated-followup-name-test"),
                emit=lambda *_args, **_kwargs: None,
            )
        )
        worker._capture = SimpleNamespace(
            settings=CaptureSettings(sample_rate=audio.sample_rate),
            position=ring.position,
            read_from=ring.read_from,
        )
        worker._wake = SimpleNamespace(
            generation=1, phrases=(WakePhrase("айрис"),), reset=lambda: None
        )
        worker._wake_verifier = SimpleNamespace(
            sample_rate=16000,
            phrases=lambda _: ("айрис",),
            verify=lambda *_: VerifiedWake("айрис", 0.95, 1.8, 2.2),
        )
        worker.voice_context(rig.audio_contexts[-1])

        def publish(kind: str, payload: JsonObject, *, scope: RequestScope) -> None:
            event = translate_audio_event(kind, payload)
            if event is not None:
                rig.bus.publish(replace(event, scope=scope))

        monkeypatch.setattr(worker, "emit", publish)
        caller = Mock(spec=WorkerCaller)
        # call_sync передаёт params позиционно, сохраняя RequestLifetime координатора.
        caller.call_sync.side_effect = lambda _kind, _method, params, **_kwargs: worker.segment(
            params
        )
        rig.pipeline._phrase_source = WorkerPhraseSource(caller)
        worker._on_speech_started(SpeechStart(0, 0))
        assert rig.pipeline.state is PipelineState.RECORDING
        worker._on_wake(WakeDetection("айрис", 0.8, generation=worker._wake.generation))
        assert rig.pipeline.scope == worker._input_scope == scope
        worker._on_speech_ended(
            SpeechSegment(audio.pcm, audio.sample_rate, 0, 0, SEGMENT_MS, EndReason.SILENCE)
        )
        assert [item.pcm for item in rig.stt.heard] == [audio.pcm, audio.pcm]
        assert rig.actions.calls == 2 and rig.cancels == cancels_before
        assert rig.trace().source == SOURCE_FOLLOWUP
        assert worker._segments == {}

    def test_finished_speech_does_not_listen_until_output_and_capture_are_ready(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()

        def finish_before_output() -> None:
            rig.pipeline.output_state_changed(True)
            rig.bus.publish(TtsStarted(text="Готово.", request_id="answer"))
            rig.bus.publish(TtsFinished(request_id="answer"))

        rig.tts.on_wait = finish_before_output
        rig.voice_command()
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()
        # Даже запоздавшее подтверждение не открывает микрофон поверх вывода.
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.IDLE
        rig.audio_clock.now += 5.0
        rig.pipeline.output_state_changed(False)
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING
        assert rig.scheduler.pending == ()
        assert rig.pipeline.visual_state is AssistantState.IDLE
        rig.input_ready()
        assert rig.scheduler.pending == (6.0,)
        # Первое слово сразу после «Слушаю» принимается без второго гейта.
        rig.bus.publish(SpeechStarted())
        assert rig.pipeline.state is PipelineState.RECORDING

    def test_a_stale_ready_event_cannot_open_a_new_input_context(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()
        old = rig.audio_contexts[-1]["generation"]
        rig.voice_command()
        rig.bus.publish(AudioInputReady(generation=int(str(old))))
        assert rig.pipeline.state is PipelineState.IDLE
        rig.input_ready()
        assert rig.pipeline.state is PipelineState.LISTENING
        session_id = rig.pipeline.session_id
        rig.input_ready()
        assert rig.pipeline.session_id == session_id

    @pytest.mark.parametrize("interruption", ["cancel", "detach", "setting", "music", "manual"])
    def test_pending_followup_is_cancelled_by_new_intent(self, interruption: str) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()
        rig.voice_command()
        assert rig.pipeline.state is PipelineState.IDLE
        if interruption == "cancel":
            rig.pipeline.cancel()
        elif interruption == "detach":
            rig.pipeline.detach()
            rig.pipeline.attach()
        elif interruption == "setting":
            rig.pipeline.apply_settings(self._settings(continue_listening=False))
        elif interruption == "music":
            rig.pipeline.music_state_changed({"playing": True, "track_id": "test"})
        else:
            rig.pipeline.activate(source=SOURCE_PTT)
        expected_session = rig.pipeline.session_id
        rig.input_ready()
        assert rig.pipeline.session_id == expected_session
        assert rig.pipeline.state is (
            PipelineState.LISTENING if interruption == "manual" else PipelineState.IDLE
        )

    def test_duplicate_tts_finish_does_not_make_an_open_window_deaf(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline.attach()
        rig.voice_command()
        rig.input_ready()
        rig.bus.publish(TtsFinished(request_id="already-finished"))
        rig.bus.publish(SpeechStarted())
        assert rig.pipeline.state is PipelineState.RECORDING

    def test_direct_capture_waits_out_the_tail_before_starting_the_listening_deadline(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline._audio_control = None
        rig.pipeline.attach()
        rig.voice_command()
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == pytest.approx((0.6,))

        rig.audio_clock.now += 0.59
        rig.scheduler.fire_all()
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == pytest.approx((0.01,))
        rig.audio_clock.now += 0.02
        rig.scheduler.fire_all()
        assert rig.pipeline.state is PipelineState.LISTENING
        assert rig.scheduler.pending == (6.0,)
        rig.bus.publish(SpeechStarted())
        assert rig.pipeline.state is PipelineState.RECORDING

    def test_cancelling_direct_capture_also_cancels_its_pending_tail_timer(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))
        rig.pipeline._audio_control = None
        rig.pipeline.attach()
        rig.voice_command()
        rig.pipeline.cancel()
        rig.audio_clock.now += 1.0
        assert rig.scheduler.fire_all() == 0
        assert rig.pipeline.state is PipelineState.IDLE

    def test_it_stays_one_shot_when_switched_off(self) -> None:
        rig = build(settings=self._settings(continue_listening=False))
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()

    def test_typed_entry_never_re_opens_the_window(self) -> None:
        rig = build(settings=self._settings(continue_listening=True))

        assert rig.pipeline.run_text(PHRASE).ok
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.scheduler.pending == ()

    def test_speech_onset_moves_listening_to_recording(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.wake()
        assert rig.pipeline.state is PipelineState.LISTENING

        rig.bus.publish(SpeechStarted())

        assert rig.pipeline.state is PipelineState.RECORDING
        # Дедлайн ожидания начала речи снят: фразу ограничивает уже запись.
        assert 6.0 not in rig.scheduler.pending

    def test_a_phrase_with_no_onset_still_records(self) -> None:
        """Старый ход — только SpeechEnded, без SpeechStarted — работает как прежде."""
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        assert rig.actions.calls == 1
        assert rig.pipeline.state is PipelineState.IDLE


class TestStageErrors:
    """Ошибка любой стадии — фраза вслух, и пайплайн жив для следующей."""

    def test_recognition_failure_speaks_its_message(
        self, ayris_log: list[logging.LogRecord]
    ) -> None:
        rig = build(stt=FakeStt(error="engine down"))

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert rig.tts.said == [SttError("").user_message]
        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.trace().error == "engine down"
        # Пользователю — короткая фраза, в лог — техническая причина и трейсбек.
        assert any("engine down" in line for line in said_in(ayris_log))
        assert any(record.exc_info for record in ayris_log)

    def test_a_missing_engine_is_reported(self) -> None:
        rig = build()
        silent = pipeline_of(rig, matcher=library(), tts=rig.tts)

        silent.activate(source=SOURCE_PTT)
        silent.submit_audio(speech())

        assert rig.tts.said == [SttError("").user_message]
        assert silent.state is PipelineState.IDLE

    def test_action_failure_speaks_and_publishes(self) -> None:
        rig = build(actions=FakeActions(error="volume driver missing"))

        result = rig.pipeline.run_text(PHRASE)

        assert result.outcome is ExecutionResult.ERROR
        assert rig.tts.said == [ActionError("").user_message]
        failures = [event for event in rig.events if isinstance(event, ActionFailed)]
        assert [event.error for event in failures] == ["volume driver missing"]
        assert rig.pipeline.state is PipelineState.IDLE

    def test_a_spoken_answer_is_announced_before_the_voice(self) -> None:
        """Ответ уходит на шину как ``AssistantReplied``, помеченный «озвучим»."""
        rig = build()

        rig.pipeline.run_text(PHRASE)

        replies = rig.replies()
        assert [(r.text, r.failed, r.spoken) for r in replies] == [("Готово.", False, True)]

    def test_the_answer_reaches_the_bus_even_with_no_voice(self) -> None:
        """Главный смысл правки: без TTS ответ всё равно виден через шину.

        Раньше чат печатал ответ только по ``TtsStarted``, поэтому не поднявшийся
        голос обеспечивал полное молчание окна. Теперь ответ объявляется до
        синтеза и независимо от него — с пометкой, что озвучки не будет.
        """
        rig = build()
        voiceless = pipeline_of(rig, matcher=library(), actions=rig.actions)

        result = voiceless.run_text(PHRASE)

        assert result.ok
        assert rig.tts.said == []  # голоса нет
        replies = rig.replies()
        assert [(r.text, r.failed, r.spoken) for r in replies] == [("Готово.", False, False)]

    def test_a_failure_is_announced_even_with_no_voice(self) -> None:
        """Ошибка — единственный канал которой был голос — тоже доходит до окна."""
        rig = build(settings=ai_only())
        voiceless = pipeline_of(rig, matcher=library())

        result = voiceless.run_text(UNKNOWN_PHRASE)

        assert result.outcome is ExecutionResult.ERROR
        assert rig.tts.said == []
        replies = rig.replies()
        assert len(replies) == 1
        assert replies[0].text == NOT_CONFIGURED_MESSAGE
        assert replies[0].failed is True
        assert replies[0].spoken is False

    def test_a_timeout_message_reaches_the_bus(self) -> None:
        """Сообщение о тайм-ауте тоже объявляется, а не только озвучивается."""
        rig = build()
        rig.stt.before = rig.scheduler.fire_all

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.submit_audio(speech())

        assert rig.tts.said == [TIMEOUT_MESSAGE]
        replies = rig.replies()
        assert [r.text for r in replies] == [TIMEOUT_MESSAGE]
        assert replies[0].spoken is True

    def test_a_matched_command_without_a_runner_defers_to_the_dispatcher(self) -> None:
        """Без исполнителя пайплайн не выдумывает отказ.

        Совпавшая команда уже ушла как ``IntentMatched``; её выполняет диспетчер
        триггеров — единственный маршрут к ``MacroEngine.start``. Задача 47
        подключает текстовый ввод именно так, поэтому «нет исполнителя» — это не
        ошибка, а честная передача исполнения на шину, без двойного запуска.
        """
        rig = build()
        toothless = pipeline_of(rig, matcher=library(), tts=rig.tts)

        result = toothless.run_text(PHRASE)

        assert result.ok
        matched = [event for event in rig.events if isinstance(event, IntentMatched)]
        assert len(matched) == 1
        assert matched[0].command_id == 7
        assert rig.tts.said == []
        assert not [event for event in rig.events if isinstance(event, ActionFailed)]

    def test_a_silent_failure_still_gets_a_word(self) -> None:
        """Тишина после команды читается как «сработало»."""
        rig = build(actions=FakeActions(outcome=ActionOutcome(result=ExecutionResult.ERROR)))

        result = rig.pipeline.run_text(PHRASE)

        assert result.outcome is ExecutionResult.ERROR
        assert rig.tts.said == [ACTION_FAILED_MESSAGE]

    def test_a_voice_that_will_not_speak_keeps_the_command(self) -> None:
        rig = build(tts=FakeTts(error="no output device"))

        result = rig.pipeline.run_text(PHRASE)

        assert result.ok
        assert result.spoken == "Готово."
        assert rig.actions.calls == 1

    def test_an_unexpected_exception_is_answered(self) -> None:
        rig = build(actions=FakeActions(crash="boom"))

        result = rig.pipeline.run_text(PHRASE)

        assert result.outcome is ExecutionResult.ERROR
        assert rig.tts.said == [ACTION_FAILED_MESSAGE]
        assert "boom" in rig.trace().error

    def test_one_failed_session_does_not_break_the_next(self) -> None:
        rig = build(actions=FakeActions(error="volume driver missing"))
        rig.pipeline.attach()

        rig.pipeline.run_text(PHRASE)
        rig.actions.error = ""
        rig.voice_command()

        assert rig.pipeline.state is PipelineState.IDLE
        assert [record.outcome for record in rig.pipeline.traces()] == [
            ExecutionResult.ERROR,
            ExecutionResult.OK,
        ]


class TestTrace:
    """Тайминги стадий, строка раздела 15, история и панель DevTools."""

    def test_every_stage_is_timed(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        record = rig.trace()
        # Запись измерена не часами, а самим буфером: воркер сообщает свою длину.
        assert record.duration_of(Stage.RECORD) == SEGMENT_MS
        assert record.duration_of(Stage.STT) == TICK_MS
        assert record.duration_of(Stage.NLU) == TICK_MS
        assert record.duration_of(Stage.ACTION) == TICK_MS
        assert record.duration_of(Stage.TTS) == TICK_MS
        assert [timing.stage for timing in record.stages] == [
            Stage.RECORD,
            Stage.STT,
            Stage.NLU,
            Stage.ACTION,
            Stage.TTS,
        ]

    def test_the_log_line_has_the_section_15_shape(
        self, pipeline_log: list[logging.LogRecord]
    ) -> None:
        rig = build()

        rig.pipeline.run_text(PHRASE)

        record = rig.trace()
        assert said_in(pipeline_log) == [
            f"[{record.session_id}] STT raw: {PHRASE} → NLU intent: command:7 "
            f"→ Action: command:7 → Result: ok — {record.total_ms} мс "
            f"[разбор {TICK_MS} мс | действие {TICK_MS} мс | озвучка {TICK_MS} мс]"
        ]

    def test_a_failed_stage_is_marked_in_the_line(self) -> None:
        rig = build(actions=FakeActions(error="volume driver missing"))

        rig.pipeline.run_text(PHRASE)

        failed = [timing for timing in rig.trace().stages if not timing.ok]
        assert [timing.stage for timing in failed] == [Stage.ACTION]

    def test_the_session_is_written_to_history(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        record = rig.trace()
        entry = rig.history.last
        assert entry.stt_raw == PHRASE
        assert entry.matched_command_id == 7
        assert entry.intent == "command:7"
        assert entry.result is ExecutionResult.OK
        assert entry.duration_ms == record.total_ms
        assert entry.params["value"] == 50
        assert entry.params["session_id"] == record.session_id
        assert entry.params["source"] == WAKE_PHRASE
        assert entry.params["answer"] == "Готово."
        assert entry.params["stages_ms"] == {
            "record": SEGMENT_MS,
            "stt": TICK_MS,
            "nlu": TICK_MS,
            "action": TICK_MS,
            "tts": TICK_MS,
        }

    def test_a_cancelled_session_is_written_too(self) -> None:
        rig = build()

        rig.pipeline.activate(source=SOURCE_PTT)
        rig.pipeline.cancel(reason="кнопка")

        assert rig.history.last.result is ExecutionResult.CANCELLED

    def test_history_can_be_switched_off(self) -> None:
        rig = build(settings=settings_with(privacy={"store_history": False}))

        assert rig.pipeline.run_text(PHRASE).ok
        assert rig.history.rows == []
        # Трейс всё равно есть: DevTools живёт не в базе.
        assert len(rig.pipeline.traces()) == 1

    def test_the_recognised_phrase_can_be_kept_out_of_history(self) -> None:
        rig = build(settings=settings_with(privacy={"record_transcript": False}))

        assert rig.pipeline.run_text(PHRASE).ok

        # Строка есть, но самой фразы в ней нет — а что выполнено, записано.
        entry = rig.history.last
        assert entry.stt_raw == ""
        assert entry.matched_command_id == 7
        assert entry.intent == "command:7"
        assert entry.result is ExecutionResult.OK
        # DevTools-трейс по-прежнему видит фразу: гейт режет только строку истории.
        assert rig.trace().payload["stt_raw"] == PHRASE

    def test_a_broken_history_sink_does_not_lose_the_answer(
        self, ayris_log: list[logging.LogRecord]
    ) -> None:
        rig = build(history=FakeHistory(error="database is locked"))

        result = rig.pipeline.run_text(PHRASE)

        assert result.ok
        assert rig.tts.said == ["Готово."]
        assert any("database is locked" in line for line in said_in(ayris_log))

    def test_devtools_gets_the_structured_form(self) -> None:
        rig = build()
        rig.pipeline.attach()

        rig.voice_command()

        payload = rig.trace().payload
        assert payload["stt_raw"] == PHRASE
        assert payload["stt_engine"] == "mock"
        assert payload["intent"] == "command:7"
        assert payload["slots"] == {"value": 50}
        assert payload["answer"] == "Готово."
        assert payload["outcome"] == ExecutionResult.OK.value
        assert [stage["stage"] for stage in payload["stages"]] == [  # type: ignore[union-attr]
            Stage.RECORD.value,
            Stage.STT.value,
            Stage.NLU.value,
            Stage.ACTION.value,
            Stage.TTS.value,
        ]

    def test_traces_are_returned_oldest_first(self) -> None:
        rig = build()

        results = [rig.pipeline.run_text(PHRASE) for _ in range(3)]

        assert [record.session_id for record in rig.pipeline.traces()] == [
            result.session_id for result in results
        ]
        assert len(rig.pipeline.traces(limit=2)) == 2
        assert rig.pipeline.traces(limit=2)[-1].session_id == results[-1].session_id


class TestWiring:
    """Подписки, настройки на ходу и вторая машина состояний — для оверлея."""

    def test_attach_is_idempotent(self) -> None:
        rig = build()

        rig.pipeline.attach()
        rig.pipeline.attach()

        assert rig.bus.subscriber_count(WakeWordDetected) == 1

    def test_detach_stops_the_activations(self) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.pipeline.detach()

        rig.wake()

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.pipeline.traces() == ()

    def test_close_cancels_and_unsubscribes(self) -> None:
        rig = build()
        rig.pipeline.attach()
        rig.pipeline.activate(source=SOURCE_PTT)

        rig.pipeline.close()

        assert rig.pipeline.state is PipelineState.IDLE
        assert rig.bus.subscriber_count(WakeWordDetected) == 0
        assert rig.scheduler.pending == ()
        assert rig.trace().outcome is ExecutionResult.CANCELLED

    def test_the_overlay_follows_the_stages(self) -> None:
        rig = build()
        modes: list[ModeChanged] = []
        rig.bus.subscribe(ModeChanged, modes.append, weak=False)
        overlay = StateMachine(rig.bus)
        pipeline = pipeline_of(
            rig,
            state=overlay,
            matcher=library(),
            stt=rig.stt,
            tts=rig.tts,
            actions=rig.actions,
        )

        def play_answer() -> None:
            assert pipeline.audio_output_state is AudioOutputState.PREPARING
            assert overlay.state is AssistantState.THINKING
            rig.bus.publish(TtsStarted(text="Готово.", request_id="answer", scope=pipeline.scope))
            assert pipeline.audio_output_state is AudioOutputState.PLAYING
            assert overlay.state is AssistantState.SPEAKING
            rig.bus.publish(TtsFinished(request_id="answer", scope=pipeline.scope))

        rig.tts.on_wait = play_answer
        pipeline.run_text(PHRASE)

        assert [event.state for event in modes] == [
            AssistantState.THINKING,
            AssistantState.SPEAKING,
            AssistantState.IDLE,
        ]
        assert overlay.state is AssistantState.IDLE

    def test_the_overlay_shows_a_failure(self) -> None:
        rig = build(actions=FakeActions(error="volume driver missing"))
        overlay = StateMachine(rig.bus)
        pipeline = pipeline_of(
            rig,
            state=overlay,
            matcher=library(),
            tts=rig.tts,
            actions=rig.actions,
        )

        pipeline.run_text(PHRASE)

        assert overlay.state is AssistantState.ERROR

    def test_the_library_can_be_swapped(self) -> None:
        rig = build(settings=commands_only())

        rig.pipeline.set_matcher(None)
        result = rig.pipeline.run_text(PHRASE)

        assert result.outcome is ExecutionResult.UNMATCHED
        assert rig.tts.said == [NOT_MATCHED_MESSAGE]

    def test_a_real_model_can_be_installed_later(self) -> None:
        rig = build(settings=ai_only())

        rig.pipeline.set_llm(FakeLlm(text="Готов."))
        first: PipelineResult = rig.pipeline.run_text(UNKNOWN_PHRASE)
        rig.pipeline.set_llm(None)
        second = rig.pipeline.run_text(UNKNOWN_PHRASE)

        assert first.spoken == "Готов."
        assert second.spoken == NOT_CONFIGURED_MESSAGE

    def test_repr_names_the_stage_and_the_mode(self) -> None:
        rig = build(settings=commands_only())

        assert repr(rig.pipeline) == "Pipeline(idle, mode=commands)"

    def test_prewarm_fires_with_the_session_mode_during_transcription(self) -> None:
        # The early-warm hook runs the instant the pass enters TRANSCRIBING, on a
        # daemon thread, so it overlaps STT. It must be handed the session's mode
        # (so the composition root can start the model only when a mode will ask
        # it) and must not block or alter the pass.
        rig = build()
        warmed: list[NluMode] = []
        fired = threading.Event()

        def record(mode: NluMode) -> None:
            warmed.append(mode)
            fired.set()

        pipeline = pipeline_of(
            rig,
            matcher=library(),
            stt=rig.stt,
            tts=rig.tts,
            actions=rig.actions,
            phrase_source=rig.phrases,
            prewarm=record,
        )

        pipeline.activate(source=SOURCE_PTT)
        pipeline.submit_audio(speech())

        assert fired.wait(5.0)
        assert warmed == [NluMode.HYBRID]
        assert rig.tts.said == ["Готово."]

    def test_prewarm_failure_does_not_break_the_pass(self) -> None:
        rig = build()

        def boom(_mode: NluMode) -> None:
            raise RuntimeError("прогрев упал")

        pipeline = pipeline_of(
            rig,
            matcher=library(),
            stt=rig.stt,
            tts=rig.tts,
            actions=rig.actions,
            phrase_source=rig.phrases,
            prewarm=boom,
        )

        pipeline.activate(source=SOURCE_PTT)
        pipeline.submit_audio(speech())

        assert rig.tts.said == ["Готово."]
        assert pipeline.state is PipelineState.IDLE


def test_activation_warms_the_recogniser_so_the_cold_load_overlaps_speaking() -> None:
    # Wake/PTT opens the session; the STT model warm must fire then, not at
    # TRANSCRIBING, so its cold load overlaps the user speaking. The warm runs on
    # a daemon thread, so wait on the stub's event with a generous bound.
    stt = FakeStt()
    rig = build(stt=stt)

    rig.pipeline.activate(source="айрис")

    assert stt.warm_event.wait(2.0), "STT warm was not triggered on activation"
    assert stt.warmed >= 1


def test_online_stt_is_not_warmed_on_activation() -> None:
    # Online recognition uses no local model, so activation must not spin one up.
    stt = FakeStt()
    rig = build(
        settings=settings_with(voice={"stt": {"mode": "online", "cloud_enabled": True}}),
        stt=stt,
    )

    rig.pipeline.activate(source="айрис")

    time.sleep(0.1)
    assert stt.warmed == 0
