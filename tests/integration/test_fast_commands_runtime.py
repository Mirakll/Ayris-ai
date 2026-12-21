"""Короткий путь с настоящими dispatcher, MacroEngine, реестром и SQLite.

Подменены только границы ОС и модель; ни один эффект не затрагивает рабочий стол.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from ayris.actions.base import Action, ActionCategory, ActionMeta, ActionParams
from ayris.actions.macros.engine import MacroEngine
from ayris.actions.registry import ActionRegistry
from ayris.actions.result import ActionResult
from ayris.actions.system.files import ExplorerSelection, FileInfo, observe_file
from ayris.audio.stt.base import AudioBuffer, TranscriptResult
from ayris.audio.tts.player import SpeechRequest, TtsPlayer
from ayris.audio.tts.service import TtsBridge
from ayris.core.config import Settings
from ayris.core.database import Database
from ayris.core.events import (
    AssistantReplied,
    BargeInDetected,
    CancelRequested,
    CommandCompleted,
    EventBus,
    IntentMatched,
    MusicCommandDetected,
    TtsFinished,
)
from ayris.core.models import Command, ExecutionResult
from ayris.core.pipeline import SOURCE_PTT, Pipeline, inline_runner
from ayris.core.pipeline_states import AudioOutputState, ManualScheduler, PipelineState
from ayris.core.repositories import Repositories, _redact_audit_value
from ayris.core.request_scope import RequestScope
from ayris.nlu.context import ContextObject, ContextSnapshot, DialogContext, ObjectKind, WindowInfo
from ayris.nlu.fast_commands import FastCommands
from ayris.nlu.llm.base import LlmClient, LlmMessage, LlmResponse, LlmTool, LlmToolCall
from ayris.nlu.llm.tools import RegistryGateway
from ayris.nlu.matcher import Matcher, Trigger, TriggerKind
from ayris.nlu.slot_types import SlotContext
from ayris.triggers.dispatcher import TriggerDispatcher


class CountingLlm(LlmClient):
    name = "counting"

    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self,
        messages: Sequence[LlmMessage],
        tools: Sequence[LlmTool] = (),
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> LlmResponse:
        self.calls += 1
        return LlmResponse(text="Ответ модели", engine=self.name)


class QuietMonitor:
    def replace_subscriptions(self, names: Any) -> None:
        pass

    def stop(self) -> None:
        pass


class QuietPlayback:
    """Очередь без аудиоустройства; события и подписка отмены — настоящие."""

    def __init__(self, bus: EventBus) -> None:
        self.requests: list[SpeechRequest] = []
        self.cancelled_scopes: list[RequestScope] = []
        self.cancel_all_calls = 0
        self.bridge = TtsBridge(bus, cast(TtsPlayer, self))

    def start(self, text: str, scope: RequestScope) -> SpeechRequest:
        request = SpeechRequest(text=text, request_id=f"speech:{scope.session_id}", scope=scope)
        self.requests.append(request)
        self.bridge.started(request, 1000)
        return request

    def finish(self, request: SpeechRequest, reason: str) -> bool:
        if request not in self.requests:
            return False
        self.requests.remove(request)
        self.bridge.finished(request, reason)
        return True

    def cancel_scope(self, scope: RequestScope) -> bool:
        self.cancelled_scopes.append(scope)
        requests = [request for request in self.requests if request.scope == scope]
        for request in requests:
            self.finish(request, "cancelled")
        return bool(requests)

    def cancel(self) -> bool:
        self.cancel_all_calls += 1
        requests = list(self.requests)
        for request in requests:
            self.finish(request, "cancelled")
        return bool(requests)


class InterruptingTts:
    """Вмешательство в живую RESPONDING без потоков и ожидания по часам."""

    def __init__(
        self, player: QuietPlayback, pipeline: Pipeline, on_wait: Callable[[], None]
    ) -> None:
        self.player = player
        self.pipeline = pipeline
        self.on_wait = on_wait
        self.request: SpeechRequest | None = None
        self.cancelled = False

    def say(self, text: str) -> InterruptingTts:
        self.request = self.player.start(text, self.pipeline.scope)
        return self

    @property
    def done(self) -> bool:
        return self.request is not None and self.request not in self.player.requests

    def cancel(self) -> bool:
        self.cancelled = True
        return self.request is not None and self.player.finish(self.request, "cancelled")

    def wait(self, timeout: float | None = None) -> bool:
        self.on_wait()
        assert self.request is not None
        self.player.finish(self.request, "completed")
        return True


class Recorder(Action):
    meta = ActionMeta("RecordTyped", ActionCategory.SYSTEM, "Записать параметры")

    class Params(ActionParams):
        first: int = 1
        second: int = 2
        label: str = "исходное"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, params: Params) -> ActionResult[None]:
        self.calls.append(params.model_dump())
        return ActionResult.done()


@dataclass
class Provider:
    rows: dict[str, tuple[ContextObject, ...]] = field(default_factory=dict)
    reads: list[tuple[str, str]] = field(default_factory=list)

    def targets(
        self, kind: str, query: str, snapshot: ContextSnapshot
    ) -> tuple[ContextObject, ...]:
        self.reads.append((kind, query))
        return self.rows.get(kind, ())

    def slot_context(self, snapshot: ContextSnapshot) -> SlotContext:
        return SlotContext(now=snapshot.at, step=10)


@dataclass
class Runtime:
    bus: EventBus
    pipeline: Pipeline
    registry: ActionRegistry
    context: DialogContext
    repos: Repositories
    dispatcher: TriggerDispatcher
    provider: Provider
    llm: CountingLlm
    now: list[datetime]
    foreground: list[WindowInfo]
    effects: list[tuple[str, dict[str, Any]]]
    matched: list[IntentMatched]
    completed: list[CommandCompleted]
    replies: list[AssistantReplied]

    def macro(
        self, phrase: str, *, template: bool = False, params: dict[str, Any] | None = None
    ) -> int:
        row = self.repos.commands.create(
            Command(
                name="Моя команда",
                profile_id=self.context.profile_id or 1,
                actions=({"type": "RecordTyped", "params": params or {}},),
            )
        )
        assert row.id is not None
        trigger = self.repos.triggers.add_voice(row.id, phrase, fuzzy=False)
        self.pipeline.set_matcher(
            Matcher.from_triggers(
                [
                    Trigger(
                        id=trigger.id or 1,
                        command_id=row.id,
                        pattern=phrase,
                        fuzzy=False,
                        kind=TriggerKind.TEMPLATE if template else TriggerKind.PHRASE,
                    )
                ]
            )
        )
        self.dispatcher.reload()
        return row.id

    def target(
        self, kind: ObjectKind, value: str, params: Mapping[str, Any], *, name: str = "цель"
    ) -> ContextObject:
        return ContextObject(
            kind=kind,
            name=name,
            value=value,
            at=self.now[0],
            source="test:observed",
            verified=True,
            params=params,
            profile_id=self.context.profile_id,
            window_identity=(
                self.foreground[0].identity
                if kind in (ObjectKind.WINDOW, ObjectKind.FILE)
                else None
            ),
        )

    def action(
        self,
        name: str,
        *,
        dangerous: bool = False,
        admin: bool = False,
        before: Callable[[], None] | None = None,
        ok: bool = True,
        data: Mapping[str, Any] | None = None,
    ) -> None:
        # Реальные схемы параметров, синтетический backend: проверяем весь вход
        # реестра, не трогая громкость, таймеры и окна пользователя.
        from ayris.actions.media.smtc import YMNext, YMPause, YMPlay
        from ayris.actions.system.apps import RunApp
        from ayris.actions.system.audio import AdjustVolume, SetVolume
        from ayris.actions.system.windows import CloseWindow, FocusWindow
        from ayris.actions.timers.actions import CancelTimer, ListTimers, SetTimer

        base = {
            c.meta.name: c
            for c in (
                YMNext,
                YMPause,
                YMPlay,
                RunApp,
                AdjustVolume,
                SetVolume,
                FileInfo,
                CloseWindow,
                FocusWindow,
                CancelTimer,
                ListTimers,
                SetTimer,
            )
        }[name]
        effects = self.effects

        class Recorded(base):
            meta = replace(base.meta, is_dangerous=dangerous, require_admin=admin)

            def run(self, params: Any) -> ActionResult[None]:
                if before is not None:
                    before()
                effects.append((name, params.model_dump()))
                return ActionResult(
                    ok=ok,
                    message_ru="Выполнено" if ok else "Цель исчезла",
                    data=data or {"verified": ok},
                )

        self.registry.add(Recorded, replace=True)


def observed_file_selection(
    runtime: Runtime, directory: Path, monkeypatch: pytest.MonkeyPatch, *names: str
) -> tuple[ExplorerSelection, tuple[ContextObject, ...]]:
    """Снимок только временных файлов; настоящий Explorer не опрашивается."""
    from ayris.actions.system import files
    from ayris.core.config import FilesActionsConfig

    monkeypatch.setattr(files, "_config", lambda: FilesActionsConfig(allowed_dirs=[str(directory)]))
    paths = tuple(directory / name for name in names)
    for index, path in enumerate(paths, 1):
        path.write_text(f"Синтетический файл {index}", encoding="utf-8")
    window = runtime.foreground[0]
    selection = ExplorerSelection(
        hwnd=window.hwnd,
        pid=window.pid,
        view_hwnd=window.hwnd + 1000,
        folder=str(directory.resolve()),
        items=tuple(observe_file(str(path.resolve())) for path in paths),
    )
    targets = tuple(
        runtime.target(
            ObjectKind.FILE,
            item.path,
            {"path": item.path, "expected_selection": selection.model_dump(mode="json")},
            name=Path(item.path).name,
        )
        for item in selection.items
    )
    return selection, targets


@pytest.fixture
def runtime(tmp_path: Path) -> Iterator[Runtime]:
    db = Database.open(tmp_path / "fast.db")
    repos = Repositories(db)
    profile = repos.profiles.create("Тест быстрых команд", activate=True)
    bus = EventBus(thread_id=None)
    registry = ActionRegistry(
        bus=bus, audit=repos.audit, audit_enabled=lambda: True, is_elevated=lambda: False
    )
    registry.add(Recorder)
    engine = MacroEngine(registry, bus=bus)
    dispatcher = TriggerDispatcher(
        bus, repos, engine, profile.id or 1, monitor=QuietMonitor(), scheduler=ManualScheduler()
    )
    now = [datetime.now(UTC)]
    foreground = [WindowInfo(title="Редактор", process="editor.exe", pid=100, hwnd=10)]
    context = DialogContext(
        profile_id=profile.id,
        autosave=False,
        clock=lambda: now[0],
        window_probe=lambda: foreground[0],
    )
    context.attach(bus, track_answers=False)
    provider = Provider()
    llm = CountingLlm()
    pipeline = Pipeline(
        bus,
        matcher=Matcher.from_triggers([]),
        context=context,
        fast_commands=FastCommands(provider),
        gateway=RegistryGateway(registry),
        llm=llm,
        actions=None,
        wait_for_commands=True,
        runner=inline_runner,
        scheduler=ManualScheduler(),
        settings=Settings.model_validate({"ai": {"fallback_to_llm": False}}),
    )
    pipeline.attach()
    matched: list[IntentMatched] = []
    completed: list[CommandCompleted] = []
    replies: list[AssistantReplied] = []
    for cls, dest in (
        (IntentMatched, matched),
        (CommandCompleted, completed),
        (AssistantReplied, replies),
    ):
        bus.subscribe(cls, dest.append, weak=False)
    rig = Runtime(
        bus,
        pipeline,
        registry,
        context,
        repos,
        dispatcher,
        provider,
        llm,
        now,
        foreground,
        [],
        matched,
        completed,
        replies,
    )
    try:
        yield rig
    finally:
        pipeline.close()
        context.detach()
        dispatcher.close()
        engine.shutdown()
        registry.shutdown()
        db.close()


@pytest.fixture
def playback(runtime: Runtime) -> Iterator[QuietPlayback]:
    player = QuietPlayback(runtime.bus)
    try:
        yield player
    finally:
        player.bridge.close()


@pytest.mark.parametrize(
    "ai", [{"fallback_to_llm": False}, {"fallback_to_llm": True}, {"free_chat": True}]
)
def test_macro_and_repeat_use_dispatcher_once_in_every_mode(
    runtime: Runtime, ai: dict[str, bool]
) -> None:
    r = runtime
    r.pipeline.apply_settings(Settings.model_validate({"ai": ai}))
    command_id = r.macro("потише")
    for phrase in ("потише", "ещё раз", "ещё раз"):
        result = r.pipeline.run_text(phrase)
        assert result.outcome is ExecutionResult.OK
        assert result.command_id == command_id
    record = r.registry.get("RecordTyped")
    assert isinstance(record, Recorder)
    assert len(record.calls) == len(r.matched) == len(r.completed) == 3
    assert len({event.request_id for event in r.matched}) == 3
    assert r.provider.reads == []
    assert r.llm.calls == 0
    assert len(r.repos.audit.recent()) == 3


def test_multislot_clarification_preserves_known_values_and_original_deadline(
    runtime: Runtime,
) -> None:
    r = runtime
    r.macro(
        "числа {first:int} и {second:int} для {label:query}",
        template=True,
        params={"first": "{first}", "second": "{second}", "label": "{label}"},
    )
    r.pipeline.run_text("числа что и куда для заметки")
    first = r.context.pending()
    assert first is not None
    assert r.matched == []
    r.now[0] += timedelta(seconds=2)
    r.pipeline.run_text("17")
    second = r.context.pending()
    assert second is not None
    assert second.at == first.at
    assert second.request_id == first.request_id
    result = r.pipeline.run_text("23")
    assert result.outcome is ExecutionResult.OK
    assert len(r.matched) == len(r.completed) == 1
    record = r.registry.get("RecordTyped")
    assert isinstance(record, Recorder)
    assert record.calls == [{"first": 17, "second": 23, "label": "заметки"}]


@pytest.mark.parametrize(
    ("phrase", "action", "kind", "params"),
    [
        ("потише", "AdjustVolume", ObjectKind.DEVICE, {"device_id": "endpoint:1"}),
        ("громкость 35", "SetVolume", ObjectKind.DEVICE, {"device_id": "endpoint:1"}),
        ("пауза", "YMPause", ObjectKind.PLAYER, {"player_id": "smtc:1"}),
        ("продолжи музыку", "YMPlay", ObjectKind.PLAYER, {"player_id": "smtc:1"}),
        ("следующий трек", "YMNext", ObjectKind.PLAYER, {"player_id": "smtc:1"}),
        (
            "открой редактор",
            "RunApp",
            ObjectKind.APP,
            {"app": "editor", "expected_app_id": "editor", "expected_target": "C:/editor.exe"},
        ),
        ("переключись на редактор", "FocusWindow", ObjectKind.WINDOW, {"hwnd": 10, "pid": 100}),
        (
            "закрой это окно",
            "CloseWindow",
            ObjectKind.WINDOW,
            {"hwnd": 10, "pid": 100, "require_foreground": True},
        ),
        ("таймер на 5 минут", "SetTimer", ObjectKind.TIMER, {}),
        ("покажи таймеры", "ListTimers", ObjectKind.TIMER, {}),
    ],
)
def test_local_priority_catalog_never_attempts_network(
    runtime: Runtime,
    monkeypatch: pytest.MonkeyPatch,
    phrase: str,
    action: str,
    kind: ObjectKind,
    params: dict[str, Any],
) -> None:
    r = runtime
    attempts: list[str] = []

    def network(*args: Any, **kwargs: Any) -> None:
        attempts.append(str(args))
        raise AssertionError("локальная команда вызвала сеть")

    monkeypatch.setattr("socket.getaddrinfo", network)
    monkeypatch.setattr("socket.socket.connect", network)
    r.action(action)
    source = {
        ObjectKind.DEVICE: "audio",
        ObjectKind.PLAYER: "player",
        ObjectKind.APP: "app",
        ObjectKind.WINDOW: "window",
        ObjectKind.TIMER: "timer",
    }[kind]
    target = r.target(kind, "stable:1", params)
    r.provider.rows[source] = (target,)
    r.provider.rows["foreground"] = (target,)
    result = r.pipeline.run_text(phrase)
    assert result.outcome is ExecutionResult.OK
    assert [name for name, _ in r.effects] == [action]
    assert attempts == []
    assert r.llm.calls == 0
    rows = r.repos.audit.recent()
    assert len(rows) == 1 and rows[0].result is ExecutionResult.OK


def test_music_volume_commands_leave_system_volume_to_explicit_requests(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ayris.actions.media import ym_player
    from ayris.actions.media.smtc import MusicCommand

    r = runtime
    player = ym_player.YMPlayer(history_path=tmp_path / "music.json")
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    monkeypatch.setattr(player, "_run_playback", lambda _run: None)
    player.add_listener(r.pipeline.music_state_changed)
    r.registry.add(MusicCommand)
    r.action("AdjustVolume")
    r.provider.rows["audio"] = (r.target(ObjectKind.DEVICE, "pc", {"device_id": "pc"}),)

    assert r.pipeline.run_text("тише").outcome is ExecutionResult.OK
    player._start_track(ym_player.YMTrack("a", "Трек", ""))
    for phrase, level in (("громкость музыки пятьдесят", 50), ("громче", 55), ("тише", 50)):
        assert r.pipeline.run_text(phrase).outcome is ExecutionResult.OK
        assert r.replies[-1].text == f"Громкость музыки {level}%."
        assert not r.replies[-1].spoken

    r.bus.publish(
        MusicCommandDetected(
            phrase="громкость музыки двадцать пять",
            confidence=0.95,
            generation=r.pipeline._music_generation,
        )
    )
    assert r.replies[-1].text == "Громкость музыки 25%."
    assert not r.replies[-1].spoken
    assert r.pipeline.run_text("громкость музыки 53").outcome is ExecutionResult.ERROR
    assert player._volume == 0.25
    assert r.pipeline.run_text("громкость музыки 95").outcome is ExecutionResult.OK
    assert r.pipeline.run_text("громче").outcome is ExecutionResult.OK
    assert r.replies[-1].text == "Громкость музыки 100%."
    r.bus.publish(
        MusicCommandDetected(
            phrase="громче", confidence=0.95, generation=r.pipeline._music_generation
        )
    )
    assert r.replies[-1].text == "Громкость музыки 100% (+10 дБ)."
    for boost in (20, 30, 40, 50, 50):
        assert r.pipeline.run_text("громче").outcome is ExecutionResult.OK
        assert r.replies[-1].text == f"Громкость музыки 100% (+{boost} дБ)."
        assert not r.replies[-1].spoken
    assert r.pipeline.run_text("тише").outcome is ExecutionResult.OK
    assert r.replies[-1].text == "Громкость музыки 100% (+40 дБ)."

    for phrase in ("сделай громкость выше", "сделай громкость ниже"):
        assert r.pipeline.run_text(phrase).outcome is ExecutionResult.OK
    assert player._volume == 1.0 and player._boost_db == 40
    for phrase, message in (
        ("громкость музыки 100", "Громкость музыки 100%."),
        ("тише", "Громкость музыки 95%."),
        ("громче", "Громкость музыки 100%."),
        ("громче", "Громкость музыки 100% (+10 дБ)."),
        ("тише", "Громкость музыки 100%."),
        ("громче", "Громкость музыки 100% (+10 дБ)."),
        ("громкость музыки 25", "Громкость музыки 25%."),
    ):
        assert r.pipeline.run_text(phrase).outcome is ExecutionResult.OK
        assert r.replies[-1].text == message
    assert player._volume == 0.25
    assert player._boost_db == 0
    assert [(name, params["direction"]) for name, params in r.effects] == [
        ("AdjustVolume", "down"),
        ("AdjustVolume", "up"),
        ("AdjustVolume", "down"),
    ]
    assert r.llm.calls == 0
    player.stop()


@pytest.mark.parametrize("input_source", ["text", "ptt"])
def test_stop_after_an_agent_failure_pauses_music_and_accepts_the_next_request(
    runtime: Runtime,
    monkeypatch: pytest.MonkeyPatch,
    input_source: str,
) -> None:
    r = runtime
    r.action("YMPause")
    r.action("SetVolume")
    r.provider.rows["player"] = (r.target(ObjectKind.PLAYER, "smtc:1", {"player_id": "smtc:1"}),)
    r.provider.rows["audio"] = (r.target(ObjectKind.DEVICE, "audio:1", {"device_id": "audio:1"}),)

    class FailedClick(Action):
        meta = ActionMeta(name="UiClick", category=ActionCategory.CAPTURE, title_ru="Клик")

        class Params(ActionParams):
            name: str = "Open"
            window: str = "Application"

        def run(self, params: Params) -> ActionResult[None]:
            return ActionResult.failed("Найдено несколько элементов")

    class RepeatingLlm(CountingLlm):
        def complete(
            self,
            messages: Sequence[LlmMessage],
            tools: Sequence[LlmTool] = (),
            *,
            temperature: float | None = None,
            max_tokens: int | None = None,
            cancel: Callable[[], bool] | None = None,
        ) -> LlmResponse:
            self.calls += 1
            return LlmResponse(tool_calls=(LlmToolCall("UiClick", {}),))

    r.registry.add(FailedClick)
    llm = RepeatingLlm()
    r.pipeline.set_llm(llm)
    r.pipeline.apply_settings(
        Settings.model_validate(
            {"ai": {"free_chat": True, "agent_mode": True, "provider": "gemini"}}
        )
    )
    failed = r.pipeline.run_text("зайди в библиотеку и открой объект")
    assert failed.outcome is ExecutionResult.ERROR
    assert "повторяется" in failed.spoken
    assert r.pipeline.state is PipelineState.IDLE and not r.pipeline.session_id
    model_calls = llm.calls
    if input_source == "text":
        stopped = r.pipeline.run_text("стоп")
    else:

        class StopStt:
            def warm(self) -> None:
                pass

            def transcribe(self, audio: AudioBuffer) -> TranscriptResult:
                return TranscriptResult(
                    text="стоп",
                    confidence=1.0,
                    engine="recorded",
                    duration_ms=audio.duration_ms,
                    inference_ms=0.0,
                )

        monkeypatch.setattr(r.pipeline, "_stt", StopStt())
        assert r.pipeline.activate(source=SOURCE_PTT)
        assert r.pipeline.submit_audio(AudioBuffer(pcm=b"\x01\x00" * 8000))
        stopped = r.pipeline.traces()[-1]
    assert stopped is not None and stopped.outcome is ExecutionResult.OK
    assert [name for name, _params in r.effects] == ["YMPause"]
    assert llm.calls == model_calls
    assert r.replies[-1].text and not r.replies[-1].spoken
    again = r.pipeline.run_text("громкость 50")
    assert again.outcome is ExecutionResult.OK
    assert [name for name, _params in r.effects] == ["YMPause", "SetVolume"]
    assert r.pipeline.state is PipelineState.IDLE and not r.pipeline.session_id


def test_stop_during_an_action_cancels_it_without_pausing_music(runtime: Runtime) -> None:
    r = runtime
    r.action("YMPause")
    r.provider.rows["player"] = (r.target(ObjectKind.PLAYER, "smtc:1", {"player_id": "smtc:1"}),)
    r.provider.rows["app"] = (
        r.target(
            ObjectKind.APP,
            "editor",
            {"app": "editor", "expected_app_id": "editor", "expected_target": "C:/editor.exe"},
        ),
    )
    stops: list[ExecutionResult] = []
    r.action("RunApp", before=lambda: stops.append(r.pipeline.run_text("стоп").outcome))
    result = r.pipeline.run_text("открой редактор")
    assert result.outcome is ExecutionResult.CANCELLED
    assert result.trace is not None
    assert result.trace.payload["dialogue_outcome"] == ExecutionResult.CANCELLED.value
    assert result.trace.payload["action_outcome"] == ExecutionResult.OK.value
    assert stops == [ExecutionResult.CANCELLED]
    assert all(name != "YMPause" for name, _params in r.effects)
    assert r.pipeline.state is PipelineState.IDLE


@pytest.mark.parametrize("occupied", ["pending", "output"])
def test_stop_cancels_a_question_or_detached_speech(runtime: Runtime, occupied: str) -> None:
    r = runtime
    r.action("YMPause")
    r.provider.rows["player"] = (r.target(ObjectKind.PLAYER, "smtc:1", {"player_id": "smtc:1"}),)
    if occupied == "pending":
        r.pipeline.run_text("поставь таймер")
        assert r.context.pending() is not None
    else:
        r.pipeline.output_state_changed(True)
    result = r.pipeline.run_text("стоп")
    assert result.outcome is ExecutionResult.CANCELLED
    assert r.context.pending() is None and not r.effects
    if occupied == "output":
        r.pipeline.output_state_changed(False)


def test_idle_stop_with_no_player_answers_without_calling_the_model(runtime: Runtime) -> None:
    r = runtime
    result = r.pipeline.run_text("стоп")
    assert result.spoken and r.replies[-1].text
    assert not r.effects and r.llm.calls == 0


def test_file_choice_keeps_original_path_and_complete_selection(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = runtime
    r.action("FileInfo")
    selection, targets = observed_file_selection(
        r, tmp_path, monkeypatch, "first.txt", "second.txt"
    )
    r.provider.rows["file"] = targets
    r.pipeline.run_text("сведения о выбранном файле")
    pending = r.context.pending()
    assert pending is not None and r.effects == []
    assert pending.choices == targets
    assert r.repos.audit.recent() == []
    # Обновление списка провайдера не переадресует уже заданный вопрос.
    r.provider.rows["file"] = (targets[0],)
    result = r.pipeline.run_text("второй")
    expected = FileInfo.Params(path=selection.items[1].path, expected_selection=selection)
    assert result.outcome is ExecutionResult.OK
    assert r.effects == [("FileInfo", expected.model_dump())]
    assert r.provider.reads == [("file", "")]
    assert r.context.pending() is None
    assert r.llm.calls == 0
    command = r.context.snapshot().command
    assert command is not None and command.action == "FileInfo"
    assert command.target == targets[1]
    rows = r.repos.audit.recent()
    assert len(rows) == 1
    assert rows[0].command_name == "FileInfo" and rows[0].result is ExecutionResult.OK
    assert rows[0].params == _redact_audit_value(expected.model_dump(mode="json"))
    assert rows[0].session_id == result.session_id


@pytest.mark.parametrize("change", ["window", "profile", "expiry"])
def test_stale_file_choice_does_not_reach_registry(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    r = runtime
    r.action("FileInfo")
    _, targets = observed_file_selection(r, tmp_path, monkeypatch, "first.txt", "second.txt")
    r.provider.rows["file"] = targets
    r.pipeline.run_text("размер выбранного файла")
    assert r.context.pending() is not None
    if change == "window":
        r.foreground[0] = WindowInfo(title="Иное", process="new.exe", pid=300, hwnd=30)
    elif change == "profile":
        r.context.reset(profile_id=999)
    else:
        r.now[0] += timedelta(seconds=120)
    r.pipeline.run_text("второй")
    assert r.context.pending() is None
    assert r.effects == []
    assert r.repos.audit.recent() == []
    assert r.provider.reads == [("file", "")]
    assert r.llm.calls == 0


@pytest.mark.parametrize("phrase", ["сведения об этом файле", "ещё раз"])
def test_restored_file_reference_cannot_authorize_action(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phrase: str
) -> None:
    r = runtime
    r.action("FileInfo")
    selection, targets = observed_file_selection(r, tmp_path, monkeypatch, "restored.txt")
    r.context.snapshot()
    r.context.remember_target(targets[0])
    r.context.remember_command(
        action="FileInfo",
        phrase="сведения о выбранном файле",
        slots=FileInfo.Params(
            path=selection.items[0].path, expected_selection=selection
        ).model_dump(mode="json"),
        target=targets[0],
    )
    r.context.save()
    assert r.context.restore()
    restored = r.context.snapshot()
    assert len(restored.objects) == 1
    assert restored.objects[0].kind is ObjectKind.FILE
    assert not restored.objects[0].verified and restored.objects[0].params == {}
    assert not restored.target_is_current(restored.objects[0])
    assert restored.command is not None and restored.command.target is None
    r.pipeline.run_text(phrase)
    assert r.effects == []
    assert r.repos.audit.recent() == []
    assert r.context.pending() is None
    assert r.provider.reads == ([] if phrase == "ещё раз" else [("file", "")])
    assert r.llm.calls == 0


@pytest.mark.parametrize(
    "phrase",
    [
        "сведения о выбранном файле",
        "размер выбранного файла",
        "что это за файл",
        "сведения об этом файле",
    ],
)
def test_current_explorer_selection_uses_local_file_action_and_audit(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phrase: str
) -> None:
    from ayris.actions import fast_targets

    r = runtime
    r.foreground[0] = WindowInfo(title="Временная папка", process="explorer.exe", pid=100, hwnd=10)
    selection, _ = observed_file_selection(r, tmp_path, monkeypatch, "selected.txt")
    observations: list[tuple[int, int]] = []
    network_attempts: list[str] = []

    def selected(hwnd: int, pid: int) -> ExplorerSelection:
        observations.append((hwnd, pid))
        return selection

    def network(*args: Any, **kwargs: Any) -> None:
        network_attempts.append(str(args))
        raise AssertionError("сведения о выбранном файле вызвали сеть")

    monkeypatch.setattr("socket.getaddrinfo", network)
    monkeypatch.setattr("socket.socket.connect", network)
    monkeypatch.setattr(fast_targets, "get_explorer_selection", selected)
    monkeypatch.setattr(
        r.pipeline, "_fast_commands", FastCommands(fast_targets.SystemTargetProvider())
    )
    r.action("FileInfo")
    result = r.pipeline.run_text(phrase)
    expected = FileInfo.Params(path=selection.items[0].path, expected_selection=selection)
    assert result.outcome is ExecutionResult.OK
    assert observations == [(10, 100)]
    assert r.effects == [("FileInfo", expected.model_dump())]
    assert network_attempts == [] and r.llm.calls == 0
    command = r.context.snapshot().command
    assert command is not None and command.target is not None
    assert command.target.kind is ObjectKind.FILE
    assert command.target.source == "explorer_selection" and command.target.verified
    assert command.target.value == selection.items[0].path
    assert command.target.window_identity == (10, 100)
    rows = r.repos.audit.recent()
    assert len(rows) == 1 and rows[0].command_name == "FileInfo"
    assert rows[0].result is ExecutionResult.OK
    assert rows[0].params == _redact_audit_value(expected.model_dump(mode="json"))
    assert rows[0].session_id == result.session_id


def test_completed_clarification_keeps_choice_while_bridge_stops_old_tts(
    runtime: Runtime, playback: QuietPlayback
) -> None:
    r = runtime
    cancelled: list[CancelRequested] = []
    finished: list[TtsFinished] = []
    r.bus.subscribe(CancelRequested, cancelled.append, weak=False)
    r.bus.subscribe(TtsFinished, finished.append, weak=False)
    r.action("CloseWindow")
    one = r.target(ObjectKind.WINDOW, "10:100", {"hwnd": 10, "pid": 100}, name="Редактор")
    two = r.target(ObjectKind.WINDOW, "20:200", {"hwnd": 20, "pid": 200}, name="Браузер")
    r.provider.rows["window"] = (one, two)
    question = r.pipeline.run_text("закрой это")
    assert r.context.pending() is not None and r.effects == []
    old_scope = r.pipeline.latest_scope
    assert old_scope.session_id == question.session_id
    tail = playback.start(r.replies[-1].text, old_scope)
    other = SpeechRequest(
        text="Независимая озвучка",
        request_id="other",
        scope=RequestScope(session_id="other", generation=1),
    )
    playback.requests.append(other)
    assert r.pipeline.state is PipelineState.IDLE
    assert r.pipeline.audio_output_state is AudioOutputState.PLAYING
    r.provider.rows["window"] = (one,)
    result = r.pipeline.run_text("2")
    assert result.outcome is ExecutionResult.OK
    assert len(r.effects) == 1
    assert r.effects[0][1]["hwnd"] == 20 and r.effects[0][1]["pid"] == 200
    assert r.provider.reads == [("window", "")]
    assert r.context.pending() is None
    assert len(cancelled) == 1
    assert cancelled[0].scope == old_scope and cancelled[0].completed_turn
    assert playback.cancelled_scopes == [old_scope]
    assert playback.cancel_all_calls == 0
    assert playback.requests == [other]
    assert [(event.request_id, event.reason) for event in finished] == [
        (tail.request_id, "cancelled")
    ]
    assert r.pipeline.audio_output_state is AudioOutputState.IDLE


@pytest.mark.parametrize("answer", ["17", "не число"])
@pytest.mark.parametrize("interrupt", ["cancel", "barge_in"])
def test_interrupting_live_clarification_clears_pending_owned_by_new_turn(
    runtime: Runtime,
    playback: QuietPlayback,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    interrupt: str,
) -> None:
    r = runtime
    r.macro(
        "числа {first:int} и {second:int} для {label:query}",
        template=True,
        params={"first": "{first}", "second": "{second}", "label": "{label}"},
    )
    first = r.pipeline.run_text("числа что и куда для заметки")
    original = r.context.pending()
    assert original is not None
    cancelled: list[CancelRequested] = []
    input_updates: list[dict[str, Any]] = []
    pending_before_cancel_delivery: list[bool] = []
    genuine_before_cancel_delivery: list[int] = []
    r.bus.subscribe(CancelRequested, cancelled.append, weak=False)

    def observe_barge_in(_event: BargeInDetected) -> None:
        pending_before_cancel_delivery.append(r.context.pending() is not None)
        genuine_before_cancel_delivery.append(sum(not event.completed_turn for event in cancelled))

    r.bus.subscribe(BargeInDetected, observe_barge_in, weak=False)
    monkeypatch.setattr(r.pipeline, "_audio_control", input_updates.append)
    r.now[0] += timedelta(seconds=2)

    def interrupt_answer() -> None:
        pending = r.context.pending()
        scope = r.pipeline.scope
        assert pending is not None
        assert pending.request_id == original.request_id == first.session_id
        assert pending.at == original.at
        assert pending.owner_request_id == scope.session_id != first.session_id
        assert r.pipeline.state is PipelineState.RESPONDING
        assert r.pipeline.audio_output_state is AudioOutputState.PLAYING
        if interrupt == "cancel":
            assert r.pipeline.cancel(reason="отмена пользователем")
        else:
            input_state = next(
                (update for update in reversed(input_updates) if "generation" in update), None
            )
            assert input_state is not None
            r.bus.publish(
                BargeInDetected(
                    phrase="айрис",
                    confidence=0.95,
                    input_generation=input_state["generation"],
                    sample_position=320,
                    scope=scope,
                )
            )
            assert r.pipeline.state is PipelineState.LISTENING
            assert r.pipeline.scope.active and r.pipeline.scope != scope
            assert input_updates[-1]["barge_in_position"] == 320

    tts = InterruptingTts(playback, r.pipeline, interrupt_answer)
    monkeypatch.setattr(r.pipeline, "_tts", tts)
    result = r.pipeline.run_text(answer)
    assert result.outcome is ExecutionResult.CANCELLED
    assert pending_before_cancel_delivery == ([False] if interrupt == "barge_in" else [])
    assert genuine_before_cancel_delivery == ([0] if interrupt == "barge_in" else [])
    assert r.context.pending() is None
    assert tts.cancelled and tts.done
    assert playback.requests == [] and playback.cancel_all_calls == 0
    genuine = [event for event in cancelled if not event.completed_turn]
    assert len(genuine) == 1 and genuine[0].scope.session_id == result.session_id
    assert playback.cancelled_scopes[-1] == genuine[0].scope
    assert r.pipeline.audio_output_state is AudioOutputState.IDLE
    assert r.effects == r.matched == r.completed == []
    record = r.registry.get("RecordTyped")
    assert isinstance(record, Recorder) and record.calls == []


def test_cancelling_listening_for_clarification_drops_original_pending(runtime: Runtime) -> None:
    r = runtime
    r.action("CloseWindow")
    r.provider.rows["window"] = (r.target(ObjectKind.WINDOW, "20:200", {"hwnd": 20, "pid": 200}),)
    r.pipeline.run_text("закрой это")
    original = r.context.pending()
    assert original is not None
    session_id = r.pipeline.activate(source=SOURCE_PTT)
    current = r.context.pending()
    assert current is not None and current.request_id == original.request_id != session_id
    assert current.owner_request_id == session_id
    assert r.pipeline.state is PipelineState.LISTENING
    assert r.pipeline.cancel(reason="отмена до ответа")
    assert r.context.pending() is None
    assert r.effects == []


@pytest.mark.parametrize("change", ["window", "profile", "expiry"])
def test_stale_clarification_cannot_close_any_window(runtime: Runtime, change: str) -> None:
    r = runtime
    r.action("CloseWindow")
    r.provider.rows["window"] = (r.target(ObjectKind.WINDOW, "20:200", {"hwnd": 20, "pid": 200}),)
    r.pipeline.run_text("закрой это")
    assert r.context.pending() is not None
    if change == "window":
        r.foreground[0] = WindowInfo(title="Иное", process="new.exe", pid=300, hwnd=30)
    elif change == "profile":
        r.context.reset(profile_id=999)
    else:
        r.now[0] += timedelta(seconds=120)
    r.pipeline.run_text("1")
    assert r.effects == []
    assert r.repos.audit.recent() == []


@pytest.mark.parametrize("gate", ["confirmation", "admin", "postcondition"])
def test_builtin_failures_are_not_recorded_as_success(runtime: Runtime, gate: str) -> None:
    r = runtime
    r.action(
        "CloseWindow",
        dangerous=gate == "confirmation",
        admin=gate == "admin",
        ok=gate != "postcondition",
    )
    r.registry.set_confirmation(lambda _: False)
    r.provider.rows["foreground"] = (
        r.target(ObjectKind.WINDOW, "10:100", {"hwnd": 10, "pid": 100}),
    )
    result = r.pipeline.run_text("закрой это окно")
    assert result.outcome is not ExecutionResult.OK
    assert len(r.effects) == (1 if gate == "postcondition" else 0)
    assert r.context.snapshot().command is None
    assert r.repos.audit.recent()[0].result is not ExecutionResult.OK


@pytest.mark.parametrize(
    "phrase",
    [
        "Дальше расскажи, что было вчера",
        "Я не знаю, что делать дальше",
        "открой что-то несуществующее",
        "громкость -5",
        "таймер на -5 минут",
    ],
)
def test_local_negative_phrases_have_no_effect(runtime: Runtime, phrase: str) -> None:
    result = runtime.pipeline.run_text(phrase)
    assert result.outcome is ExecutionResult.UNMATCHED
    assert runtime.effects == runtime.matched == []
    assert runtime.llm.calls == 0


def test_confirmed_macro_repeat_still_uses_dispatcher(runtime: Runtime) -> None:
    r = runtime
    command_id = r.macro("моя команда")
    r.pipeline.run_text("моя команда")
    previous = r.context.snapshot().command
    assert previous is not None
    r.context.remember_command(
        command_id=command_id,
        action=previous.action,
        phrase=previous.phrase,
        slots=previous.slots,
        dangerous=True,
    )
    r.pipeline.run_text("ещё раз")
    assert r.context.pending() is not None
    assert len(r.matched) == 1
    result = r.pipeline.run_text("да")
    assert result.outcome is ExecutionResult.OK
    assert len(r.matched) == len(r.completed) == 2
    assert all(event.command_id == command_id for event in r.matched)
    assert len(r.repos.audit.recent()) == 2


def test_cancel_during_clarification_clears_repeat_and_publishes_cancel(runtime: Runtime) -> None:
    r = runtime
    cancelled: list[CancelRequested] = []
    r.bus.subscribe(CancelRequested, cancelled.append, weak=False)
    r.macro("моя команда")
    r.pipeline.run_text("моя команда")
    r.action("CloseWindow")
    r.provider.rows["window"] = (r.target(ObjectKind.WINDOW, "20:200", {"hwnd": 20, "pid": 200}),)
    r.pipeline.run_text("закрой это")
    assert r.context.pending() is not None
    result = r.pipeline.run_text("отмена")
    assert result.outcome is ExecutionResult.CANCELLED
    assert cancelled and cancelled[-1].scope.session_id == result.session_id
    assert r.context.pending() is None
    assert r.context.snapshot().command is None
    r.pipeline.run_text("ещё раз")
    assert len(r.matched) == 1 and r.effects == []


def test_builtin_repeat_requires_registry_confirmation_again(runtime: Runtime) -> None:
    r = runtime
    confirmations: list[str] = []

    def confirm(request: Any) -> bool:
        confirmations.append(str(request))
        return True

    r.registry.set_confirmation(confirm)
    r.action("CloseWindow", dangerous=True)
    r.provider.rows["foreground"] = (
        r.target(ObjectKind.WINDOW, "10:100", {"hwnd": 10, "pid": 100}),
    )
    r.pipeline.run_text("закрой это окно")
    r.pipeline.run_text("ещё раз")
    assert r.context.pending() is not None
    result = r.pipeline.run_text("да")
    assert result.outcome is ExecutionResult.OK
    assert len(confirmations) == len(r.effects) == 2
    assert len(r.repos.audit.recent()) == 2


def test_set_timer_then_cancel_last_uses_observed_timer_id(runtime: Runtime) -> None:
    r = runtime
    fire_at = (r.now[0] + timedelta(minutes=5)).isoformat()
    r.action("SetTimer", data={"timer_id": 91, "fire_at": fire_at, "verified": True})
    r.action("CancelTimer")
    r.pipeline.run_text("таймер на 5 минут")
    result = r.pipeline.run_text("отмени последний таймер")
    assert result.outcome is ExecutionResult.OK
    name, params = r.effects[-1]
    assert name == "CancelTimer" and params["timer_id"] == 91
    assert params["expected_fire_at"] == datetime.fromisoformat(fire_at)
    assert r.provider.reads == []


@pytest.mark.parametrize("verified", [False, True])
def test_only_verified_open_result_becomes_window_context(runtime: Runtime, verified: bool) -> None:
    r = runtime
    r.action("RunApp", data={"hwnd": 20, "pid": 200, "title": "Браузер", "verified": verified})
    r.provider.rows["app"] = (
        r.target(
            ObjectKind.APP,
            "browser",
            {"app": "browser", "expected_app_id": "browser", "expected_target": "C:/browser.exe"},
        ),
    )
    r.pipeline.run_text("открой браузер")
    windows = [item for item in r.context.snapshot().objects if item.kind is ObjectKind.WINDOW]
    assert len(windows) == int(verified)


@pytest.mark.parametrize("change", ["profile", "expiry", "disabled_ttl"])
def test_context_change_during_confirmation_prevents_effect(runtime: Runtime, change: str) -> None:
    r = runtime

    def confirm(request: Any) -> bool:
        if change == "profile":
            r.context.reset(profile_id=999)
        elif change == "expiry":
            r.now[0] += timedelta(seconds=r.context.ttl.objects + 1)
        else:
            r.context.configure(replace(r.context.ttl, objects=0))
        return True

    r.registry.set_confirmation(confirm)
    r.action("CloseWindow", dangerous=True)
    r.provider.rows["foreground"] = (
        r.target(ObjectKind.WINDOW, "10:100", {"hwnd": 10, "pid": 100}),
    )
    result = r.pipeline.run_text("закрой это окно")
    assert result.outcome is ExecutionResult.CANCELLED
    assert r.effects == []
    assert r.repos.audit.recent()[0].result is ExecutionResult.CANCELLED


@pytest.mark.parametrize("changed", [False, True])
def test_remembered_window_checks_foreground_after_confirmation(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    from ayris.actions.system import apps, windows

    r = runtime
    records = {
        10: windows.WindowRecord(hwnd=10, pid=100, title="Редактор"),
        20: windows.WindowRecord(hwnd=20, pid=200, title="Браузер"),
    }
    closed: list[int] = []

    def close(hwnd: int) -> bool:
        closed.append(hwnd)
        records.pop(hwnd)
        return True

    backend = SimpleNamespace(describe=records.get, foreground=lambda: r.foreground[0].hwnd)
    monkeypatch.setattr(windows, "get_window_backend", lambda: backend)
    monkeypatch.setattr(apps, "get_launcher", lambda: SimpleNamespace(close_window=close))
    r.registry.add(windows.CloseWindow, replace=True)
    r.context.snapshot()
    r.context.remember_target(r.target(ObjectKind.WINDOW, "10:100", {"hwnd": 10, "pid": 100}))

    def confirm(request: Any) -> bool:
        if changed:
            r.foreground[0] = WindowInfo(hwnd=20, pid=200, title="Браузер")
        return True

    r.registry.set_confirmation(confirm)
    result = r.pipeline.run_text("закрой его")
    assert result.outcome is (ExecutionResult.ERROR if changed else ExecutionResult.OK)
    assert closed == ([] if changed else [10])
    assert r.repos.audit.recent()[0].result is result.outcome


def test_new_utterance_refreshes_cached_foreground(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayris.nlu import context as context_module

    r = runtime
    monkeypatch.setattr(context_module, "_probe_active_window", lambda: r.foreground[0])
    monkeypatch.setattr(r.context, "_window_probe", context_module.get_active_window)
    context_module.invalidate_active_window()
    try:
        r.context.snapshot()
        r.context.remember_target(r.target(ObjectKind.WINDOW, "10:100", {"hwnd": 10, "pid": 100}))
        r.foreground[0] = WindowInfo(hwnd=20, pid=200, title="Браузер")
        r.provider.rows["window"] = (
            r.target(ObjectKind.WINDOW, "20:200", {"hwnd": 20, "pid": 200}),
        )
        r.action("CloseWindow")
        r.pipeline.run_text("закрой его")
        assert r.effects == []
        assert r.context.snapshot().pending is not None
    finally:
        context_module.invalidate_active_window()
