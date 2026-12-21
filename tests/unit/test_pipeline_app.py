"""Task 47 wiring: workers as a lifecycle component and the text pipeline.

These check the composition seams :func:`~ayris.workers.manager.install_workers`
and :func:`~ayris.core.pipeline_app.install_pipeline` add to the application —
without spawning a real worker process (that needs models and a microphone) and
without a full :class:`~ayris.core.app.AyrisApp` (there is no fixture for a
started one). A light duck-typed application carries exactly the accessors the two
functions read, over a real in-memory database, event bus and state machine.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from ayris.audio.stt.base import STT_SAMPLE_RATE, TranscriptResult
from ayris.core.app import Component, LifecycleStage
from ayris.core.config import RestartScope, Settings, diff_settings
from ayris.core.database import Database, reset_database
from ayris.core.errors import TtsError
from ayris.core.events import (
    BargeInDetected,
    CommandCompleted,
    ConfigChanged,
    EventBus,
    IntentMatched,
    SpeechEnded,
    WakeWordDetected,
    WorkerReady,
)
from ayris.core.models import Command, ExecutionResult
from ayris.core.pipeline_app import install_pipeline
from ayris.core.repositories import Repositories
from ayris.core.state import StateMachine
from ayris.workers.manager import WorkerManager, install_workers
from ayris.workers.registry import WorkerKind

pytestmark = pytest.mark.unit


@dataclass
class _FakeApp:
    """Only what the two installers touch on :class:`AyrisApp`."""

    bus: EventBus
    state: StateMachine
    settings: Settings
    repositories: Repositories
    profile: object
    paths: object
    components: list[Component] = field(default_factory=list)
    restart_handlers: dict[RestartScope, list[object]] = field(default_factory=dict)

    def add_component(self, component: Component) -> None:
        self.components.append(component)

    def register_restart_handler(self, scope: RestartScope, handler: object) -> object:
        self.restart_handlers.setdefault(scope, []).append(handler)
        return lambda: None


@dataclass
class _Paths:
    logs_dir: Path
    root: Path


@pytest.fixture
def bus() -> Iterator[EventBus]:
    instance = EventBus(thread_id=None)
    yield instance
    instance.clear()


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    instance = Database.open(tmp_path / "ayris.db")
    yield instance
    instance.close()
    reset_database()


@pytest.fixture
def repos(database: Database) -> Repositories:
    return Repositories(database)


@pytest.fixture
def app(bus: EventBus, repos: Repositories, tmp_path: Path) -> _FakeApp:
    profile = repos.profiles.create("Тест", activate=True)
    # Подмена внешнего диспетчера подтверждает фактическое завершение команды.
    # Одного IntentMatched больше недостаточно для успешного результата.
    bus.subscribe(
        IntentMatched,
        lambda event: bus.publish(
            CommandCompleted(
                request_id=event.request_id, scope=event.scope, result=ExecutionResult.OK
            )
        ),
        weak=False,
    )
    return _FakeApp(
        bus=bus,
        state=StateMachine(bus),
        settings=Settings.model_validate({}),
        repositories=repos,
        profile=profile,
        paths=_Paths(logs_dir=tmp_path / "logs", root=tmp_path),
    )


# --------------------------------------------------------------------------- #
# workers as a lifecycle component
# --------------------------------------------------------------------------- #


def test_install_workers_registers_the_lifecycle_component(app: _FakeApp) -> None:
    manager = install_workers(app)
    try:
        assert isinstance(manager, WorkerManager)
        workers = [c for c in app.components if c.stage is LifecycleStage.WORKERS]
        assert len(workers) == 1
        component = workers[0]
        assert component.start is not None
        assert component.stop is not None
        assert component.kill is not None
    finally:
        manager.shutdown()


def test_install_workers_registers_a_handler_per_restart_scope(app: _FakeApp) -> None:
    manager = install_workers(app)
    try:
        for scope in (
            RestartScope.AUDIO,
            RestartScope.WAKE,
            RestartScope.STT,
            RestartScope.TTS,
            RestartScope.LLM,
        ):
            assert app.restart_handlers.get(scope)
    finally:
        manager.shutdown()


def test_microphone_mute_reaches_audio_worker_after_restart(
    app: _FakeApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    generation: int | None = None
    calls: list[tuple[str, str, dict[str, object], dict[str, object]]] = []

    def call(
        _manager: WorkerManager,
        worker: str,
        method: str,
        params: dict[str, object],
        **kwargs: object,
    ) -> Future[dict[str, object]]:
        calls.append((worker, method, params, kwargs))
        future: Future[dict[str, object]] = Future()
        future.set_result({})
        return future

    monkeypatch.setattr(WorkerManager, "worker_generation", lambda _manager, _name: generation)
    monkeypatch.setattr(WorkerManager, "call", call)
    install_workers(app)
    stop = app.components[-1].stop
    assert stop is not None
    try:
        app.state.set_mic_enabled(enabled=False)
        assert not calls
        generation = 2
        app.bus.publish(WorkerReady(worker="llm"))
        assert not calls
        app.bus.publish(WorkerReady(worker="audio"))
        app.state.set_mic_enabled(enabled=True)
        assert calls == [
            ("audio", "mute", {"muted": True}, {"autostart": False, "worker_generation": 2}),
            ("audio", "mute", {"muted": False}, {"autostart": False, "worker_generation": 2}),
        ]
    finally:
        stop()


# --------------------------------------------------------------------------- #
# the text pipeline
# --------------------------------------------------------------------------- #


def _command_with_voice(repos: Repositories, profile_id: int, phrase: str) -> int:
    command = repos.commands.create(
        Command(name="Открыть блокнот", profile_id=profile_id, actions=())
    )
    assert command.id is not None
    repos.triggers.add_voice(command.id, phrase)
    return command.id


def test_pipeline_matches_a_typed_command_from_the_library(app: _FakeApp) -> None:
    phrase = "открой блокнот"
    command_id = _command_with_voice(app.repositories, app.profile.id, phrase)  # type: ignore[attr-defined]
    matched: list[IntentMatched] = []
    app.bus.subscribe(IntentMatched, matched.append, weak=False)

    pipeline = install_pipeline(app)
    stop = app.components[-1].stop
    try:
        result = pipeline.run_text(phrase)
        # Успех наступает после CommandCompleted от внешнего исполнителя.
        assert result.ok
        assert len(matched) == 1
        assert matched[0].command_id == command_id
    finally:
        if stop is not None:
            stop()


def test_pipeline_rebuilds_its_index_when_commands_change(app: _FakeApp) -> None:
    from ayris.core.events import CommandsChanged

    pipeline = install_pipeline(app)
    stop = app.components[-1].stop
    matched: list[IntentMatched] = []
    app.bus.subscribe(IntentMatched, matched.append, weak=False)
    try:
        phrase = "открой калькулятор"
        # Nothing in the library yet: the phrase matches no command, so nothing
        # goes out as IntentMatched (whatever the NLU mode does with a miss).
        pipeline.run_text(phrase)
        assert not matched

        command_id = _command_with_voice(app.repositories, app.profile.id, phrase)  # type: ignore[attr-defined]
        app.bus.publish(CommandsChanged(command_id=command_id))

        assert pipeline.run_text(phrase).ok
        assert matched and matched[-1].command_id == command_id
    finally:
        if stop is not None:
            stop()


def test_installed_pipeline_stop_unsubscribes(app: _FakeApp) -> None:
    _command_with_voice(app.repositories, app.profile.id, "открой блокнот")  # type: ignore[attr-defined]
    install_pipeline(app)
    stop = app.components[-1].stop
    assert stop is not None
    stop()
    # After stop the index no longer follows the bus; a change must not raise.
    from ayris.core.events import CommandsChanged

    app.bus.publish(CommandsChanged(command_id=1))


# --------------------------------------------------------------------------- #
# the voice input path
# --------------------------------------------------------------------------- #


@dataclass
class _FakeManager:
    """A worker supervisor answering ``segment`` and ``transcribe`` from memory.

    Stands in for :class:`~ayris.workers.manager.WorkerManager` so the whole voice
    input path — wake word → phrase → recognition → match — runs without a worker
    process, a model or a microphone. Async calls acknowledge the capture gate;
    the speech adapters fetch segments and transcribe with :meth:`call_sync`.
    """

    segment: object = None
    transcript: object = None
    calls: list[tuple[str, str]] = field(default_factory=list)
    audio_calls: list[dict[str, Any]] = field(default_factory=list)
    audio_replies: list[object] = field(default_factory=list)
    audio_ready: bool = True

    def is_ready(self, worker: str) -> bool:
        return worker == "audio" and self.audio_ready

    def worker_generation(self, worker: str) -> int | None:
        return None

    def call(self, worker: str, method: str, params: Any = None, **_kwargs: Any) -> Future[Any]:
        future: Future[Any] = Future()
        if worker == "audio" and method == "voice_context":
            payload = dict(params)
            self.audio_calls.append(payload)
            reply = self.audio_replies.pop(0) if self.audio_replies else payload
            if isinstance(reply, BaseException):
                raise reply
            if isinstance(reply, Future):
                return reply
            future.set_result(reply)
        else:
            future.set_result({"configured": False})
        return future

    def call_sync(
        self,
        worker: str,
        method: str,
        params: Any = None,
        *,
        timeout: float | None = None,
        audio: bytes | None = None,
        sample_rate: int = STT_SAMPLE_RATE,
        channels: int = 1,
        sample_format: str = "int16",
    ) -> Any:
        self.calls.append((worker, method))
        if worker == WorkerKind.AUDIO.value and method == "segment":
            return self.segment
        if worker == WorkerKind.STT.value and method == "transcribe":
            return self.transcript
        raise AssertionError(f"неожиданный вызов воркера: {worker}.{method}")


def test_a_spoken_phrase_runs_the_same_path_as_a_typed_one(app: _FakeApp) -> None:
    phrase = "открой блокнот"
    command_id = _command_with_voice(app.repositories, app.profile.id, phrase)  # type: ignore[attr-defined]
    manager = _FakeManager(
        segment={
            "available": True,
            "pcm": b"\x01\x02\x03\x04",
            "sample_rate": STT_SAMPLE_RATE,
        },
        transcript=TranscriptResult(text=phrase, confidence=0.0, engine="fake").to_params(),
    )
    matched: list[IntentMatched] = []
    done = threading.Event()

    def on_match(event: IntentMatched) -> None:
        matched.append(event)
        done.set()

    app.bus.subscribe(IntentMatched, on_match, weak=False)

    pipeline = install_pipeline(app, manager)  # type: ignore[arg-type]
    stop = app.components[-1].stop
    try:
        # A wake word opens the session; the finished phrase's PCM is pulled from
        # the audio worker, recognised by the STT worker and matched — the very
        # path a typed command runs, only with a microphone where the keyboard was.
        app.bus.publish(WakeWordDetected(phrase="айрис"))
        assert pipeline.session_id != ""
        app.bus.publish(SpeechEnded(duration_ms=800, reason="silence"))

        assert done.wait(5.0), "произнесённая команда не дошла до IntentMatched"
        assert len(matched) == 1
        assert matched[0].command_id == command_id
        assert (WorkerKind.AUDIO.value, "segment") in manager.calls
        assert (WorkerKind.STT.value, "transcribe") in manager.calls
    finally:
        if stop is not None:
            stop()


def test_voice_loop_follows_the_wake_settings(app: _FakeApp) -> None:
    manager = _FakeManager()
    pipeline = install_pipeline(app, manager)  # type: ignore[arg-type]
    stop = app.components[-1].stop
    try:
        # Default settings allow a spoken activation, so the loop is attached and
        # a wake word opens a session.
        app.bus.publish(WakeWordDetected(phrase="айрис"))
        assert pipeline.session_id != ""
        pipeline.cancel()
        assert pipeline.session_id == ""

        # Wake word off and the microphone on «always» leave nothing that could
        # open a session: the loop detaches and the wake word is now ignored.
        muted = Settings.model_validate(
            {"voice": {"wake": {"enabled": False, "mic_mode": "always"}}}
        )
        app.bus.publish(ConfigChanged(diff=diff_settings(app.settings, muted)))
        app.bus.publish(WakeWordDetected(phrase="айрис"))
        assert pipeline.session_id == ""

        # Turning the wake word back on re-attaches the loop on the fly.
        live = Settings.model_validate({"voice": {"wake": {"enabled": True}}})
        app.bus.publish(ConfigChanged(diff=diff_settings(muted, live)))
        app.bus.publish(WakeWordDetected(phrase="айрис"))
        assert pipeline.session_id != ""
        pipeline.cancel()
    finally:
        if stop is not None:
            stop()


def test_a_text_only_pipeline_ignores_wake_words(app: _FakeApp) -> None:
    # With no worker manager there is nothing to feed the loop, so install_pipeline
    # never attaches: a wake word cannot open a session, only run_text drives it.
    pipeline = install_pipeline(app)
    stop = app.components[-1].stop
    try:
        app.bus.publish(WakeWordDetected(phrase="айрис"))
        assert pipeline.session_id == ""
    finally:
        if stop is not None:
            stop()


def test_audio_worker_ready_replays_the_live_context(app: _FakeApp, request) -> None:
    manager = _FakeManager()
    pipeline = install_pipeline(app, manager)  # type: ignore[arg-type]
    request.addfinalizer(app.components[-1].stop)
    pipeline.music_state_changed({"playing": True, "track_id": "track"})
    previous = manager.audio_calls[-1]
    app.bus.publish(WorkerReady(worker="audio"))
    assert manager.audio_calls[-1]["music"] is True
    assert manager.audio_calls[-1]["enabled"] is True
    assert manager.audio_calls[-1]["generation"] > previous["generation"]


def test_initial_audio_context_waits_for_the_worker(app: _FakeApp, request) -> None:
    manager = _FakeManager(audio_ready=False)
    pipeline = install_pipeline(app, manager)  # type: ignore[arg-type]
    request.addfinalizer(app.components[-1].stop)

    with pytest.raises(TtsError):
        pipeline.output_state_changed(True)
    pipeline.output_state_changed(False)
    pipeline.music_state_changed({"playing": True, "track_id": "track"})
    assert manager.audio_calls == []

    manager.audio_ready = True
    app.bus.publish(WorkerReady(worker="audio"))
    (context,) = manager.audio_calls
    assert context["enabled"] is True and context["music"] is True
    assert context["tts"] is False


@pytest.mark.parametrize("failure", ["dispatch", "future", "wrong_ack"])
def test_output_waits_for_the_current_capture_gate(app: _FakeApp, request, failure: str) -> None:
    manager = _FakeManager()
    pipeline = install_pipeline(app, manager)  # type: ignore[arg-type]
    request.addfinalizer(app.components[-1].stop)
    # A previous successful acknowledgement must never authorize new output.
    pipeline.output_state_changed(True)
    pipeline.output_state_changed(False)
    if failure == "dispatch":
        manager.audio_replies.append(RuntimeError("dispatch failed"))
    elif failure == "future":
        failed: Future[Any] = Future()
        failed.set_exception(RuntimeError("worker failed"))
        manager.audio_replies.append(failed)
    else:
        manager.audio_replies.append({"tts": False, "generation": -1})
    with pytest.raises(TtsError):
        pipeline.output_state_changed(True)
    pipeline.output_state_changed(False)
    pipeline.output_state_changed(True)
    assert manager.audio_calls[-1]["tts"] is True
    pipeline.output_state_changed(False)


def test_failed_capture_update_is_retried_and_stale_failure_is_ignored(app, request) -> None:
    manager = _FakeManager()
    pipeline = install_pipeline(app, manager)
    request.addfinalizer(app.components[-1].stop)
    failed: Future[Any] = Future()
    manager.audio_replies.append(failed)
    pipeline.sync_audio_context()
    failed.set_exception(RuntimeError("worker restarted"))
    count = len(manager.audio_calls)
    pipeline.music_state_changed({"playing": False})
    assert len(manager.audio_calls) == count + 1

    old: Future[Any] = Future()
    manager.audio_replies.append(old)
    pipeline.sync_audio_context()
    pipeline.sync_audio_context()
    count = len(manager.audio_calls)
    old.set_exception(RuntimeError("outdated update"))
    pipeline.music_state_changed({"playing": False})
    assert len(manager.audio_calls) == count


def test_render_epoch_requires_its_own_ack_and_is_replayed_after_restart(app, request):
    manager = _FakeManager()
    pipeline = install_pipeline(app, manager)
    request.addfinalizer(app.components[-1].stop)
    pipeline.output_state_changed(True)
    pipeline.render_epoch_changed(42)
    previous = manager.audio_calls[-1]
    assert previous["tts"] is True and previous["render_epoch"] == 42
    app.bus.publish(WorkerReady(worker="audio"))
    assert manager.audio_calls[-1]["render_epoch"] == 42
    assert manager.audio_calls[-1]["generation"] > previous["generation"]
    # Правильные bool и generation не заменяют ACK нужной эпохи.
    manager.audio_replies.append(
        {
            **manager.audio_calls[-1],
            "generation": manager.audio_calls[-1]["generation"] + 1,
        }
    )
    with pytest.raises(TtsError):
        pipeline.render_epoch_changed(43)
    pipeline.render_epoch_changed(43)
    assert manager.audio_calls[-1]["render_epoch"] == 43
    pipeline.output_state_changed(False)


class _PendingAudioReply(Future[Any]):
    """Фиксирует попытку ждать незавершённый ACK на вызывающем потоке."""

    def __init__(self) -> None:
        super().__init__()
        self.waited_before_reply = False

    def result(self, timeout: float | None = None) -> Any:
        if not self.done():
            self.waited_before_reply = True
            raise AssertionError("handoff блокирует вызывающий поток")
        return super().result(timeout)


@pytest.mark.parametrize("newer_context", [False, True])
@pytest.mark.parametrize(
    "reply_kind", ["accepted", "rejected", "owner", "generation", "context", "tts", "error"]
)
def test_barge_handoff_ack_is_async_and_belongs_to_its_session(
    app, request, reply_kind, newer_context
) -> None:
    manager = _FakeManager()
    pipeline = install_pipeline(app, manager)
    request.addfinalizer(app.components[-1].stop)
    pipeline.activate(source="ptt")
    old = pipeline.scope
    pipeline.output_state_changed(True)
    pending = _PendingAudioReply()
    manager.audio_replies.append(pending)
    app.bus.publish(
        BargeInDetected(
            phrase="айрис",
            confidence=0.95,
            engine="verified",
            scope=old,
            input_generation=manager.audio_calls[-1]["generation"],
            sample_position=1600,
        )
    )
    new = pipeline.scope
    payload = manager.audio_calls[-1]
    assert new != old and new.active
    assert pipeline._session.barge_handoff_pending
    assert pending.waited_before_reply is False
    assert not pending.done()
    if newer_context:
        pipeline.output_state_changed(False)
        assert manager.audio_calls[-1] != payload
    reply = {**payload, "barge_in_handoff": True}
    if reply_kind == "rejected":
        reply["barge_in_handoff"] = False
    elif reply_kind == "owner":
        reply["session_id"] = old.session_id
    elif reply_kind == "generation":
        reply["request_generation"] = new.generation + 1
    elif reply_kind == "context":
        reply["generation"] = -1
    elif reply_kind == "tts":
        reply["tts"] = False
    if reply_kind == "error":
        pending.set_exception(RuntimeError("worker restarted"))
    else:
        pending.set_result(reply)
    if reply_kind == "accepted":
        assert pipeline.scope == new
        assert pipeline._session.barge_handoff_pending is False
    else:
        assert not pipeline.scope.active
        assert pipeline.traces()[-1].outcome is ExecutionResult.CANCELLED


def test_late_barge_handoff_ack_cannot_cancel_next_session(app, request) -> None:
    manager = _FakeManager()
    pipeline = install_pipeline(app, manager)
    request.addfinalizer(app.components[-1].stop)
    pipeline.activate(source="ptt")
    pipeline.output_state_changed(True)
    pending = _PendingAudioReply()
    manager.audio_replies.append(pending)
    app.bus.publish(
        BargeInDetected(
            phrase="айрис",
            confidence=0.95,
            scope=pipeline.scope,
            input_generation=manager.audio_calls[-1]["generation"],
            sample_position=1600,
        )
    )
    assert pipeline._session.barge_handoff_pending
    pipeline.activate(source="ptt")
    current = pipeline.scope
    pending.set_exception(RuntimeError("old handoff failed"))
    assert pipeline.scope == current and current.active


# --------------------------------------------------------------------------- #
# the chat/understanding consumer (the LLM worker proxy)
# --------------------------------------------------------------------------- #


@dataclass
class _LlmManager:
    """A supervisor answering the LLM worker's ``status`` from memory.

    Enough for the wiring test: :class:`~ayris.core.worker_llm.WorkerLlmClient`
    reaches for ``call``/``cancel`` (never ``call_sync``), and this pipeline test
    only needs the readiness probe, not a real generation.
    """

    status: object = None
    status_calls: int = 0

    def is_ready(self, worker: str) -> bool:
        return worker == "llm"

    def worker_generation(self, worker: str) -> int | None:
        return None

    def call(
        self,
        worker: str,
        method: str,
        params: Any = None,
        *,
        timeout: float | None = None,
        autostart: bool = True,
    ) -> Future[Any]:
        future: Future[Any] = Future()
        if method == "status":
            self.status_calls += 1
            future.set_result(self.status)
        else:
            future.set_result({"text": "", "finish_reason": "stop"})
        return future

    def cancel(self, worker: str, request_id: int | None = None) -> None:
        pass


def test_a_managed_pipeline_talks_to_the_llm_worker(app: _FakeApp) -> None:
    from ayris.core.worker_llm import WorkerLlmClient

    manager = _LlmManager(status={"configured": True})
    pipeline = install_pipeline(app, manager)  # type: ignore[arg-type]
    stop = app.components[-1].stop
    try:
        # The pipeline no longer holds the default NullLlmClient — a typed «привет»
        # now reaches the warmed local model instead of «модель не настроена».
        assert isinstance(pipeline._llm, WorkerLlmClient)
        assert pipeline._llm.configured is True
        probed = manager.status_calls

        # A config change restarts the LLM worker (RestartScope.LLM); the proxy's
        # cached readiness verdict is dropped, so the next read re-probes.
        changed = Settings.model_validate({"ai": {"free_chat": True}})
        app.bus.publish(ConfigChanged(diff=diff_settings(app.settings, changed)))
        assert pipeline._llm.configured is True
        assert manager.status_calls == probed + 1
    finally:
        if stop is not None:
            stop()


def test_a_text_only_pipeline_keeps_the_null_llm_client(app: _FakeApp) -> None:
    from ayris.nlu.llm.base import NullLlmClient

    pipeline = install_pipeline(app)
    stop = app.components[-1].stop
    try:
        assert isinstance(pipeline._llm, NullLlmClient)
    finally:
        if stop is not None:
            stop()
