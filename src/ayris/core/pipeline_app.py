"""Bring the dispatcher (task 18) up inside the application and feed it text.

Task 18 built :class:`~ayris.core.pipeline.Pipeline` against protocols and left
its collaborators as stubs; task 47 is the seam that connects it to the running
application so a command typed in the dashboard actually runs.

The text path is deliberately narrow. :func:`install_pipeline` gives the pipeline
a live :class:`~ayris.nlu.matcher.Matcher` built from the profile's voice triggers
and *no* action runner: a matched command is published as
:class:`~ayris.core.events.IntentMatched`, and the
:class:`~ayris.triggers.dispatcher.TriggerDispatcher` — the single route to
``MacroEngine.start`` — executes it off that event. Wiring an in-pipeline runner
too would run the command twice, so the pipeline stays the understanding
front-end and the dispatcher stays the executor.

The **input** side is now wired too (task 47's closing seam). When a
:class:`~ayris.workers.manager.WorkerManager` is supplied, :func:`install_pipeline`
builds the two adapters in :mod:`ayris.core.worker_speech` —
:class:`~ayris.core.worker_speech.WorkerSttSource` and
:class:`~ayris.core.worker_speech.WorkerPhraseSource` — over that manager and calls
:meth:`~ayris.core.pipeline.Pipeline.attach`, so a wake word (or the push-to-talk
key, which arrives as the same :class:`~ayris.core.events.WakeWordDetected`) opens
a session, the finished phrase's PCM is pulled from the audio worker and handed to
the STT worker, and the recognised text runs the very same understanding path a
typed command does. Both adapters degrade softly — an unavailable or slow worker
becomes «не расслышала», never a crash — and the loop is attached only while the
voice input is actually enabled, so a profile or settings change that turns the
microphone off detaches it on the fly. With no manager (a text-only pipeline, as
in the tests) the input stays unattached and only :meth:`run_text` drives it.

The **output** side is wired: :func:`install_pipeline` hands the pipeline the
runtime :class:`~ayris.audio.tts.router.TtsRouter` (built by the dispatcher over
the player shared with the macro sounds — see :mod:`ayris.audio.tts.app_router`)
as its :class:`~ayris.core.pipeline.SpeechOutput`, so a matched command's answer
is spoken. When no router could be built the pipeline gets ``None`` and runs
silently instead.

The **chat/understanding** side is wired the same way: with a manager,
:func:`install_pipeline` sets a :class:`~ayris.core.worker_llm.WorkerLlmClient`
over it (:meth:`~ayris.core.pipeline.Pipeline.set_llm`), so a free-chat turn and
hybrid understanding run against the LLM worker's warmed local model instead of
the default :class:`~ayris.nlu.llm.base.NullLlmClient` — which is why a typed
«привет» used to come back «модель не настроена». Its cached readiness verdict is
invalidated on every :class:`~ayris.core.events.ConfigChanged`, since a model or
provider change restarts that worker. A text-only pipeline (no manager) keeps the
null client, as the unit tests expect.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future
from time import monotonic
from typing import TYPE_CHECKING

from ayris.core.events import ConfigChanged, WorkerReady
from ayris.core.models import JsonObject
from ayris.core.pipeline import Pipeline
from ayris.core.profile import ProfileSwitched
from ayris.core.request_scope import RequestScope, bind_lifetime
from ayris.workers.protocol import WorkerUnavailableError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayris.core.app import AyrisApp
    from ayris.core.config import Settings
    from ayris.nlu.matcher import Trigger
    from ayris.workers.manager import WorkerManager

__all__ = ["install_pipeline"]

_log = logging.getLogger("ayris.core.pipeline_app")


def _voice_input_live(settings: Settings) -> bool:
    """Whether any path can feed the wake→STT loop under these settings.

    The pipeline listens only when a spoken activation could actually arrive:
    the wake word is enabled, or the microphone mode allows the push-to-talk key
    (which reaches the pipeline as the same wake event). With neither, nothing
    would ever open a session, so the handlers are dropped rather than left
    waiting on events that cannot come — and re-added the moment the setting
    flips back. The audio worker still owns *when* it emits those events; this is
    the coarser gate above it.
    """
    wake = settings.voice.wake
    return wake.enabled or wake.mic_mode in ("ptt", "hybrid")


def install_pipeline(app: AyrisApp, manager: WorkerManager | None = None) -> Pipeline:
    """Attach the pipeline to the application and return it.

    Registers under :attr:`~ayris.core.app.LifecycleStage.NLU`, so the pipeline
    comes up after the workers and before the GUI, and its subscriptions are
    dropped before the workers stop. The returned pipeline's
    :meth:`~ayris.core.pipeline.Pipeline.run_text` is what the dashboard's text
    field is wired to.

    Args:
        app: The running application, for the bus, state, settings, profile and
            repositories.
        manager: The worker supervisor. When given, the voice **input** path is
            wired: the STT and phrase adapters in
            :mod:`ayris.core.worker_speech` are built over it and the pipeline is
            attached to the wake/speech events while voice input is enabled. When
            ``None`` the pipeline is text-only — only
            :meth:`~ayris.core.pipeline.Pipeline.run_text` drives it — which is
            what the unit tests use.
    """
    from ayris.actions.fast_targets import SystemTargetProvider
    from ayris.audio.tts.app_router import active_tts_router
    from ayris.core.app import Component, LifecycleStage
    from ayris.core.models import TriggerType
    from ayris.core.pipeline import NluMode
    from ayris.core.worker_llm import WorkerLlmClient
    from ayris.core.worker_speech import WorkerPhraseSource, WorkerSttSource
    from ayris.nlu.context import ContextTtl, DialogContext
    from ayris.nlu.fast_commands import FastCommands
    from ayris.nlu.index import TriggerIndex
    from ayris.nlu.llm.memory import DialogMemory, InMemoryStore, SqliteMemoryStore
    from ayris.nlu.llm.prompts import clear_template_cache
    from ayris.nlu.llm.tools import CommandCard
    from ayris.nlu.matcher import Matcher, trigger_from_db
    from ayris.nlu.quick_replies import QuickReplies
    from ayris.workers.registry import WorkerKind

    repos = app.repositories
    # A one-element holder so the profile-switch handler can retarget the loader
    # without rebuilding it: the closure closes over the box, not the value.
    profile_box = {"id": app.profile.id}

    def load(command_id: int | None) -> Sequence[Trigger]:
        """Voice triggers as the matcher wants them: whole library, or one command."""
        if command_id is None:
            profile_id = profile_box["id"]
            if profile_id is None:
                return ()
            rows = repos.triggers.list_for_profile(
                profile_id, trigger_type=TriggerType.VOICE, enabled_only=True
            )
        else:
            rows = [
                row
                for row in repos.triggers.list_for_command(command_id)
                if row.type is TriggerType.VOICE
            ]
        triggers: list[Trigger] = []
        for row in rows:
            command = repos.commands.get(row.command_id)
            if command is None or not command.enabled or command.id is None:
                continue
            converted = trigger_from_db(
                row, command_priority=command.priority, enabled=command.enabled
            )
            if converted is not None:
                triggers.append(converted)
        return triggers

    index = TriggerIndex()
    index.replace_all(load(None))
    unbind = index.bind(app.bus, load)
    matcher = Matcher(index)

    # The input adapters exist only when there is a worker manager to feed them;
    # a text-only pipeline (the tests) keeps stt/phrase_source as None and never
    # attaches. actions stays None regardless: a match is published as
    # IntentMatched and the dispatcher is the single executor (task 47).
    stt = WorkerSttSource(manager) if manager is not None else None
    phrase_source = WorkerPhraseSource(manager) if manager is not None else None

    def prewarm(mode: NluMode) -> None:
        """Warm the answer path while STT is still transcribing (task: early warm).

        Called off-thread by the pipeline the instant it enters TRANSCRIBING, so
        the TTS voice's cold load — and, in a mode that may ask the model, the LLM
        worker's start — overlap recognition instead of landing in series after
        it. The voice is the embedded router that actually speaks in-process (not
        the TTS worker); ``warm()`` is idempotent and a no-op once the engine is
        loaded, so re-warming each turn only matters when an idle unload emptied
        the slot. The LLM worker is started lazily, so a HYBRID/AI turn that will
        consult the model does not wait for a cold process at understanding time.
        """
        router = active_tts_router()
        if router is not None:
            router.warm()
        if manager is not None and mode.uses_llm:
            manager.ensure_started(WorkerKind.LLM.value)

    def catalog() -> Sequence[CommandCard]:
        cards: list[CommandCard] = []
        profile_id = profile_box["id"]
        if profile_id is None:
            return ()
        for cmd in repos.commands.list_for_profile(profile_id):
            if cmd.enabled and cmd.id is not None:
                cards.append(
                    CommandCard(
                        command_id=cmd.id,
                        name=cmd.name,
                        description=cmd.description,
                    )
                )
        return cards

    db = getattr(app, "database", None)
    memory_store: SqliteMemoryStore | InMemoryStore = (
        SqliteMemoryStore(db) if db is not None else InMemoryStore()
    )
    memory = DialogMemory(
        store=memory_store,
        max_turns=app.settings.ai.history_turns,
        summarize_after=app.settings.ai.summarize_after_turns,
        profile_id=app.profile.id,
        mode=app.settings.ai.memory_mode,
        recall_limit=app.settings.ai.long_term_recall_limit,
    )

    audio_control_lock = threading.Lock()
    pending_audio_control: Future[JsonObject] | None = None
    pending_audio_payload: JsonObject = {}

    def audio_control(params: JsonObject) -> None:
        nonlocal pending_audio_control, pending_audio_payload
        if manager is None:
            return
        from ayris.core.errors import TtsError

        if params.get("wait"):
            deadline = monotonic() + 1.5
            while True:
                with audio_control_lock:
                    pending = pending_audio_control
                    expected = pending_audio_payload
                if pending is None or monotonic() >= deadline:
                    raise TtsError("Audio capture did not receive the output gate")
                try:
                    reply = pending.result(timeout=max(0.0, deadline - monotonic()))
                except Exception as exc:
                    raise TtsError("Audio capture did not acknowledge the output gate") from exc
                with audio_control_lock:
                    if pending_audio_control is not pending:
                        continue
                if (
                    reply.get("tts") is not True
                    or reply.get("generation") != expected.get("generation")
                    or reply.get("render_epoch") != expected.get("render_epoch")
                    or expected.get("tts") is not True
                ):
                    raise TtsError("Audio capture acknowledged a different output gate")
                return
        payload = {k: v for k, v in params.items() if k != "wait"}
        handoff_scope = (
            RequestScope(str(payload["session_id"]), int(str(payload["request_generation"])))
            if "barge_in_generation" in payload
            else None
        )
        with audio_control_lock:
            pending_audio_control = None
            pending_audio_payload = payload
        if handoff_scope is None and not manager.is_ready("audio"):
            # WorkerReady повторит актуальный контекст. До ACK вывод закрыт.
            pipeline.invalidate_audio_context()
            return
        try:
            # Гейт описывает текущее состояние координатора, а не работу старой
            # реплики: её отмена не должна отменять повторное открытие входа.
            with bind_lifetime(None):
                future = manager.call("audio", "voice_context", payload, autostart=False)
        except WorkerUnavailableError:
            # Воркер мог остановиться между проверкой готовности и вызовом.
            if handoff_scope is not None:
                raise
            pipeline.invalidate_audio_context()
            return
        with audio_control_lock:
            pending_audio_control = future

        def completed(done: Future[JsonObject]) -> None:
            try:
                reply = done.result()
                if any(
                    reply.get(key) != payload.get(key)
                    for key in ("tts", "generation", "render_epoch")
                ):
                    raise TtsError("Audio capture acknowledged a different context")
                if handoff_scope is not None and any(
                    reply.get(key) != payload.get(key)
                    for key in ("session_id", "request_generation")
                ):
                    raise TtsError("Audio capture acknowledged a different handoff owner")
            except Exception:
                # Более новый context мог лишь снять старый вывод. Отрицательный
                # ACK всё равно завершает именно ожидающую обмена PCM реплику.
                if handoff_scope is not None:
                    pipeline.audio_handoff_completed(handoff_scope, accepted=False)
                with audio_control_lock:
                    if pending_audio_control is not done:
                        return
                pipeline.invalidate_audio_context()
                _log.warning("аудио не применило контекст прослушивания", exc_info=True)
            else:
                if handoff_scope is not None:
                    pipeline.audio_handoff_completed(
                        handoff_scope, accepted=reply.get("barge_in_handoff") is True
                    )

        future.add_done_callback(completed)

    context = DialogContext(
        ttl=ContextTtl.from_config(app.settings.commands), profile_id=app.profile.id
    )
    context.attach(app.bus, track_answers=False)
    pipeline = Pipeline(
        app.bus,
        wait_for_commands=True,
        state=app.state,
        matcher=matcher,
        context=context,
        fast_commands=FastCommands(SystemTargetProvider()),
        settings=app.settings,
        history=repos.history,
        tts=active_tts_router(),
        stt=stt,
        phrase_source=phrase_source,
        prewarm=prewarm,
        catalog=catalog,
        memory=memory,
        quick_replies=QuickReplies(),
        audio_control=audio_control if manager is not None else None,
    )
    tts_router = active_tts_router()
    if tts_router is not None:
        tts_router.set_output_observer(pipeline.output_state_changed)
        tts_router.set_render_epoch_observer(pipeline.render_epoch_changed)
    from ayris.actions.media.ym_player import get_ym_player

    player = get_ym_player()
    player.configure_output(
        app.settings.voice.tts.output_device,
        raw=app.settings.voice.audio_input.aec == "webrtc",
    )
    player.add_listener(pipeline.music_state_changed)
    pipeline.music_state_changed(player.get_status())

    from ayris.audio.render_reference import ReferenceBridge

    reference = ReferenceBridge(manager) if manager is not None else None
    if reference is not None and manager is not None:
        if tts_router is not None:
            tts_router.set_render_sink(reference.submit)
        else:
            from ayris.audio.render_reference import silent_source

            silent_source("tts", reference.submit)
        player.set_render_sink(reference.submit)
        audio_settings = app.settings.voice.audio_input
        reference.enable(
            audio_settings.aec == "webrtc"
            or (audio_settings.aec == "speex" and audio_settings.driver_aec == "off")
        )
        generation = manager.worker_generation("audio")
        if generation is not None:
            reference.worker_ready(generation)

    def audio_ready(event: WorkerReady) -> None:
        if event.worker == "audio":
            if reference is not None and manager is not None:
                generation = manager.worker_generation("audio")
                if generation is not None:
                    reference.worker_ready(generation)
            pipeline.sync_audio_context()

    unsub_audio = app.bus.subscribe(WorkerReady, audio_ready, weak=False)

    # The chat/understanding consumer. Without a manager (the text-only test
    # pipeline) the default NullLlmClient stays, which is what those tests expect.
    # With one, the pipeline talks to the LLM worker's warmed model through the
    # proxy — so a typed «привет» is answered locally instead of «модель не
    # настроена». Its configured-cache is dropped on every config change below.
    llm_proxy = WorkerLlmClient(manager) if manager is not None else None
    if llm_proxy is not None:
        pipeline.set_llm(llm_proxy)
        # Warm the «configured» verdict off the first phrase. The verdict is a
        # synchronous status RPC that can block for seconds while the worker loads
        # a cold GGUF; probing it on a background thread now caches the positive
        # result before the user speaks, so the first hybrid/chat turn pays nothing.
        llm_proxy.prewarm()

    def sync_voice_loop(settings: Settings) -> None:
        # attach()/detach() are idempotent, so this can run on every config
        # change. With no manager there is nothing to feed the loop, so it stays
        # detached whatever the settings say.
        if manager is not None and _voice_input_live(settings):
            pipeline.attach()
        else:
            pipeline.detach()

    def on_profile(event: ProfileSwitched) -> None:
        # The dispatcher rebuilds its own index on this event; the matcher's
        # library is per-profile too, so it has to follow.
        profile_box["id"] = event.profile.id
        index.replace_all(load(None))
        memory.profile(event.profile.id)
        context.reset(profile_id=event.profile.id)
        # A profile can carry its own chat.txt/nlu.txt override, so drop any
        # template the previous profile cached and let the next turn reread.
        clear_template_cache()

    def on_config(event: ConfigChanged) -> None:
        # The «ИИ» toggles decide command-only / hybrid / model-only, and they can
        # change mid-session; the mode is read off the settings the pipeline holds.
        pipeline.apply_settings(event.diff.settings)
        player.configure_output(
            event.diff.settings.voice.tts.output_device,
            raw=event.diff.settings.voice.audio_input.aec == "webrtc",
        )
        if reference is not None:
            audio = event.diff.settings.voice.audio_input
            reference.enable(
                audio.aec == "webrtc" or (audio.aec == "speex" and audio.driver_aec == "off")
            )
        # The user may have edited a prompt template; forget the cached text so the
        # next turn picks up the edit instead of speaking the stale template.
        clear_template_cache()
        # A model swap or provider change restarts the LLM worker (RestartScope.LLM),
        # so the proxy's cached «configured» verdict may be stale — drop it and let
        # the next turn re-probe the (possibly freshly warmed) worker.
        if llm_proxy is not None:
            llm_proxy.invalidate()
        # The voice toggles (wake word, mic mode) can flip the input loop on or
        # off between sessions; follow them so a muted microphone stops listening.
        sync_voice_loop(event.diff.settings)

    unsub_profile = app.bus.subscribe(ProfileSwitched, on_profile, weak=False)
    unsub_config = app.bus.subscribe(ConfigChanged, on_config, weak=False)

    # Attach the input loop now if the current settings want it; run_text works
    # either way.
    listening = manager is not None and _voice_input_live(app.settings)
    sync_voice_loop(app.settings)

    def stop() -> None:
        unsub_profile()
        unsub_config()
        unbind()
        player.remove_listener(pipeline.music_state_changed)
        unsub_audio()
        if tts_router is not None:
            tts_router.set_output_observer(None)
            tts_router.set_render_epoch_observer(None)
            if reference is not None:
                tts_router.set_render_sink(None)
        if reference is not None:
            player.set_render_sink(None)
            reference.close()
        pipeline.close()
        context.detach()

    app.add_component(Component(name="пайплайн", stage=LifecycleStage.NLU, stop=stop))
    _log.info(
        "пайплайн подключён: %d голосовых триггеров в индексе, голосовой вход %s",
        index.stats().triggers,
        "включён" if listening else "выключен",
    )
    return pipeline
