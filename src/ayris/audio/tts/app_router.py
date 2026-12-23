"""Compose the runtime :class:`~ayris.audio.tts.router.TtsRouter` and share it.

Task 47 wired the pipeline's understanding path but left speech unattached: the
TTS engines only ran inside the worker, and nothing turned ``voice.tts`` into a
router the running application could actually speak through. This module is that
seam.

:func:`build_tts_router` reads ``voice.tts``, builds one router over the single
:class:`~ayris.audio.tts.player.TtsPlayer` the macro sounds already own (passed
in, never created here — one device owner, not two), and wires it to the bus so
:class:`~ayris.core.pipeline.Pipeline` speaks answers through it and the macro
:class:`~ayris.actions.macros.sounds.library.SoundLibrary` synthesises ``tts:``
bindings through the very same voice.

The router takes two *providers* — callables that build **and load** an engine on
first use (:class:`~ayris.audio.tts.router._Slot` calls the provider once and
then only ``synthesize_stream``; it never calls ``load`` itself). Which engine
goes in which slot follows from the settings:

* a cloud ``engine`` → the cloud slot speaks it and the local slot is the offline
  safety net (bundled Piper); the mode is
  :attr:`~ayris.audio.tts.router.TtsMode.AUTO`;
* a local ``engine`` → the local slot speaks it and the cloud slot is wired to
  ``credential_ref`` (when that names a provider) so ``cloud_fallback`` can be
  toggled live without a restart — the mode gates whether it is used.

``engine``/``voice`` are ``RestartScope.TTS``, which restarts
the TTS *worker*; this router, though, lives in the UI process and is both what
the settings window previews through and what the pipeline speaks answers with.
So the ``ConfigChanged`` handler rebuilds the slots in place when the engine,
voice or expressiveness changes - a user who picks Silero and clicks «Прослушать»
hears Silero at once, without restarting the app. Speed, pitch, volume,
``sentence_pause`` and ``cloud_fallback`` are live too, pushed into the running
router with ``set_params``/``set_mode``.

:func:`set_active_tts_router` / :func:`active_tts_router` are the shared handle,
the same shape as
:func:`~ayris.actions.macros.sounds.runtime.set_active_sound_library`: the
dispatcher registers the router it built so :func:`~ayris.core.pipeline_app.install_pipeline`
can hand it to the pipeline as its :class:`~ayris.core.pipeline.SpeechOutput`.
"""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from ayris.audio.tts.base import TtsOptions, VoiceSpec, create_engine, engine_class
from ayris.audio.tts.cache import PhraseCache, default_cache_dir
from ayris.audio.tts.cloud_base import create_cloud_engine, is_cloud_engine
from ayris.audio.tts.router import TtsRouter, VoiceParams, mode_from_config
from ayris.audio.tts.service import connect_player
from ayris.core.events import ConfigChanged
from ayris.core.paths import get_paths
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayris.audio.tts.base import AudioChunk, TtsEngine
    from ayris.audio.tts.player import TtsPlayer
    from ayris.core.app import AyrisApp
    from ayris.core.config import TtsConfig

    EngineProvider = Callable[[], TtsEngine]

__all__ = [
    "active_tts_router",
    "build_tts_router",
    "set_active_tts_router",
]

_log = get_logger(__name__)

#: The voice that ships with Ayris and needs no key — the offline safety net a
#: cloud engine falls back to, and what the sound library speaks through until a
#: local voice is installed.
_DEFAULT_LOCAL_ENGINE: Final = "piper"
_DEFAULT_LOCAL_VOICE: Final = "ru_RU-irina-medium"

#: Bytes per megabyte, for turning ``voice.tts.cache_size_mb`` into the byte
#: budget :class:`~ayris.audio.tts.cache.PhraseCache` takes.
_MB: Final = 1024 * 1024


def build_tts_router(app: AyrisApp, player: TtsPlayer) -> tuple[TtsRouter, Callable[[], None]]:
    """Build the runtime router over ``player`` and return it with a teardown.

    Args:
        app: The running application — ``voice.tts`` for the voice, the bus for
            completions and connectivity.
        player: The one device owner, shared with the macro sound library. The
            router speaks through it; it is never created or stopped here (the
            dispatcher that built it owns its lifetime).

    Returns:
        The router and a ``close`` callable that unsubscribes the config handler,
        closes the router (dropping its bus subscriptions and unloading the
        engines) and closes the player bridge. ``close`` does **not** stop the
        player — that stays with whoever built it.
    """
    cfg = app.settings.voice.tts
    player.set_device(cfg.output_device)
    player.set_raw_output(app.settings.voice.audio_input.aec == "webrtc")
    built_engine = cfg.engine
    built_slots = (
        *_slot_key(cfg),
        app.settings.performance.tts_threads,
        app.settings.performance.gpu,
    )
    params = VoiceParams(
        speed=cfg.speed,
        pitch=cfg.pitch,
        volume=cfg.volume,
        sentence_pause=cfg.sentence_pause,
    )
    mode = mode_from_config(built_engine, cloud_fallback=cfg.cloud_fallback)

    cloud, local = _providers(
        cfg, threads=app.settings.performance.tts_threads, gpu=app.settings.performance.gpu
    )

    # The phrase cache turns the handful of confirmations the assistant repeats all
    # day («Готово», «Не расслышала») into a file read on their second use. It is
    # keyed by the configured local voice; a cloud primary is left uncached so an
    # auto-mode fallback never serves a cloud-synthesized phrase amid local speech.
    cache = PhraseCache(default_cache_dir(), limit_bytes=cfg.cache_size_mb * _MB)
    default_voice = _default_cache_voice(cfg)

    bridge = connect_player(app.bus, player)
    router = TtsRouter(
        player,
        mode=mode,
        cloud=cloud,
        local=local,
        params=params,
        bus=app.bus,
        monitor=None,
        on_spoken=None,
        cache=cache,
        default_voice=default_voice,
        cloud_retry_sec=60.0,
    )
    # Take the local engine's cold start off the first reply. warm() loads the
    # primary local voice for the offline-first modes; preload() warms the local
    # fallback in auto mode. When Silero is configured and worker_control is not
    # mounted yet (``install_triggers`` runs before ``install_workers``), defer
    # warm/preload until ``__main__.py`` mounts the supervisor so PyTorch loads
    # in ``tts_worker`` rather than ``main``.
    from ayris.gui.widgets.resource_monitor import active_worker_control

    uses_silero = cfg.engine == "silero" or cfg.local_fallback_engine == "silero"
    if not uses_silero or active_worker_control() is not None:
        router.warm()
        router.preload()

    def on_config(_event: ConfigChanged) -> None:
        # Live knobs move on every change. engine/voice/expressiveness decide the
        # slots: nominally RestartScope.TTS (which restarts the worker), but this
        # router is also the UI's preview and the pipeline's voice, so the slots
        # are rebuilt in place when any of them changes - otherwise «Прослушать»
        # would keep speaking the engine captured at startup. When only the
        # fallback toggles, the mode is recomputed from the engine actually built.
        nonlocal built_engine, built_slots
        live = app.settings.voice.tts
        player.set_device(live.output_device)
        player.set_raw_output(app.settings.voice.audio_input.aec == "webrtc")
        router.set_params(
            VoiceParams(
                speed=live.speed,
                pitch=live.pitch,
                volume=live.volume,
                sentence_pause=live.sentence_pause,
            )
        )
        # The cache budget is a live knob: a user who drags it to 0 means "stop
        # caching now", and shrinking it trims the directory on the spot.
        cache.set_limit(live.cache_size_mb * _MB)
        new_slots = (
            *_slot_key(live),
            app.settings.performance.tts_threads,
            app.settings.performance.gpu,
        )
        if new_slots != built_slots:
            built_slots = new_slots
            built_engine = live.engine
            new_cloud, new_local = _providers(
                live,
                threads=app.settings.performance.tts_threads,
                gpu=app.settings.performance.gpu,
            )
            router.set_providers(
                cloud=new_cloud,
                local=new_local,
                mode=mode_from_config(live.engine, cloud_fallback=live.cloud_fallback),
                default_voice=_default_cache_voice(live),
            )
            # A live switch to a local engine should warm it too, so the first
            # answer after the change does not eat the cold load.
            router.warm()
            router.preload()
            _log.info(
                "маршрутизатор TTS пересобран вживую: движок %s, голос %s",
                live.engine,
                live.voice,
            )
        else:
            router.set_mode(mode_from_config(built_engine, cloud_fallback=live.cloud_fallback))

    unsub_config = app.bus.subscribe(ConfigChanged, on_config, weak=False)

    def close() -> None:
        unsub_config()
        router.close()
        bridge.close()

    _log.info(
        "маршрутизатор TTS собран: движок %s, режим %s, облачный резерв %s",
        built_engine,
        mode,
        cfg.credential_ref if is_cloud_engine(cfg.credential_ref) else "нет",
    )
    return router, close


def _default_cache_voice(cfg: TtsConfig) -> VoiceSpec | None:
    """The voice the phrase cache keys by, or ``None`` to leave this engine uncached.

    Only a local primary is cached. A cloud engine runs in auto mode, where the
    local voice is the fallback: a confirmation synthesized in the cloud and then
    served from the cache after the network dropped would be an audible voice swap
    in the middle of locally-spoken answers. Offline and local-first both speak in
    the configured local voice, which does not change under the user mid-session,
    so a stored «Готово» always matches what the next one would sound like.
    """
    if is_cloud_engine(cfg.engine):
        return None
    return _resolve_local_voice(cfg.engine, cfg.voice)


def _slot_key(cfg: TtsConfig) -> tuple[str, str, float, str, str, str, str, str, str, str]:
    """The fields that decide how the slots are built.

    When any of these changes the providers must be rebuilt; speed, pitch, volume,
    ``sentence_pause`` and ``cloud_fallback`` are *not* here because they are pushed
    into the running router without touching the engines. ``expressiveness`` is a
    load-time option (Piper's ``noise_scale``), so it belongs with the slots.
    """
    return (
        cfg.engine,
        cfg.voice,
        cfg.expressiveness,
        cfg.credential_ref,
        cfg.endpoint,
        cfg.model,
        cfg.yandex_voice,
        cfg.yandex_folder_id,
        cfg.local_fallback_engine,
        cfg.local_fallback_voice,
    )


def _providers(
    cfg: TtsConfig, *, threads: int = 2, gpu: str = "auto"
) -> tuple[EngineProvider | None, EngineProvider | None]:
    """The ``(cloud, local)`` providers for the configured engine.

    A cloud engine is the primary voice with the bundled local one behind it; a
    local engine is primary with the ``credential_ref`` provider wired behind it
    when that names a cloud service, so ``cloud_fallback`` works the moment it is
    ticked rather than only after the next restart.
    """
    if is_cloud_engine(cfg.engine):
        credential_ref = cfg.engine if cfg.credential_ref == "yandex" else cfg.credential_ref
        cloud: EngineProvider | None = _cloud_provider(
            cfg.engine,
            (cfg.yandex_voice or cfg.voice) if cfg.engine == "yandex" else cfg.voice,
            credential_ref,
            endpoint=cfg.endpoint if cfg.engine != "yandex" else "",
            model=cfg.model if cfg.engine != "yandex" else "",
            folder_id=cfg.yandex_folder_id if cfg.engine == "yandex" else "",
        )
        local = _local_provider(
            cfg.local_fallback_engine,
            cfg.local_fallback_voice
            or (_DEFAULT_LOCAL_VOICE if cfg.local_fallback_engine == _DEFAULT_LOCAL_ENGINE else ""),
            noise_scale=cfg.expressiveness,
            threads=threads,
            gpu=gpu,
        )
        return cloud, local
    local = _local_provider(
        cfg.engine, cfg.voice, noise_scale=cfg.expressiveness, threads=threads, gpu=gpu
    )
    cloud = (
        _cloud_provider(
            cfg.credential_ref,
            cfg.yandex_voice if cfg.credential_ref == "yandex" else "",
            cfg.credential_ref,
            endpoint=cfg.endpoint if cfg.credential_ref != "yandex" else "",
            model=cfg.model if cfg.credential_ref != "yandex" else "",
            folder_id=cfg.yandex_folder_id if cfg.credential_ref == "yandex" else "",
        )
        if is_cloud_engine(cfg.credential_ref)
        else None
    )
    return cloud, local


class _WorkerTtsEngine:
    """Proxies Silero synthesis to ``tts_worker`` so ``main`` never imports ``torch``."""

    name = "silero"
    memory_factor = 1.0

    def __init__(self, control: Any, voice: VoiceSpec, options: TtsOptions) -> None:
        self._control = control
        self._voice = voice
        self._options = options
        self._sample_rate = 48000
        self._device = "cpu"
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return self._device

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def load(self, voice: VoiceSpec, options: TtsOptions) -> None:
        self._voice = voice
        self._options = options
        res = self._control.call(
            "tts",
            "load_voice",
            {"engine": voice.engine, "voice": voice.voice_id},
            autostart=True,
        ).result(timeout=90.0)
        if isinstance(res, dict):
            self._sample_rate = int(res.get("sample_rate", 48000))
            self._device = str(res.get("device", "cpu"))
        self._loaded = True

    def _read_and_release(self, reply: dict[str, Any]) -> AudioChunk | None:
        from ayris.audio.tts.base import AudioChunk
        from ayris.workers.protocol import AUDIO_PARAM, open_audio
        from ayris.workers.protocol import AudioChunk as WireChunk

        if reply.get("empty"):
            return None
        raw_chunk = reply.get(AUDIO_PARAM)
        block_name = str(reply.get("block", ""))
        if isinstance(raw_chunk, WireChunk):
            wire = raw_chunk
        elif isinstance(raw_chunk, dict):
            wire = WireChunk(
                block=str(raw_chunk.get("block", block_name)),
                nbytes=int(raw_chunk.get("nbytes", 0)),
                sample_rate=int(raw_chunk.get("sample_rate", self._sample_rate)),
                channels=int(raw_chunk.get("channels", 1)),
            )
        else:
            return None
        try:
            with open_audio(wire) as view:
                pcm = bytes(view)
        finally:
            if block_name:
                with contextlib.suppress(Exception):
                    self._control.call("tts", "release", {"block": block_name}, autostart=False)
        return AudioChunk(pcm=pcm, sample_rate=wire.sample_rate, channels=wire.channels)

    def synthesize_stream(
        self,
        text: str,
        voice: VoiceSpec | None = None,
        speed: float | None = None,
        pitch: float | None = None,
    ) -> Any:
        opts = self._options
        active_voice = voice or self._voice
        params: dict[str, Any] = {
            "text": text,
            "engine": active_voice.engine,
            "voice": active_voice.voice_id,
            "speed": opts.speed if speed is None else speed,
            "pitch": opts.pitch if pitch is None else pitch,
        }
        reply = self._control.call("tts", "synthesize_stream", params, autostart=True).result(
            timeout=90.0
        )
        if not isinstance(reply, dict):
            return
        token = str(reply.get("stream", ""))
        finished = not token
        try:
            chunk = self._read_and_release(reply)
            if chunk is not None:
                yield chunk
            while token:
                nxt = self._control.call(
                    "tts", "next_chunk", {"stream": token}, autostart=False
                ).result(timeout=90.0)
                if not isinstance(nxt, dict):
                    finished = True
                    break
                c = self._read_and_release(nxt)
                if c is not None:
                    yield c
                token = str(nxt.get("stream", ""))
                if not token:
                    finished = True
        finally:
            if not finished:
                self.cancel()

    def synthesize(
        self,
        text: str,
        voice: VoiceSpec | None = None,
        speed: float | None = None,
        pitch: float | None = None,
    ) -> Any:
        from ayris.audio.tts.base import concat_chunks

        return concat_chunks(list(self.synthesize_stream(text, voice, speed, pitch)))

    def cancel(self) -> None:
        with contextlib.suppress(Exception):
            self._control.call("tts", "cancel", {}, autostart=False)

    def unload(self) -> None:
        self._loaded = False
        with contextlib.suppress(Exception):
            self._control.call("tts", "cancel", {}, autostart=False)


def _local_provider(
    engine_name: str,
    voice_id: str,
    *,
    noise_scale: float | None = None,
    threads: int = 2,
    gpu: str = "auto",
) -> EngineProvider:
    """A provider that constructs and loads a local engine on first use.

    ``noise_scale`` is the expressiveness setting; only Piper reads it, but it is
    threaded in for every local engine so the provider does not have to special-case
    which one it is building. ``None`` leaves the voice on its own default.
    """

    def provide() -> TtsEngine:
        import time as _time

        voice = _resolve_local_voice(engine_name, voice_id)
        options = TtsOptions(noise_scale=noise_scale, threads=threads, gpu=gpu)
        if engine_name == "silero":
            try:
                from ayris.gui.widgets.resource_monitor import active_worker_control

                ctl: Any = active_worker_control()
                if ctl is not None:
                    # Workers register on a background startup thread; wait briefly
                    # so Silero always runs in tts_worker instead of loading torch in main.
                    deadline = _time.monotonic() + 20.0
                    while _time.monotonic() < deadline:
                        if any(s.kind == "tts" for s in ctl.status()):
                            proxy = _WorkerTtsEngine(ctl, voice, options)
                            proxy.load(voice, options)
                            return proxy  # type: ignore[return-value]
                        _time.sleep(0.2)
            except Exception:
                _log.warning(
                    "tts: не удалось подключить tts_worker для Silero, откат в main",
                    exc_info=True,
                )
        engine = create_engine(engine_name)
        engine.load(voice, options)
        return engine

    return provide


def _cloud_provider(
    engine_name: str,
    voice_id: str,
    credential_ref: str,
    *,
    endpoint: str = "",
    model: str = "",
    folder_id: str = "",
) -> EngineProvider:
    """A provider that constructs and loads a cloud engine on first use.

    Only a *reference* to the credential is passed; the engine reads the key from
    the Windows credential store itself and it never enters the configuration. An
    empty ``voice_id`` lets the provider speak in its own default voice, which is
    what the fallback slot wants — the user picked a local voice, not this one.

    ``endpoint`` and ``model`` are the generic OpenAI-compatible engine's settings;
    they are threaded in only when set, so a blank endpoint never overrides another
    provider's built-in default and a named provider (Yandex, Google, …) keeps its
    own base URL when it happens to be wired as the fallback slot.
    """

    def provide() -> TtsEngine:
        engine = create_cloud_engine(engine_name)
        voice = VoiceSpec(engine=engine_name, voice_id=voice_id)
        extra: dict[str, object] = {"credential_ref": credential_ref}
        if endpoint:
            extra["endpoint"] = endpoint
        if model:
            extra["model"] = model
        if folder_id:
            extra["folder_id"] = folder_id
        if engine_name == "yandex":
            extra.update(read_timeout_sec=5.0, max_retries=0)
        engine.load(voice, TtsOptions(extra=extra))
        return engine

    return provide


def _resolve_local_voice(
    engine_name: str, voice_id: str, *, directory: Path | None = None
) -> VoiceSpec:
    """Resolve a configured local voice name to a spec, mirroring the worker.

    An enumerable voice is used as enumerated — that carries the real path,
    language and sample rate; anything else becomes a bare spec the engine
    resolves by its own conventions, so a hand-written ``config.toml`` naming just
    ``ru_RU-irina-medium`` keeps working.
    """
    if directory is None:
        directory = get_paths().tts_models_dir
    candidate = Path(voice_id)
    for spec in engine_class(engine_name).voices(directory):
        if voice_id in {spec.voice_id, spec.path, spec.display_name}:
            return spec
    return VoiceSpec(
        engine=engine_name,
        voice_id=candidate.stem if candidate.is_absolute() else voice_id,
        path=str(candidate) if candidate.is_absolute() else "",
    )


_ACTIVE_ROUTER: TtsRouter | None = None
_ROUTER_LOCK: Final = threading.Lock()


def set_active_tts_router(router: TtsRouter | None) -> None:
    """Register (or clear) the router the pipeline and sound library speak through."""
    global _ACTIVE_ROUTER
    with _ROUTER_LOCK:
        _ACTIVE_ROUTER = router


def active_tts_router() -> TtsRouter | None:
    """The router registered with :func:`set_active_tts_router`, if any."""
    with _ROUTER_LOCK:
        return _ACTIVE_ROUTER
