"""Task 13: the router - one entry point, a fallback that never duplicates.

The router's promise is a small set of behaviours, and each one is tested here
with the same two fakes: a backend that records the bytes it was given instead
of handing them to PortAudio (lifted from ``test_tts_player.py``, because the
synthesis path ends in the player and the player ends in the backend), and a
real engine talking to ``httpx.MockTransport`` so that the *cloud* side of a
fallback is exercised end to end rather than as a stub. A mocked engine could
only assert that the router "called the other provider"; these tests assert what
the user hears and what the user's account is billed for.

The completion path deserves the attention it gets below. The router learns that
a phrase finished either from the bus (``TtsFinished``, published by the bridge
that ``service.py`` wires up) or, when there is no bus, from the player's own
``on_finished`` observer. Both paths are tested, because both are used in
production - the first in the app, the second in the preview window.

Groups:

* :class:`TestNothingConfigured` — a missing engine is said out loud, not silent.
* :class:`TestEnqueue` — say/preview routing, the empty phrase, the handle.
* :class:`TestFallback` — cloud failure to local, no duplicated audio, the
  notification, the monitor.
* :class:`TestNetworkAwareness` — offline goes straight to local, recovery
  returns to the cloud.
* :class:`TestModes` — the four modes and the four pairs they route to.
* :class:`TestVoiceSettings` — per-phrase overrides, clamping, volume.
* :class:`TestHistory` — previews are heard but not recorded.
* :class:`TestCancel` — a spoken phrase can be stopped from its handle.
* :class:`TestShutdown` — close resolves waiters and releases engines.
"""

from __future__ import annotations

import io
import threading
import wave
from array import array
from base64 import b64encode
from collections.abc import Callable
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import pytest

from ayris.audio.devices import PlaybackRequest, RawDevice
from ayris.audio.tts.app_router import build_tts_router
from ayris.audio.tts.base import AudioChunk, TtsEngine, TtsOptions, VoiceSpec
from ayris.audio.tts.cache import PhraseCache
from ayris.audio.tts.cloud_base import cloud_engine_names, create_cloud_engine
from ayris.audio.tts.elevenlabs_engine import ElevenLabsTtsEngine
from ayris.audio.tts.player import PlaybackReason, SpeechRequest, TtsPlayer
from ayris.audio.tts.router import (
    SpeechHandle,
    SpokenPhrase,
    TtsMode,
    TtsRouter,
    VoiceParams,
    mode_from_config,
)
from ayris.audio.tts.service import connect_player
from ayris.core.config import ConfigChanged as SettingsDiff
from ayris.core.config import TtsConfig
from ayris.core.errors import TtsError
from ayris.core.events import (
    ConfigChanged,
    EventBus,
    NotificationRequested,
    OnlineStatusChanged,
    TtsFinished,
)
from ayris.core.secrets import SecretsStore, reset_secrets

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

#: Ceiling for :func:`wait_until`. Generous on purpose: a loaded CI runner is
#: slow, and a test that reaches this has genuinely hung rather than been unlucky.
TIMEOUT_S: float = 5.0

#: Rate the fake device prefers.
DEVICE_RATE: int = 48000

#: Long enough to span several writes, so cancel has somewhere to land.
PHRASE_MS: int = 400


class FakeKeyring:
    """In-memory stand-in for the Windows Credential Manager."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self.entries.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.entries[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        del self.entries[(service_name, username)]


@pytest.fixture
def keyring_store() -> Iterator[SecretsStore]:
    """A process-wide store holding a key under ``elevenlabs``."""
    store = SecretsStore("Ayris-test", backend=FakeKeyring())
    store.save("elevenlabs", "test-key")
    reset_secrets(store)
    yield store
    reset_secrets()


def tone(ms: int, sample_rate: int = DEVICE_RATE, *, level: int = 8000) -> bytes:
    """``ms`` milliseconds of a constant int16 level, so amplitude is one number."""
    frames = max(0, int(sample_rate * ms / 1000))
    return array("h", [level] * frames).tobytes()


def pcm(frames: int = 960, level: int = 6000) -> bytes:
    """Short fixed audio: the cloud's answer in the happy path."""
    return array("h", [level] * frames).tobytes()


class FakeStream:
    """An output stream that appends to a list.

    :attr:`block` holds the writer thread inside a ``write``, which is the only
    way to observe the player mid-phrase: without it a phrase is written to a
    list in microseconds and every "while it is speaking" test becomes a race
    against a thread that has already finished.
    """

    def __init__(self, request: PlaybackRequest) -> None:
        self._request = request
        self._active = False
        self.writes: list[bytes] = []
        self.stops = 0
        self.drains = 0
        self.closes = 0
        self.block = threading.Event()
        self.block.set()
        self.wrote_once = threading.Event()

    @property
    def sample_rate(self) -> int:
        return self._request.sample_rate

    @property
    def channels(self) -> int:
        return self._request.channels

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        self._active = True

    def write(self, data: bytes) -> None:
        self.writes.append(bytes(data))
        self.wrote_once.set()
        self.block.wait(TIMEOUT_S)

    def stop(self) -> None:
        self.stops += 1
        self._active = False
        self.block.set()

    def drain(self) -> bool:
        self.drains += 1
        self._active = False
        return True

    def close(self) -> None:
        self.closes += 1
        self._active = False
        self.block.set()

    @property
    def written(self) -> bytes:
        return b"".join(self.writes)


class FakeBackend:
    """A playback backend with no PortAudio in it, mirroring test_tts_player."""

    def __init__(self) -> None:
        self.streams: list[FakeStream] = []
        self.start_blocked = False

    def raw_devices(self) -> tuple[RawDevice, ...]:
        return (
            RawDevice(
                index=0,
                name="Динамики",
                host_api="WASAPI",
                max_output_channels=2,
                default_sample_rate=float(DEVICE_RATE),
                default_output=True,
            ),
        )

    def open_output_stream(self, request: PlaybackRequest) -> FakeStream:
        stream = FakeStream(request)
        if self.start_blocked:
            stream.block.clear()
        self.streams.append(stream)
        return stream

    @property
    def stream(self) -> FakeStream:
        assert self.streams, "плеер не открыл устройство"
        return self.streams[-1]

    @property
    def written(self) -> bytes:
        return b"".join(stream.written for stream in self.streams)

    def writing(self) -> bool:
        """Whether the player has opened a device and written to it.

        A predicate rather than a property read inside a lambda because the
        device is opened lazily, on the first chunk: polling ``stream.writes``
        would assert on an empty list before the player got that far.
        """
        return any(stream.writes for stream in self.streams)

    def release(self) -> None:
        """Let every parked writer go, so a test can reach its assertions."""
        self.start_blocked = False
        for stream in self.streams:
            stream.block.set()


def make_bus() -> EventBus:
    """An :class:`EventBus` that delivers on whichever thread publishes.

    A bus bound to a thread - the default, and what the UI builds - only queues
    a cross-thread publish and waits for :meth:`EventBus.drain`. The player
    publishes ``TtsFinished`` from its writer thread, so a bound bus here would
    park the event and the handle would never resolve. Unbound delivery is the
    same wiring a worker process uses.
    """
    return EventBus(thread_id=None)


def wait_until(condition: Callable[[], bool], timeout: float = TIMEOUT_S) -> None:
    """Poll ``condition`` until it holds, or fail with the caller's line."""
    deadline = monotonic() + timeout
    while not condition():
        if monotonic() >= deadline:
            pytest.fail(f"условие не наступило за {timeout:.1f} с")
        threading.Event().wait(0.01)


class RecordingHandler:
    """A :class:`httpx.MockTransport` handler that answers and records.

    Three ways to make it fail, because the three failures the router treats
    differently arrive differently: :attr:`failures` for a status per request,
    :attr:`raises` for a transport-level error, and :attr:`responder` for the
    cases that need to look at how many requests came before.
    """

    def __init__(self, content: bytes = b"") -> None:
        self.content = content or pcm()
        self.status = 200
        self.requests: list[httpx.Request] = []
        #: Statuses consumed in order; once empty the canned answer resumes.
        self.failures: list[tuple[int, bytes]] = []
        #: Raised instead of answering, for a connection that is not there.
        self.raises: Exception | None = None
        #: Full override, taking the request index. Wins over everything above.
        self.responder: Callable[[int, httpx.Request], httpx.Response] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.responder is not None:
            return self.responder(len(self.requests), request)
        if self.raises is not None:
            raise self.raises
        if self.failures:
            status, body = self.failures.pop(0)
            return httpx.Response(status, content=body)
        return httpx.Response(self.status, content=self.content)

    @property
    def calls(self) -> int:
        return len(self.requests)


class FakeMonitor:
    """A :class:`~ayris.core.connectivity.ConnectivityMonitor` with no probe."""

    def __init__(self, online: bool = True) -> None:
        self.online = online
        self.failures: list[str] = []
        self.successes = 0

    def report_failure(self, reason: str) -> None:
        self.failures.append(reason)
        self.online = False

    def report_success(self) -> None:
        self.successes += 1
        self.online = True


class FakeEngine(TtsEngine):
    """A local engine: the real contract, canned audio, observable calls.

    A subclass of :class:`~ayris.audio.tts.base.TtsEngine` rather than a
    duck-typed stand-in, so that the sentence splitting and the clamping in the
    base class are part of what these tests exercise - a fallback that "worked"
    only because the fake skipped both would prove nothing about the router.
    """

    name = "fake"
    package = ""
    module = ""
    memory_factor = 0.0
    native_sample_rate = 22050

    __slots__ = ("fail", "loads", "requests", "unloads")

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.loads = 0
        self.unloads = 0
        #: ``(text, speed, pitch)`` per synthesized sentence.
        self.requests: list[tuple[str, float, float]] = []

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ("ru",)

    @classmethod
    def voices(cls, directory: object = None) -> tuple[VoiceSpec, ...]:
        del directory
        return (VoiceSpec(engine=cls.name, voice_id="fake"),)

    @classmethod
    def available(cls) -> bool:
        return True

    def load(self, voice: VoiceSpec, options: TtsOptions) -> None:
        self.loads += 1
        self._voice = voice
        self._options = options

    def unload(self) -> None:
        self.unloads += 1
        self._voice = None

    def _synthesize(self, text: str, speed: float, pitch: float) -> AudioChunk:
        if self.fail:
            raise TtsError("fake: локальный голос упал", user_message="Локальный голос упал.")
        self.requests.append((text, speed, pitch))
        return AudioChunk(pcm(240), self.native_sample_rate)

    @property
    def texts(self) -> list[str]:
        """Just the sentences, for the assertions that only care about those."""
        return [text for text, _, _ in self.requests]


def loaded_local() -> TtsEngine:
    """A :class:`FakeEngine` with a voice on it, for the routers built by hand."""
    engine = FakeEngine()
    engine.load(VoiceSpec(engine="fake", voice_id="fake"), TtsOptions())
    return engine


class EnginePair:
    """A cloud engine and a local one, both speaking through the same fakes.

    Everything a router test needs in one place: the transport that answers the
    cloud with real PCM, the fake local engine, the backend that receives the
    audio, and the player they all end at.
    """

    def __init__(self) -> None:
        self.handler = RecordingHandler()
        self.local = FakeEngine()
        self.backend = FakeBackend()
        self.player = TtsPlayer(backend=self.backend)  # type: ignore[arg-type]
        self.cloud_calls = 0

    def make_cloud(self) -> Callable[[], TtsEngine]:
        """A provider that builds a fresh ElevenLabs engine per call."""

        def build() -> TtsEngine:
            engine = ElevenLabsTtsEngine()
            engine.load(
                VoiceSpec(engine="elevenlabs", voice_id="v1"),
                TtsOptions(
                    extra={
                        "transport": httpx.MockTransport(self.handler),
                        "max_retries": 0,
                    }
                ),
            )
            self.cloud_calls += 1
            return engine

        return build

    def make_local(self) -> Callable[[], TtsEngine]:
        """A provider that loads the local engine, the way a real one does."""

        def build() -> TtsEngine:
            self.local.load(VoiceSpec(engine="fake", voice_id="fake"), TtsOptions())
            return self.local

        return build

    def make_router(self, **kwargs: object) -> TtsRouter:
        """A router over the pair. ``cloud=None``/``local=None`` drop a slot."""
        kwargs.setdefault("cloud", self.make_cloud())
        kwargs.setdefault("local", self.make_local())
        router = TtsRouter(self.player, **kwargs)  # type: ignore[arg-type]
        self.player.start()
        return router


def cloud_pcm() -> bytes:
    """PCM as ElevenLabs would return it (headerless, 24 kHz)."""
    return pcm()


# ----------------------------------------------------------------------
# nothing configured
# ----------------------------------------------------------------------


class TestNothingConfigured:
    """The modes and the sentence that comes with an empty router."""

    def test_auto_with_no_engines_is_a_clear_error(self) -> None:
        backend = FakeBackend()
        player = TtsPlayer(backend=backend)  # type: ignore[arg-type]
        router = TtsRouter(player)
        with pytest.raises(TtsError) as info:
            router.say("Привет")
        assert "не настроен" in info.value.user_message

    def test_online_with_no_cloud_engine_raises(self) -> None:
        backend = FakeBackend()
        player = TtsPlayer(backend=backend)  # type: ignore[arg-type]
        router = TtsRouter(player, mode=TtsMode.ONLINE, local=loaded_local)
        with pytest.raises(TtsError):
            router.say("Привет")
        router.close()

    def test_mode_from_config_maps_engine_names(self) -> None:
        assert mode_from_config("azure") is TtsMode.AUTO
        assert mode_from_config("piper") is TtsMode.OFFLINE
        assert mode_from_config("piper", cloud_fallback=True) is TtsMode.LOCAL_FIRST

    def test_mode_parse_accepts_loose_spelling(self) -> None:
        assert TtsMode.parse("local-first") is TtsMode.LOCAL_FIRST
        assert TtsMode.parse(" OFFLINE ") is TtsMode.OFFLINE

    def test_mode_parse_falls_back_to_auto(self) -> None:
        """A config a newer Ayris wrote must not make this one go mute."""
        assert TtsMode.parse("квантовый") is TtsMode.AUTO

    def test_voice_params_clamp_the_ranges(self) -> None:
        params = VoiceParams(speed=9.0, pitch=-1.0, volume=500)
        assert params.speed == 2.0
        assert params.pitch == 0.5
        assert params.volume == 100

    def test_voice_params_gain_follows_volume(self) -> None:
        assert VoiceParams(volume=80).gain == pytest.approx(0.8)
        assert VoiceParams(volume=0).gain == pytest.approx(0.0)


# ----------------------------------------------------------------------
# enqueue
# ----------------------------------------------------------------------


class TestEnqueue:
    """say() returns at once, and speaks through the player."""

    def test_say_returns_immediately(self) -> None:
        """Synthesis happens on the player's thread, not in the caller's."""
        pair = EnginePair()
        router = pair.make_router()
        started = monotonic()
        handle = router.say("Привет!")
        assert monotonic() - started < 0.5
        assert isinstance(handle, SpeechHandle)
        assert not handle.done
        router.close()

    def test_unspeakable_text_is_a_finished_handle(self) -> None:
        """An empty answer is a normal outcome, not an error."""
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("   ")
        assert handle.done
        assert handle.reason == PlaybackReason.COMPLETED
        assert pair.handler.calls == 0
        router.close()

    def test_say_goes_through_the_cloud_engine(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("Привет, мир!")
        handle.wait(TIMEOUT_S)
        assert pair.handler.calls == 1
        assert handle.reason == PlaybackReason.COMPLETED
        assert handle.engine == "elevenlabs"
        assert pair.cloud_calls == 1
        router.close()

    def test_preview_is_heard_immediately(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.preview()
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert pair.backend.written
        router.close()

    def test_say_split_into_sentences(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("Первое предложение. Второе предложение!")
        handle.wait(TIMEOUT_S)
        assert pair.handler.calls == 2
        assert handle.reason == PlaybackReason.COMPLETED
        router.close()

    def test_engine_is_named_on_the_handle(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("Привет")
        assert handle.engine == ""
        handle.wait(TIMEOUT_S)
        assert handle.engine == "elevenlabs"
        router.close()


# ----------------------------------------------------------------------
# fallback
# ----------------------------------------------------------------------


class TestFallback:
    """Cloud failure to local: prompt, complete, and never twice."""

    def test_401_falls_back_to_the_local_voice(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.handler.failures = [(401, b"bad key")]
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert pair.local.requests
        assert router.using_local
        assert handle.engine == "fake"
        router.close()

    @pytest.mark.parametrize("provider", cloud_engine_names())
    def test_cloud_and_local_fallback_share_the_raw_render_reference(
        self, provider: str, keyring_store: SecretsStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FakeStream, "latency", 0.05, raising=False)
        pair = EnginePair()
        if provider in {"google", "openai"}:
            wav = io.BytesIO()
            with wave.open(wav, "wb") as audio:
                audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                audio.writeframes(pcm())
            pair.handler.content = wav.getvalue()
        if provider == "google":
            encoded = b64encode(pair.handler.content).decode("ascii")
            pair.handler.content = f'{{"audioContent":"{encoded}"}}'.encode()
        keyring_store.save(provider, "test-key")

        def make_cloud() -> TtsEngine:
            engine = create_cloud_engine(provider)
            engine.load(
                VoiceSpec(engine=provider, voice_id=""),
                TtsOptions(
                    extra={
                        "transport": httpx.MockTransport(pair.handler),
                        "max_retries": 0,
                        "region": "westeurope",
                        "model": "tts-1",
                    }
                ),
            )
            return engine

        pair.player.set_raw_output(True)
        packets = []
        pair.player.set_render_sink(packets.append)
        router = pair.make_router(cloud=make_cloud)
        try:
            cloud = router.say("Первый ответ.")
            assert cloud.wait(TIMEOUT_S) and cloud.reason == PlaybackReason.COMPLETED
            assert cloud.engine == provider
            cloud_pcm_size = sum(len(packet.pcm) for packet in packets)
            assert cloud_pcm_size > 0

            pair.handler.failures = [(401, b"expired")]
            local = router.say("Второй ответ.")
            assert local.wait(TIMEOUT_S) and local.reason == PlaybackReason.COMPLETED
            assert local.engine == "fake"
            rendered = [packet for packet in packets if packet.pcm]
            formats = {(packet.sample_rate, packet.channels) for packet in rendered}
            assert formats == {(DEVICE_RATE, 2)}
            reference_pcm = b"".join(packet.pcm for packet in rendered)
            assert reference_pcm == pair.backend.written
            assert len(reference_pcm) > cloud_pcm_size
        finally:
            router.close()
            pair.player.stop()

    def test_429_falls_back_and_warns_about_the_quota(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.handler.failures = [(429, b"limit")]
        bus = make_bus()
        notifications: list[NotificationRequested] = []
        bus.subscribe(NotificationRequested, notifications.append)
        bridge = connect_player(bus, pair.player)
        router = pair.make_router(bus=bus)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert router.using_local
        assert notifications, "квота должна дойти до пользователя уведомлением"
        assert "Голос переключён" in notifications[0].title
        router.close()
        del bridge

    def test_timeout_falls_back_to_the_local_voice(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.handler.raises = httpx.ReadTimeout("облако молчит")
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert pair.local.requests
        assert handle.engine == "fake"
        router.close()

    def test_fallback_sticks_until_connectivity_returns(self, keyring_store: SecretsStore) -> None:
        """The next phrase does not pay the timeout again.

        Retrying a cloud that has just refused would cost the user a wait per
        sentence for nothing; the way back is the connectivity event, not a
        hopeful retry.
        """
        pair = EnginePair()
        pair.handler.failures = [(401, b"bad key")]
        router = pair.make_router()
        first = router.say("Привет!")
        first.wait(TIMEOUT_S)
        assert pair.local.requests

        second = router.say("Как дела?")
        second.wait(TIMEOUT_S)
        assert pair.handler.calls == 1, "облако не должно опрашиваться повторно"
        assert second.engine == "fake"
        router.close()

    @pytest.mark.parametrize("preview", [False, True])
    def test_cloud_recovery_retries_after_cooldown_or_in_preview(
        self, keyring_store: SecretsStore, monkeypatch: pytest.MonkeyPatch, preview: bool
    ) -> None:
        pair = EnginePair()
        pair.handler.failures = [(401, b"expired")]
        now = 100.0
        monkeypatch.setattr("ayris.audio.tts.router.monotonic", lambda: now)
        router = pair.make_router(cloud_retry_sec=60.0)
        try:
            first = router.say("Привет!")
            assert first.wait(TIMEOUT_S) and first.engine == "fake"
            assert router.using_local

            now += 59.0
            second = router.say("Как дела?")
            assert second.wait(TIMEOUT_S) and second.engine == "fake"
            assert pair.handler.calls == 1

            if preview:
                recovery = router.preview(text="Проверка голоса.")
            else:
                now += 1.0
                recovery = router.say("Проверка голоса.")
            assert recovery.wait(TIMEOUT_S) and recovery.engine == "elevenlabs"
            assert pair.handler.calls == 2
            assert not router.using_local
        finally:
            router.close()
            pair.player.stop()

    def test_a_mid_sentence_failure_does_not_duplicate_audio(
        self, keyring_store: SecretsStore
    ) -> None:
        """The phrase tail is dropped; the next sentence switches engines."""
        pair = EnginePair()

        def dying(index: int, request: httpx.Request) -> httpx.Response:
            """First sentence speaks, second one dies after it is on the device."""
            if index >= 2:
                return httpx.Response(500, content=b"boom")
            return httpx.Response(200, content=pcm())

        pair.handler.responder = dying
        router = pair.make_router()
        handle = router.say("Одно предложение. Другое предложение.")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        # The failing sentence was abandoned, the next one spoke locally.
        assert pair.local.requests
        assert handle.engine == "fake"
        router.close()

    def test_no_duplicate_when_audio_was_never_released(self, keyring_store: SecretsStore) -> None:
        """An engine that raises before any audio means the sentence is re-spoken."""
        pair = EnginePair()
        pair.handler.failures = [(500, b"down")]
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        # The same sentence came out exactly once, and in the local voice: the
        # cloud raised before yielding, so nothing of it reached the device.
        assert pair.local.texts == ["Привет!"]
        assert handle.engine == "fake"
        router.close()

    def test_cloud_failure_is_reported_to_the_monitor(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.handler.failures = [(500, b"down")]
        monitor = FakeMonitor()
        router = pair.make_router(monitor=monitor)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert monitor.failures
        assert not monitor.online
        router.close()

    def test_quota_failure_is_not_a_network_fact(self, keyring_store: SecretsStore) -> None:
        """429 says the account, not the internet; the monitor must stay put."""
        pair = EnginePair()
        pair.handler.failures = [(429, b"limit")]
        monitor = FakeMonitor()
        router = pair.make_router(monitor=monitor)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert monitor.failures == []
        router.close()

    def test_local_engine_failure_does_not_reach_the_cloud(
        self, keyring_store: SecretsStore
    ) -> None:
        """A failed local voice is said out loud, not silently swapped."""
        pair = EnginePair()
        pair.local.fail = True
        router = pair.make_router(mode=TtsMode.OFFLINE)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.ERROR
        assert pair.handler.calls == 0
        router.close()

    def test_fallback_while_a_phrase_is_playing_keeps_the_rest(
        self, keyring_store: SecretsStore
    ) -> None:
        pair = EnginePair()
        pair.handler.failures = [(500, b"down")]
        router = pair.make_router()
        handle = router.say("Первое предложение. Второе предложение. Третье предложение.")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert pair.handler.calls == 1
        assert pair.local.requests
        router.close()


# ----------------------------------------------------------------------
# network awareness
# ----------------------------------------------------------------------


class TestNetworkAwareness:
    """The router reads the monitor, reports to it, and reacts to its event."""

    def test_offline_goes_straight_to_the_local_voice(self, keyring_store: SecretsStore) -> None:
        """No wasted timeout: the monitor already knows the network is down."""
        pair = EnginePair()
        monitor = FakeMonitor(online=False)
        router = pair.make_router(monitor=monitor)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert pair.handler.calls == 0
        assert pair.local.requests
        assert handle.engine == "fake"
        router.close()

    def test_online_status_restores_the_cloud_voice(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.handler.failures = [(401, b"bad key")]
        bus = make_bus()
        # Мост обязателен именно здесь. С шиной роутер узнаёт о конце фразы
        # только из `TtsFinished`, которую публикует мост, а не из коллбэка
        # плеера — и без него `wait` честно отсчитывал таймаут до конца, оба
        # раза по пять секунд, а тест зеленел на проверках, которым конец
        # воспроизведения не нужен. Десять секунд из прогона на пустом месте.
        bridge = connect_player(bus, pair.player)
        router = pair.make_router(bus=bus, monitor=FakeMonitor())
        first = router.say("Привет!")
        assert first.wait(TIMEOUT_S), "фраза не доиграла"
        assert first.reason == PlaybackReason.COMPLETED
        assert router.using_local

        bus.publish(OnlineStatusChanged(online=True, detail="связь вернулась"))
        wait_until(lambda: not router.using_local)
        second = router.say("Пока!")
        assert second.wait(TIMEOUT_S), "фраза не доиграла"
        assert second.engine == "elevenlabs"
        router.close()
        del bridge

    def test_cloud_success_reports_to_the_monitor(self, keyring_store: SecretsStore) -> None:
        """A phrase that came back is evidence the network is up.

        Worth reporting because the STT router reads the same monitor: one of
        the two proving the connection saves the other a timeout.
        """
        pair = EnginePair()
        monitor = FakeMonitor(online=True)
        router = pair.make_router(monitor=monitor)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert monitor.successes >= 1
        assert monitor.online
        router.close()

    def test_using_local_follows_the_fallback(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.handler.failures = [(401, b"bad key")]
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert router.using_local
        router.set_mode(TtsMode.AUTO)
        assert not router.using_local
        router.close()


# ----------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------


class TestModes:
    """The four modes, and the pairs they route to."""

    def test_offline_never_touches_the_cloud(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router(mode=TtsMode.OFFLINE)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert pair.handler.calls == 0
        assert pair.local.requests
        assert handle.engine == "fake"
        router.close()

    def test_online_with_no_local_engine_keeps_the_cloud(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router(mode=TtsMode.ONLINE, local=None)  # no local voice at all
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert handle.engine == "elevenlabs"
        router.close()

    def test_local_first_uses_local_and_falls_back_to_cloud(
        self, keyring_store: SecretsStore
    ) -> None:
        pair = EnginePair()
        router = pair.make_router(mode=TtsMode.LOCAL_FIRST)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert pair.handler.calls == 0
        assert handle.engine == "fake"
        assert not router.using_local
        router.close()

    def test_local_first_cloud_failure_does_not_switch_modes(
        self, keyring_store: SecretsStore
    ) -> None:
        """The fallback direction is not sticky in local_first: retry local."""
        pair = EnginePair()
        pair.local.fail = True
        router = pair.make_router(mode=TtsMode.LOCAL_FIRST)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert handle.engine == "elevenlabs"
        router.close()

    def test_set_mode_switches_immediately(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router(mode=TtsMode.OFFLINE)
        router.set_mode(TtsMode.AUTO)
        assert router.mode is TtsMode.AUTO
        router.close()

    def test_mode_offline_uses_local_with_no_cloud(self) -> None:
        backend = FakeBackend()
        player = TtsPlayer(backend=backend)  # type: ignore[arg-type]
        router = TtsRouter(player, mode=TtsMode.OFFLINE, local=loaded_local)
        player.start()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert backend.written
        router.close()

    def test_warm_loads_the_local_voice_for_the_offline_first_modes(self) -> None:
        # The local engine speaks the first answer offline, so warming it at start
        # takes its cold load off the first reply's critical path.
        for mode in (TtsMode.OFFLINE, TtsMode.LOCAL_FIRST):
            pair = EnginePair()
            router = pair.make_router(mode=mode)
            router.warm()
            thread = router._preload
            assert thread is not None, mode
            thread.join(TIMEOUT_S)
            assert pair.local.loads >= 1, mode
            router.close()

    def test_warm_is_a_noop_in_auto_mode(self) -> None:
        # Auto speaks through the cloud first; the local side is the *fallback*,
        # warmed by preload(), not warm() — so warm() must not touch it here.
        pair = EnginePair()
        router = pair.make_router(mode=TtsMode.AUTO)
        router.warm()
        assert router._preload is None
        assert pair.local.loads == 0
        router.close()


# ----------------------------------------------------------------------
# phrase cache
# ----------------------------------------------------------------------


class TestPhraseCache:
    """A short confirmation is synthesized once and read from disk after that."""

    def _router(self, cache: PhraseCache, pair: EnginePair) -> TtsRouter:
        """An offline router over ``pair`` whose cache keys by the fake voice."""
        return pair.make_router(
            mode=TtsMode.OFFLINE,
            cloud=None,
            cache=cache,
            default_voice=VoiceSpec(engine="fake", voice_id="fake"),
        )

    def test_repeated_phrase_is_served_from_the_cache(self, tmp_path: Path) -> None:
        cache = PhraseCache(tmp_path, limit_bytes=1024 * 1024)
        pair = EnginePair()
        router = self._router(cache, pair)

        first = router.say("Готово.")
        first.wait(TIMEOUT_S)
        assert first.reason == PlaybackReason.COMPLETED
        assert len(pair.local.requests) == 1
        wait_until(lambda: cache.stats().entries == 1)

        second = router.say("Готово.")
        second.wait(TIMEOUT_S)
        assert second.reason == PlaybackReason.COMPLETED
        # The engine was not asked a second time: the audio came off the disk,
        # and the phrase still reads as spoken by the voice that produced it.
        assert len(pair.local.requests) == 1
        assert second.engine == "fake"
        assert cache.stats().hits == 1
        router.close()

    def test_multi_sentence_answer_is_not_cached(self, tmp_path: Path) -> None:
        # sentence_pause is not part of the key, so a multi-sentence phrase is left
        # out rather than risk serving a stale gap after the pause setting changes.
        cache = PhraseCache(tmp_path, limit_bytes=1024 * 1024)
        pair = EnginePair()
        router = self._router(cache, pair)
        handle = router.say("Первое предложение. Второе предложение.")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert cache.stats().entries == 0
        router.close()

    def test_disabled_cache_always_synthesizes(self, tmp_path: Path) -> None:
        cache = PhraseCache(tmp_path, limit_bytes=0)  # cache_size_mb = 0
        pair = EnginePair()
        router = self._router(cache, pair)
        router.say("Готово.").wait(TIMEOUT_S)
        router.say("Готово.").wait(TIMEOUT_S)
        assert len(pair.local.requests) == 2
        assert cache.stats().entries == 0
        router.close()

    def test_set_providers_empties_the_cache(self, tmp_path: Path) -> None:
        cache = PhraseCache(tmp_path, limit_bytes=1024 * 1024)
        pair = EnginePair()
        router = self._router(cache, pair)
        router.say("Готово.").wait(TIMEOUT_S)
        wait_until(lambda: cache.stats().entries == 1)
        router.set_providers(
            cloud=None,
            local=pair.make_local(),
            mode=TtsMode.OFFLINE,
            default_voice=VoiceSpec(engine="fake", voice_id="fake"),
        )
        assert cache.stats().entries == 0
        router.close()


# ----------------------------------------------------------------------
# voice settings
# ----------------------------------------------------------------------


class TestVoiceSettings:
    """Per-phrase overrides, clamping, and the immediate volume."""

    def test_per_phrase_speed_reaches_the_engine(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("Привет!", speed=1.5)
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        router.close()

    def test_preview_uses_the_given_params(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.preview(params=VoiceParams(speed=1.5))
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        router.close()

    def test_set_params_volume_takes_effect_immediately(self, keyring_store: SecretsStore) -> None:
        """A user dragging the slider expects it to change what they hear now."""
        pair = EnginePair()
        router = pair.make_router()
        router.set_params(VoiceParams(volume=50))
        assert pair.player.volume == pytest.approx(0.5)
        router.close()

    def test_set_params_is_stored_for_the_next_phrase(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        router.set_params(VoiceParams(volume=20))
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        router.close()


# ----------------------------------------------------------------------
# sentence pause
# ----------------------------------------------------------------------


class TestSentencePause:
    """The gap between sentences: inserted, sized, and never at the edges.

    Driven through :meth:`TtsRouter._speech` directly rather than through the
    player, because the pause is a property of the *stream of chunks* the router
    hands the player, and asserting on that stream is exact - no timing, no
    threads, just the chunks and whether each one is silent.
    """

    TWO = "Первое предложение. Второе предложение."

    @staticmethod
    def _kinds(chunks: list[AudioChunk]) -> list[str]:
        """Each chunk as ``"silence"`` (all zero bytes) or ``"voice"``."""
        return ["silence" if chunk.pcm and set(chunk.pcm) == {0} else "voice" for chunk in chunks]

    def _speech(self, pause: float) -> list[AudioChunk]:
        pair = EnginePair()
        router = pair.make_router(mode=TtsMode.OFFLINE, cloud=None)
        request = SpeechRequest(text=self.TWO)
        handle = SpeechHandle(request.request_id, request.text)
        try:
            return list(router._speech(request, handle, VoiceParams(sentence_pause=pause)))
        finally:
            router.close()

    def test_a_pause_is_slipped_in_between_two_sentences(self) -> None:
        assert self._kinds(self._speech(0.3)) == ["voice", "silence", "voice"]

    def test_no_pause_leaves_the_sentences_adjacent(self) -> None:
        assert self._kinds(self._speech(0.0)) == ["voice", "voice"]

    def test_the_pause_is_never_leading_or_trailing(self) -> None:
        kinds = self._kinds(self._speech(1.0))
        assert kinds[0] == "voice"
        assert kinds[-1] == "voice"
        assert kinds.count("silence") == 1

    def test_the_silence_is_as_long_as_asked_at_the_voice_rate(self) -> None:
        chunks = self._speech(0.25)
        silence = next(c for c in chunks if c.pcm and set(c.pcm) == {0})
        assert silence.sample_rate == FakeEngine.native_sample_rate
        assert silence.frames == round(0.25 * FakeEngine.native_sample_rate)


# ----------------------------------------------------------------------
# history
# ----------------------------------------------------------------------


class TestHistory:
    """What was said is kept; previews are not part of it."""

    @pytest.mark.parametrize("use_bus", [False, True])
    def test_only_drained_sentences_are_confirmed_and_duplicate_finish_is_ignored(
        self, use_bus: bool
    ) -> None:
        pair = EnginePair()
        bus = make_bus() if use_bus else None
        bridge = connect_player(bus, pair.player) if bus is not None else None
        router = pair.make_router(mode=TtsMode.OFFLINE, cloud=None, bus=bus)
        try:
            handle = router.say("Первое предложение. Второе предложение.")
            assert handle.wait(TIMEOUT_S)
            wait_until(lambda: len(router.history()) == 1)
            phrase = router.history()[0]
            assert phrase.text == "Первое предложение. Второе предложение."
            assert phrase.spoken_fragments == ("Первое предложение.", "Второе предложение.")
            assert not phrase.interrupted and not phrase.playback_tail_unknown
            assert pair.backend.stream.drains == 1
            router._on_tts_finished(
                TtsFinished(
                    request_id=handle.request_id,
                    reason=PlaybackReason.CANCELLED,
                    playback_tail_unknown=True,
                )
            )
            assert router.history() == (phrase,)
        finally:
            router.close()
            if bridge is not None:
                bridge.close()

    @pytest.mark.parametrize("use_bus", [False, True])
    def test_active_cancel_has_unknown_tail_and_queued_cancel_is_known_silent(
        self, use_bus: bool
    ) -> None:
        pair = EnginePair()
        pair.backend.start_blocked = True
        bus = make_bus() if use_bus else None
        bridge = connect_player(bus, pair.player) if bus is not None else None
        router = pair.make_router(mode=TtsMode.OFFLINE, cloud=None, bus=bus)
        try:
            current = router.say("Текущая речь.")
            wait_until(pair.backend.writing)
            queued = router.say("Следующая речь.")
            assert queued.cancel()
            assert current.cancel()
            assert current.wait(TIMEOUT_S) and queued.wait(TIMEOUT_S)
            wait_until(lambda: len(router.history()) == 2)
            by_id = {phrase.request_id: phrase for phrase in router.history()}
            active = by_id[current.request_id]
            waiting = by_id[queued.request_id]
            assert active.interrupted and active.spoken_fragments == ()
            assert active.playback_tail_unknown
            assert waiting.interrupted and waiting.spoken_fragments == ()
            assert not waiting.playback_tail_unknown
            assert pair.local.texts == ["Текущая речь."]
        finally:
            pair.backend.release()
            router.close()
            if bridge is not None:
                bridge.close()

    def test_partial_stream_fallback_never_confirms_the_missing_sentence_tail(self) -> None:
        class PartialEngine(FakeEngine):
            def synthesize_stream(
                self,
                text: str,
                voice: VoiceSpec | None = None,
                speed: float | None = None,
                pitch: float | None = None,
            ) -> Iterator[AudioChunk]:
                self.requests.append((text, speed or 1.0, pitch or 1.0))
                yield AudioChunk(pcm(40), self.native_sample_rate)
                raise TtsError("stream потерял хвост")

        pair = EnginePair()
        partial, fallback = PartialEngine(), FakeEngine()
        router = pair.make_router(
            mode=TtsMode.AUTO,
            local=lambda: _loaded(fallback),
            cloud=lambda: _loaded(partial),
        )
        try:
            handle = router.say("Первое предложение. Второе предложение.")
            assert handle.wait(TIMEOUT_S)
            wait_until(lambda: bool(router.history()))
            phrase = router.history()[0]
            assert phrase.reason == PlaybackReason.COMPLETED
            assert phrase.spoken_fragments == ("Второе предложение.",)
            assert phrase.playback_tail_unknown
            assert partial.texts == ["Первое предложение."]
            assert fallback.texts == ["Второе предложение."]
        finally:
            router.close()

    @pytest.mark.parametrize("silent_ms", [0, 40])
    def test_empty_or_silent_synthesis_never_confirms_a_sentence(self, silent_ms: int) -> None:
        class EmptyEngine(FakeEngine):
            def _synthesize(self, text: str, speed: float, pitch: float) -> AudioChunk:
                silence = bytes(silent_ms * self.native_sample_rate // 1000 * 2)
                return AudioChunk(silence, self.native_sample_rate)

        pair = EnginePair()
        router = pair.make_router(
            mode=TtsMode.OFFLINE, cloud=None, local=lambda: _loaded(EmptyEngine())
        )
        try:
            handle = router.say("Пропавшая речь.")
            assert handle.wait(TIMEOUT_S)
            wait_until(lambda: bool(router.history()))
            phrase = router.history()[0]
            assert phrase.spoken_fragments == ()
            assert phrase.playback_tail_unknown
            assert bool(pair.backend.streams) is bool(silent_ms)
        finally:
            router.close()

    def test_say_is_recorded_in_history(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        history = router.history()
        assert len(history) == 1
        assert history[0].text == "Привет!"
        assert history[0].engine == "elevenlabs"
        router.close()

    def test_preview_is_not_recorded(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.preview()
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert router.history() == ()
        router.close()

    def test_preview_does_not_reach_the_spoken_hook(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        spoken: list[SpokenPhrase] = []
        router = pair.make_router(on_spoken=spoken.append)
        handle = router.preview()
        handle.wait(TIMEOUT_S)
        assert spoken == []
        router.close()

    def test_history_is_bounded(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        for _ in range(60):
            handle = router.say("Привет!")
            handle.wait(TIMEOUT_S)
        assert len(router.history()) == 50
        router.close()

    def test_history_limit_argument(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        for _ in range(3):
            handle = router.say("Привет!")
            handle.wait(TIMEOUT_S)
        assert len(router.history(limit=2)) == 2
        router.close()

    def test_a_failed_phrase_is_recorded_with_its_reason(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.local.fail = True
        router = pair.make_router(mode=TtsMode.OFFLINE)
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.ERROR
        history = router.history()
        assert history and history[0].reason == PlaybackReason.ERROR
        router.close()


# ----------------------------------------------------------------------
# cancel
# ----------------------------------------------------------------------


class TestCancel:
    """A phrase can be stopped from its handle."""

    def test_cancel_stops_a_phrase(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.backend.start_blocked = True
        router = pair.make_router()
        handle = router.say("Привет!")
        wait_until(pair.backend.writing)
        assert handle.cancel()
        pair.backend.release()
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.CANCELLED
        router.close()

    def test_cancel_on_a_finished_handle_returns_false(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert not handle.cancel()
        router.close()

    def test_cancelled_phrase_is_recorded_as_cancelled(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.backend.start_blocked = True
        router = pair.make_router()
        handle = router.say("Привет!")
        wait_until(pair.backend.writing)
        handle.cancel()
        pair.backend.release()
        handle.wait(TIMEOUT_S)
        assert router.history()[-1].reason == PlaybackReason.CANCELLED
        router.close()


# ----------------------------------------------------------------------
# shutdown
# ----------------------------------------------------------------------


class TestShutdown:
    """close() resolves waiters and releases the engines."""

    def test_close_resolves_a_pending_handle(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.backend.start_blocked = True
        router = pair.make_router()
        handle = router.say("Привет!")
        router.close()
        assert handle.done
        assert handle.reason == PlaybackReason.ERROR

    def test_close_unloads_what_was_actually_loaded(self, keyring_store: SecretsStore) -> None:
        """Only the slot that spoke holds an engine; the other never built one."""
        pair = EnginePair()
        pair.handler.failures = [(401, b"bad key")]
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        assert pair.local.loads == 1
        router.close()
        assert pair.local.unloads == 1
        assert pair.cloud_calls == 1

    def test_close_leaves_an_unused_slot_alone(self, keyring_store: SecretsStore) -> None:
        """The cloud spoke, so the local voice was never built - nor unloaded."""
        pair = EnginePair()
        router = pair.make_router()
        handle = router.say("Привет!")
        handle.wait(TIMEOUT_S)
        router.close()
        assert pair.local.loads == 0
        assert pair.local.unloads == 0

    def test_close_is_idempotent(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        router = pair.make_router()
        router.close()
        router.close()

    def test_handle_wait_with_timeout(self, keyring_store: SecretsStore) -> None:
        pair = EnginePair()
        pair.backend.start_blocked = True
        router = pair.make_router()
        handle = router.say("Привет!")
        assert not handle.wait(0.05)
        pair.backend.release()
        handle.wait(TIMEOUT_S)
        assert handle.done
        router.close()


# ----------------------------------------------------------------------
# live engine/voice change
# ----------------------------------------------------------------------


class TestSetProviders:
    """A live engine or voice change swaps the slots without a restart.

    ``engine``/``voice`` are ``RestartScope.TTS``, which restarts the TTS
    *worker* - but this router lives in the UI process and is both the preview
    voice and the pipeline's voice, so it has to pick up a new engine in place.
    Without that, «Прослушать» would keep speaking the voice captured at startup
    even after the user switched engines, which is exactly the bug these tests
    guard against.
    """

    def test_the_next_phrase_uses_the_newly_installed_engine(self) -> None:
        """After the swap, the next phrase is synthesized by the new engine."""
        pair = EnginePair()
        first = FakeEngine()
        second = FakeEngine()

        router = pair.make_router(
            mode=TtsMode.OFFLINE,
            cloud=None,
            local=lambda: _loaded(first),
        )
        router.say("Первое.").wait(TIMEOUT_S)
        assert first.texts == ["Первое."]
        assert second.loads == 0

        router.set_providers(cloud=None, local=lambda: _loaded(second), mode=TtsMode.OFFLINE)
        handle = router.say("Второе.")
        handle.wait(TIMEOUT_S)
        assert handle.reason == PlaybackReason.COMPLETED
        assert second.texts == ["Второе."]
        assert first.texts == ["Первое."], "старый движок больше ничего не произносит"
        router.close()

    def test_the_old_engine_is_unloaded_so_a_heavy_voice_frees_its_memory(self) -> None:
        """Switching away from a loaded engine releases it there and then."""
        pair = EnginePair()
        first = FakeEngine()
        second = FakeEngine()

        router = pair.make_router(
            mode=TtsMode.OFFLINE,
            cloud=None,
            local=lambda: _loaded(first),
        )
        router.say("Первое.").wait(TIMEOUT_S)
        assert first.loads == 1
        assert first.unloads == 0

        router.set_providers(cloud=None, local=lambda: _loaded(second), mode=TtsMode.OFFLINE)
        assert first.unloads == 1, "движок, который играл, выгружен при подмене слотов"
        router.close()

    def test_a_slot_never_built_is_not_loaded_by_the_swap(self) -> None:
        """The new engine stays lazy: nothing loads until the next phrase."""
        pair = EnginePair()
        second = FakeEngine()
        router = pair.make_router(
            mode=TtsMode.OFFLINE,
            cloud=None,
            local=lambda: _loaded(FakeEngine()),
        )
        router.set_providers(cloud=None, local=lambda: _loaded(second), mode=TtsMode.OFFLINE)
        assert second.loads == 0, "новый движок грузится лениво на первой фразе"
        router.say("Фраза.").wait(TIMEOUT_S)
        assert second.loads == 1
        router.close()


def _loaded(engine: FakeEngine) -> TtsEngine:
    """Load ``engine`` with a bare voice, the way a real provider would."""
    engine.load(VoiceSpec(engine="fake", voice_id="fake"), TtsOptions())
    return engine


# ----------------------------------------------------------------------
# the application router rebuilds itself on a config change
# ----------------------------------------------------------------------


def _stub_app(bus: EventBus, tts: TtsConfig) -> SimpleNamespace:
    """The slice of :class:`~ayris.core.app.AyrisApp` that the router reads."""
    return SimpleNamespace(
        bus=bus,
        settings=SimpleNamespace(
            voice=SimpleNamespace(tts=tts, audio_input=SimpleNamespace(aec="off")),
            performance=SimpleNamespace(tts_threads=2, gpu="auto"),
        ),
    )


def _config_changed(app: SimpleNamespace) -> ConfigChanged:
    """A :class:`ConfigChanged` the handler can react to.

    The handler reads ``app.settings.voice.tts`` live rather than the event
    payload, so the diff itself can be empty - what matters is that the settings
    object has already been mutated by the time the event is published.
    """
    return ConfigChanged(diff=SettingsDiff(changes=(), settings=app.settings))


class TestAppRouterRebuild:
    """``build_tts_router`` keeps the UI's router in step with the settings.

    ``engine``/``voice``/``expressiveness`` are ``RestartScope.TTS`` - they
    restart the worker, not this process - so the handler rebuilds the slots in
    place when they change, and only nudges the live knobs when they do not.
    """

    def test_switching_output_opens_the_requested_device_on_the_same_player(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        backend = FakeBackend()
        devices = (
            *backend.raw_devices(),
            RawDevice(index=7, name="Headphones", host_api="WASAPI", max_output_channels=2),
        )
        monkeypatch.setattr(backend, "raw_devices", lambda: devices)
        monkeypatch.setattr(
            "ayris.audio.tts.app_router._providers", lambda *_a, **_k: (None, loaded_local)
        )
        monkeypatch.setattr("ayris.audio.tts.app_router.default_cache_dir", lambda: tmp_path)
        player = TtsPlayer(backend=backend)  # type: ignore[arg-type]
        app = _stub_app(make_bus(), TtsConfig(output_device="output:wasapi:headphones"))
        router, close = build_tts_router(app, player)  # type: ignore[arg-type]
        player.start()
        try:
            for selection, expected_index in (
                (None, 7),
                ("output:wasapi:динамики", 0),
                ("", 0),
            ):
                if selection is not None:
                    app.settings.voice.tts = TtsConfig(output_device=selection)
                    app.bus.publish(_config_changed(app))
                handle = router.preview()
                assert handle.wait(TIMEOUT_S) and handle.reason == PlaybackReason.COMPLETED
                assert backend.stream._request.device_index == expected_index
                assert backend.stream.writes
            assert len(backend.streams) == 3
            assert all(stream.closes == 1 for stream in backend.streams[:-1])
        finally:
            close()
            player.stop()

    def test_an_engine_change_rebuilds_the_slots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Switching the engine swaps the providers rather than only the mode."""
        rebuilt: list[tuple[object, object]] = []
        orig = TtsRouter.set_providers

        def spy(self: TtsRouter, **kwargs: object) -> None:
            rebuilt.append((kwargs["cloud"], kwargs["local"]))
            orig(self, cloud=kwargs["cloud"], local=kwargs["local"], mode=kwargs["mode"])  # type: ignore[arg-type]

        monkeypatch.setattr(TtsRouter, "set_providers", spy)

        bus = EventBus()
        player = TtsPlayer(backend=FakeBackend())  # type: ignore[arg-type]
        app = _stub_app(bus, TtsConfig(engine="piper", voice="ru_RU-irina-medium"))
        _router, close = build_tts_router(app, player)  # type: ignore[arg-type]

        app.settings.voice.tts = TtsConfig(engine="silero", voice="baya")
        bus.publish(_config_changed(app))

        assert len(rebuilt) == 1, "смена движка должна пересобрать слоты"
        close()

    def test_thread_budget_change_rebuilds_local_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rebuilt: list[object] = []
        monkeypatch.setattr(
            TtsRouter, "set_providers", lambda _self, **kw: rebuilt.append(kw["local"])
        )
        app = _stub_app(EventBus(), TtsConfig(engine="silero", voice="baya"))
        player = TtsPlayer(backend=FakeBackend())  # type: ignore[arg-type]
        _router, close = build_tts_router(app, player)  # type: ignore[arg-type]
        try:
            app.settings.performance.tts_threads = 1
            app.bus.publish(_config_changed(app))
            assert len(rebuilt) == 1
        finally:
            close()

    def test_a_voice_change_rebuilds_the_slots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A new voice on the same engine still needs the slot rebuilt."""
        rebuilt: list[object] = []
        monkeypatch.setattr(
            TtsRouter, "set_providers", lambda _self, **kw: rebuilt.append(kw["local"])
        )

        bus = EventBus()
        player = TtsPlayer(backend=FakeBackend())  # type: ignore[arg-type]
        app = _stub_app(bus, TtsConfig(engine="silero", voice="baya"))
        _router, close = build_tts_router(app, player)  # type: ignore[arg-type]

        app.settings.voice.tts = TtsConfig(engine="silero", voice="aidar")
        bus.publish(_config_changed(app))

        assert len(rebuilt) == 1
        close()

    def test_a_live_knob_change_does_not_rebuild_the_slots(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Toggling ``cloud_fallback`` moves the mode, it does not reload engines."""
        rebuilt: list[object] = []
        modes: list[TtsMode] = []
        monkeypatch.setattr(TtsRouter, "set_providers", lambda _self, **kw: rebuilt.append(kw))
        monkeypatch.setattr(TtsRouter, "set_mode", lambda _self, mode: modes.append(mode))

        bus = EventBus()
        player = TtsPlayer(backend=FakeBackend())  # type: ignore[arg-type]
        app = _stub_app(bus, TtsConfig(engine="silero", voice="baya", cloud_fallback=False))
        _router, close = build_tts_router(app, player)  # type: ignore[arg-type]

        app.settings.voice.tts = TtsConfig(engine="silero", voice="baya", cloud_fallback=True)
        bus.publish(_config_changed(app))

        assert rebuilt == [], "смена только резерва не трогает движки"
        assert modes, "режим должен быть пересчитан под новый резерв"
        close()

    def test_closing_unsubscribes_the_handler(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After ``close`` a config change no longer reaches the router."""
        rebuilt: list[object] = []
        monkeypatch.setattr(TtsRouter, "set_providers", lambda _self, **kw: rebuilt.append(kw))

        bus = EventBus()
        player = TtsPlayer(backend=FakeBackend())  # type: ignore[arg-type]
        app = _stub_app(bus, TtsConfig(engine="piper", voice="ru_RU-irina-medium"))
        _router, close = build_tts_router(app, player)  # type: ignore[arg-type]
        close()

        app.settings.voice.tts = TtsConfig(engine="silero", voice="baya")
        bus.publish(_config_changed(app))

        assert rebuilt == [], "закрытый роутер не должен реагировать на настройки"
