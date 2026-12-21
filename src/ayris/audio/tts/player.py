"""The thing that actually makes sound: a queue, a thread and one device.

Synthesis produces :class:`~ayris.audio.tts.base.AudioChunk` objects; something
has to hand them to PortAudio in order, at the right rate, and stop instantly
when the user says «Айрис, стоп». That is all this module does. It knows nothing
about engines, models or text - it takes PCM and a request identifier.

**Why threads and not the event loop.** ``stream.write`` blocks until the driver
has room, by design: that is what paces playback without a timer. Doing it on the
Qt thread would freeze the overlay for the length of every phrase, and doing it
in a PortAudio callback would mean allocating in a real-time context. So the
player owns the writer and prefetches one next chunk on a synthesis thread.
Every public method just moves an item between queues - :meth:`TtsPlayer.speak`
returns in microseconds.

**Priority is two queues, not a sorted one.** A system message («Не расслышала»)
must not wait behind a three-paragraph answer, but two answers must keep their
order. Two deques with the urgent one drained first give exactly that, and
neither needs a comparison key that would have to break ties by arrival time.

**Cancellation is a flag plus an abort.** Setting the flag stops the writer
between blocks; :meth:`OutputStream.stop` maps to PortAudio's ``abort``, which
throws away what the driver has already buffered. Both are needed: without the
flag the writer would push the rest of the phrase, without the abort the user
would hear up to a bufferful after the assistant was told to be quiet. Phrases
are written in small blocks so the check happens often enough to feel immediate.

**Rate changes reopen the stream.** Piper is 22.05 kHz, Silero 48 kHz, XTTS
24 kHz, and a device that took one may refuse another. The player opens at the
first chunk's rate and resamples anything that disagrees, reopening only when the
device itself will not take it - a switch costs tens of milliseconds and a
resample costs a fraction of one.

**A vanished device is not a crash.** Unplugging headphones mid-sentence raises
from ``write``; the player closes the stream, reopens on the current default and
carries on with the next phrase. Losing a sentence is bad. Taking the assistant
down with it is worse.

Everything here talks to PortAudio through :class:`PlaybackBackend` from
:mod:`ayris.audio.devices`, so the tests drive a fake device and never open one.
"""

from __future__ import annotations

import contextlib
import threading
import time
from array import array
from collections import deque
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final

from ayris.audio.capture import Resampler, apply_gain
from ayris.audio.devices import (
    AudioDevice,
    PlaybackRequest,
    SoundDeviceBackend,
    register_portaudio_owner,
    resolve_playback_device,
)
from ayris.audio.render_reference import RenderPacket, RenderSink, RenderTap, silent_source
from ayris.audio.tts.base import SAMPLE_WIDTH, AudioChunk
from ayris.core.errors import AudioError
from ayris.core.request_scope import (
    RequestLifetime,
    RequestScope,
    bind_lifetime,
    current_lifetime,
    current_scope,
)
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from ayris.audio.devices import OutputStream, PlaybackBackend
    from ayris.core.pipeline_trace import PipelineTrace

__all__ = [
    "BLOCK_MS",
    "PlaybackReason",
    "PlayerStats",
    "SpeechRequest",
    "TtsPlayer",
]

_log = get_logger(__name__)

#: Audio handed to the driver in one write. 20 ms is the granularity of a stop:
#: shorter would mean more syscalls for a latency nobody can hear, longer would
#: leave an audible tail after «стоп».
BLOCK_MS: Final = 20

#: How long :meth:`TtsPlayer.stop` waits for the writer thread to notice.
_JOIN_TIMEOUT_S: Final = 2.0

#: Idle poll interval of the writer thread. It normally blocks on the queue
#: condition and wakes immediately on a new phrase; this only bounds the delay
#: when a spurious wakeup races a shutdown.
_IDLE_WAIT_S: Final = 0.2

#: Device rates tried, in order, when the native rate of the audio is refused.
#: 48 kHz first because every modern device takes it.
_FALLBACK_RATES: Final = (48000, 44100, 24000, 22050, 16000)


class PlaybackReason:
    """Why a phrase stopped, mirroring :attr:`TtsFinished.reason`.

    A plain namespace rather than an enum: the same strings cross the worker pipe
    and end up in :class:`ayris.core.events.TtsFinished`, and converting back and
    forth would only add a place to get it wrong.
    """

    COMPLETED: Final = "completed"
    CANCELLED: Final = "cancelled"
    ERROR: Final = "error"


class _PrefetchedChunks:
    """Одно следующее предложение синтезируется параллельно текущему выводу.

    Источник закрывает только его поток. Отмена освобождает writer, даже
    когда облачный или локальный синтез ещё не вернулся; поздний PCM удаляется.
    """

    def __init__(self, source: Iterable[AudioChunk], cancelled: Callable[[], bool]) -> None:
        self._source = source
        self._cancelled = cancelled
        self._condition = threading.Condition()
        self._ready: AudioChunk | None = None
        self._requested = True
        self._closed = False
        self._finished = False
        self._error: Exception | None = None
        context = copy_context()
        self._thread = threading.Thread(
            target=context.run, args=(self._produce,), name="ayris-tts-synthesis", daemon=True
        )
        self._thread.start()

    def __iter__(self) -> _PrefetchedChunks:
        return self

    def __next__(self) -> AudioChunk:
        with self._condition:
            if self._ready is None:
                self._requested = True
                self._condition.notify_all()
            while self._ready is None and not self._finished and not self._closed:
                if self._cancelled():
                    self._closed = True
                    self._condition.notify_all()
                    break
                self._condition.wait(BLOCK_MS / 1000)
            if self._closed or self._cancelled():
                raise StopIteration
            if self._ready is not None:
                chunk, self._ready = self._ready, None
                return chunk
            if self._error is not None:
                raise self._error
            raise StopIteration

    def prefetch(self) -> None:
        """Первое TtsStarted уже опубликовано до смены движка следующего чанка."""
        with self._condition:
            self._requested = True
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._ready = None
            self._condition.notify_all()
        # Обычный generator закрывается до Finished; заблокированный synth
        # не удерживает writer и не возвращает свои samples в следующую речь.
        self._thread.join(timeout=0.05)

    def _produce(self) -> None:
        iterator = None
        try:
            iterator = iter(self._source)
            while True:
                with self._condition:
                    while (not self._requested or self._ready is not None) and not self._closed:
                        self._condition.wait()
                    if self._closed or self._cancelled():
                        return
                    self._requested = False
                chunk = next(iterator)
                with self._condition:
                    if self._closed or self._cancelled():
                        return
                    self._ready = chunk
                    self._condition.notify_all()
        except StopIteration:
            pass
        except Exception as exc:
            with self._condition:
                self._error = exc
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    _log.exception("tts: не удалось закрыть источник аудио")
            with self._condition:
                self._finished = True
                self._condition.notify_all()


@dataclass(slots=True)
class SpeechRequest:
    """One thing to say, and everything needed to say it.

    Attributes:
        text: What is being spoken, carried for the events and the log only -
            the player never synthesizes.
        chunks: Audio, or an iterator producing it sentence by sentence. An
            iterator is the streaming path: the player plays chunk one while the
            engine is still working on chunk two, which is what keeps the first
            sound under the deadline.
        request_id: Correlates this phrase with the transcript and the reply that
            produced it.
        engine: Name of the engine, for :class:`~ayris.core.events.TtsStarted`.
        priority: Urgent phrases jump the queue but never interrupt what is
            already sounding - cutting a sentence in half to say «Готово» would
            read as a glitch.
        duration_estimate_ms: Known length when the audio is already complete,
            ``0`` while it is still streaming.
    """

    text: str = ""
    chunks: Iterable[AudioChunk] = ()
    request_id: str = ""
    engine: str = ""
    priority: bool = False
    duration_estimate_ms: int = 0
    gain: float | None = None
    mix: bool = False
    defer_while_speaking: bool = False
    duck_gain: float = 1.0
    on_finished: Callable[[str], None] | None = None
    trace: PipelineTrace | None = None
    audio_submitted: bool = False
    playback_marked: bool = False
    scope: RequestScope = field(default_factory=current_scope)
    lifetime: RequestLifetime | None = field(default_factory=current_lifetime, repr=False)
    remove_cancel: Callable[[], None] | None = field(default=None, repr=False)
    #: Тексты завершённых синтезом предложений; границы добавляет источник PCM.
    synthesized_fragments: list[str] = field(default_factory=list, repr=False)
    fragment_boundaries: bool = False
    synthesis_incomplete: bool = False
    #: Только полностью доигранные фрагменты; write не подтверждает playback.
    spoken_fragments: tuple[str, ...] = ()
    playback_tail_unknown: bool = False
    playback_discontinuous: bool = False
    playback_has_signal: bool = False


@dataclass(frozen=True, slots=True)
class PlayerStats:
    """Snapshot for DevTools and the tests.

    Attributes:
        queued: Phrases waiting, both queues together.
        speaking: Whether something is sounding right now.
        played: Phrases finished normally since start.
        cancelled: Phrases stopped by :meth:`TtsPlayer.cancel`.
        failed: Phrases dropped because the device or the engine failed.
        device_id: Identifier of the open device, empty when closed.
        sample_rate: Rate the device is open at, ``0`` when closed.
        underruns: Times the stream had to be reopened after a device error.
    """

    queued: int = 0
    speaking: bool = False
    played: int = 0
    cancelled: int = 0
    failed: int = 0
    device_id: str = ""
    sample_rate: int = 0
    underruns: int = 0


@dataclass(slots=True)
class _Stream:
    """The open device, with the conversion the current audio needs."""

    stream: OutputStream
    device_id: str
    sample_rate: int
    channels: int
    source_rate: int = 0
    tap: RenderTap | None = None
    device_spec: str = ""
    raw: bool = False
    converters: tuple[Resampler, ...] = ()

    def convert(self, chunk: AudioChunk) -> bytes:
        """Непрерывная конвертация по каналам; mono нельзя выдать за stereo."""
        if chunk.channels not in (1, 2) or self.channels not in (1, 2):
            raise AudioError("unsupported output channel count")
        if chunk.sample_rate == self.sample_rate and chunk.channels == self.channels:
            self.converters = ()
            self.source_rate = chunk.sample_rate
            return chunk.pcm
        if self.source_rate != chunk.sample_rate or len(self.converters) != chunk.channels:
            self.converters = tuple(
                Resampler(chunk.sample_rate, self.sample_rate) for _ in range(chunk.channels)
            )
            self.source_rate = chunk.sample_rate
        samples = array("h")
        samples.frombytes(chunk.pcm)
        planes: list[array[int]] = []
        for channel, converter in enumerate(self.converters):
            plane = array("h")
            plane.frombytes(converter.process(samples[channel :: chunk.channels].tobytes()))
            planes.append(plane)
        if self.channels == 1:
            return array(
                "h", (sum(frame) // len(frame) for frame in zip(*planes, strict=True))
            ).tobytes()
        if len(planes) == 1:
            planes.append(planes[0])
        return array(
            "h", (sample for frame in zip(*planes, strict=True) for sample in frame)
        ).tobytes()

    def convert_blocks(self, chunk: AudioChunk) -> Iterator[bytes]:
        """Конвертация короткими порциями между writes, с общей фазой resampler.

        RAW-наушники требуют 48 кГц stereo. Конвертация целого предложения
        перед первым write опустошает аппаратную очередь на каждом стыке.
        """
        source_block = _block_bytes(chunk.sample_rate, chunk.channels)
        target_block = _block_bytes(self.sample_rate, self.channels)
        for offset in range(0, len(chunk.pcm), source_block):
            pcm = self.convert(
                AudioChunk(
                    chunk.pcm[offset : offset + source_block], chunk.sample_rate, chunk.channels
                )
            )
            for position in range(0, len(pcm), target_block):
                yield pcm[position : position + target_block]


@dataclass(slots=True)
class _MixVoice:
    """One materialised sound currently mixed into the output stream."""

    request: SpeechRequest
    pcm: bytes
    offset: int = 0


def _ignore_started(_request: SpeechRequest, _duration_ms: int) -> None:
    """Default :attr:`TtsPlayer` start callback."""


def _ignore_finished(_request: SpeechRequest, _reason: str) -> None:
    """Default :attr:`TtsPlayer` finish callback."""


class TtsPlayer:
    """Plays synthesized speech in order, and stops on demand.

    Args:
        backend: Where playback streams come from. Defaults to PortAudio through
            :class:`~ayris.audio.devices.SoundDeviceBackend`; the tests pass a
            fake, which is the only reason this module has no import of
            ``sounddevice`` in it.
        device: Identifier or name from the settings. Empty means the system
            default.
        volume: 0.0-1.0, applied to the samples. Not the system mixer: changing
            that would follow the user into their next application.
        on_started: Called on the writer thread when a phrase starts sounding,
            with the estimated duration in milliseconds. The caller publishes
            :class:`~ayris.core.events.TtsStarted` from it.
        on_finished: Called when a phrase stops, with a
            :class:`PlaybackReason` value.

    The callbacks run on the writer thread, so they must not touch Qt widgets
    directly - publishing on the event bus, which is thread-safe by design, is
    what they are for.
    """

    __slots__ = (
        "__weakref__",
        "_backend",
        "_cancel",
        "_cancelled_mix",
        "_condition",
        "_current",
        "_device_spec",
        "_mix_voices",
        "_mix_write_marks",
        "_mixed",
        "_normal",
        "_on_finished",
        "_on_output",
        "_on_render_epoch",
        "_on_started",
        "_output_active",
        "_raw",
        "_reference_failed",
        "_reference_sink",
        "_render_epoch",
        "_rescan_active",
        "_running",
        "_stats",
        "_stream",
        "_stream_busy",
        "_thread",
        "_unregister_rescan",
        "_urgent",
        "_volume",
    )

    def __init__(
        self,
        backend: PlaybackBackend | None = None,
        *,
        device: str = "",
        raw: bool = False,
        volume: float = 0.8,
        on_started: Callable[[SpeechRequest, int], None] = _ignore_started,
        on_finished: Callable[[SpeechRequest, str], None] = _ignore_finished,
    ) -> None:
        self._backend = backend if backend is not None else _default_backend()
        self._device_spec = device
        self._raw = raw
        self._volume = _clamp_volume(volume)
        self._on_started = on_started
        self._on_finished = on_finished
        self._on_output: Callable[[bool], None] | None = None
        self._on_render_epoch: Callable[[int], None] | None = None
        self._render_epoch = 0
        self._output_active = False
        self._reference_sink: RenderSink | None = None
        self._reference_failed = False
        self._condition = threading.Condition()
        self._normal: deque[SpeechRequest] = deque()
        self._urgent: deque[SpeechRequest] = deque()
        self._mixed: deque[SpeechRequest] = deque()
        self._mix_voices: list[_MixVoice] = []
        self._mix_write_marks: list[tuple[SpeechRequest, bool]] = []
        self._cancelled_mix: set[str] = set()
        self._current: SpeechRequest | None = None
        self._cancel = threading.Event()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stream: _Stream | None = None
        self._stream_busy = False
        self._rescan_active = False
        self._unregister_rescan: Callable[[], None] | None = None
        self._stats = _Counters()

    # ------------------------------------------------------------- properties

    @property
    def volume(self) -> float:
        """Current gain, 0.0-1.0."""
        return self._volume

    @property
    def speaking(self) -> bool:
        """Whether a phrase is sounding right now."""
        with self._condition:
            return self._current is not None

    @property
    def queued(self) -> int:
        """Phrases waiting to be spoken."""
        with self._condition:
            return len(self._normal) + len(self._urgent) + len(self._mixed)

    @property
    def running(self) -> bool:
        """Whether the writer thread is alive."""
        return self._running

    # ---------------------------------------------------------------- control

    def start(self) -> None:
        """Start the writer thread. Idempotent.

        The device is not opened here: opening it at the first phrase means an
        assistant that is not speaking holds nothing, which matters on machines
        where an exclusive-mode application would otherwise be locked out.
        """
        with self._condition:
            if self._running:
                return
            self._running = True
            self._cancel.clear()
            if isinstance(self._backend, SoundDeviceBackend) and self._unregister_rescan is None:
                self._unregister_rescan = register_portaudio_owner(self, self._suspend_for_rescan)
            self._thread = threading.Thread(target=self._run, name="ayris-tts-player", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop speaking, drop the queue and release the device.

        Safe to call from any thread and safe to call twice. Blocks briefly for
        the writer to unwind - up to :data:`_JOIN_TIMEOUT_S`, after which the
        thread is left to die on its own rather than hanging shutdown.
        """
        with self._condition:
            unregister = self._unregister_rescan
            self._unregister_rescan = None
            if not self._running:
                return
            self._running = False
            self._clear_locked()
            self._condition.notify_all()
        if unregister is not None:
            unregister()
        self._cancel.set()
        self._abort_stream()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_JOIN_TIMEOUT_S)
            if thread.is_alive():
                _log.warning("tts player thread did not stop in %.1f s", _JOIN_TIMEOUT_S)
        self._thread = None
        self._close_stream()

    @contextlib.contextmanager
    def _suspend_for_rescan(self) -> Iterator[bool]:
        """Close any idle output stream and block stream opens while PortAudio rescans."""
        deadline = time.monotonic() + 1.5
        acquired = False
        with self._condition:
            while self._stream_busy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            if not self._stream_busy:
                self._rescan_active = True
                acquired = True
        if not acquired:
            yield False
            return
        try:
            self._close_stream()
            yield True
        finally:
            with self._condition:
                self._rescan_active = False
                self._condition.notify_all()

    def speak(self, request: SpeechRequest) -> None:
        """Queue a phrase.

        Returns immediately: the audio is written on the player's own thread.
        Starts the player if it is not running, so a caller that only ever says
        one thing does not have to remember to.
        """
        if not self._running:
            self.start()
        if request.trace is not None:
            request.trace.mark("tts_enqueued", link_id=request.request_id)
        with self._condition:
            if request.lifetime is not None and request.lifetime.cancelled:
                self._stats.cancelled += 1
                self._report_dropped(request)
                return
            if request.mix:
                queue = self._mixed
            else:
                queue = self._urgent if request.priority else self._normal
            queue.append(request)
            self._condition.notify_all()
        if request.lifetime is not None:
            remove = request.lifetime.on_cancel(lambda: self.cancel(request.request_id))
            with self._condition:
                if (
                    self._current is request
                    or any(voice.request is request for voice in self._mix_voices)
                    or any(
                        request is queued
                        for queue in (self._normal, self._urgent, self._mixed)
                        for queued in queue
                    )
                ):
                    request.remove_cancel = remove
                else:
                    remove()

    def cancel(self, request_id: str = "") -> bool:
        """Stop speaking now and forget what was queued.

        What :class:`~ayris.core.events.CancelRequested` maps to. The current
        phrase is aborted mid-word - PortAudio's ``abort`` discards its buffer,
        so nothing plays out after this returns.

        Args:
            request_id: Cancel only if this is the phrase being spoken. Empty
                cancels whatever is sounding. Used by a caller that wants to
                interrupt *its own* answer without silencing a later one that
                has already replaced it.

        Returns:
            Whether anything was actually stopped or dropped.
        """
        with self._condition:
            current = self._current
            if (
                request_id
                and current is not None
                and current.mix
                and current.request_id == request_id
            ):
                self._cancel.set()
                return True
            if request_id and any(
                voice.request.request_id == request_id for voice in self._mix_voices
            ):
                self._cancelled_mix.add(request_id)
                return True
            if request_id and (current is None or current.request_id != request_id):
                dropped = self._drop_locked(request_id)
                return dropped > 0
            pending = len(self._normal) + len(self._urgent) + len(self._mixed)
            if request_id:
                pending = self._drop_locked(request_id)
            else:
                self._clear_locked()
            speaking = current is not None
            if speaking:
                # Не дать _next_request переключить A на B между выбором
                # адресата и остановкой общего устройства вывода.
                self._cancel.set()
                self._abort_stream()
            return speaking or pending > 0

    def cancel_scope(self, scope: RequestScope) -> bool:
        """Очистить только озвучки одной реплики, включая её очереди."""
        with self._condition:
            requests = [*self._normal, *self._urgent, *self._mixed]
            if self._current is not None:
                requests.append(self._current)
            requests.extend(voice.request for voice in self._mix_voices)
            ids = {request.request_id for request in requests if request.scope == scope}
        stopped = False
        for request_id in ids:
            stopped = self.cancel(request_id) or stopped
        return stopped

    def set_volume(self, volume: float) -> None:
        """Change the gain. Takes effect from the next block, not the next phrase."""
        self._volume = _clamp_volume(volume)

    def set_device(self, device: str) -> None:
        """Point at another output device.

        The writer reopens the stream before the next source chunk. Already
        queued device samples are discarded and their playback is not confirmed.
        """
        if device == self._device_spec:
            return
        self._device_spec = device
        with self._condition:
            stream = self._stream
        if stream is not None:
            _log.info("tts: устройство вывода изменено на %r", device or "по умолчанию")

    def set_raw_output(self, raw: bool) -> None:
        """Применить RAW при следующем открытии потока, вне GUI callback."""
        self._raw = raw

    def set_observers(
        self,
        *,
        on_started: Callable[[SpeechRequest, int], None] | None = None,
        on_finished: Callable[[SpeechRequest, str], None] | None = None,
    ) -> None:
        """Replace the start/finish callbacks after construction.

        Exists because the bus bridge is built around the player rather than
        before it - see :mod:`ayris.audio.tts.service`. Passing ``None`` leaves
        that callback alone; there is no way to unset one, because a player whose
        events go nowhere is a bug rather than a configuration.
        """
        if on_started is not None:
            self._on_started = on_started
        if on_finished is not None:
            self._on_finished = on_finished

    def set_output_observer(self, observer: Callable[[bool], None] | None) -> None:
        """Observe all sound synchronously, before the first device write.

        Unlike phrase events, this also covers mixed sounds and their tails.
        The observer may wait for the capture worker to discard its input.
        """
        self._on_output = observer
        if observer is not None:
            observer(self._output_active)

    def set_render_sink(self, sink: RenderSink | None) -> None:
        """Эталон AEC после gain/mix; отдельный контракт от TTS input gate."""
        with self._condition:
            self._reference_sink = sink
            if self._stream is not None and self._stream.tap is not None:
                self._stream.tap.set_sink(self._render)
            else:
                silent_source("tts", self._render)

    def set_render_epoch_observer(self, observer: Callable[[int], None] | None) -> None:
        """Независимый ACK активности до write, даже при отказе PCM transport."""
        self._on_render_epoch = observer
        self._render_epoch = 0

    def _render(self, packet: RenderPacket) -> None:
        if self._reference_failed:
            packet = replace(packet, pcm=b"", duration=0.0, reason="output_error")
        sink = self._reference_sink
        if sink is not None:
            sink(packet)

    def _write_output(self, stream: _Stream, pcm: bytes) -> bool:
        tap = stream.tap
        ticket = tap.begin() if tap is not None else None
        if ticket is not None and ticket.epoch != self._render_epoch:
            if self._on_render_epoch is not None:
                self._on_render_epoch(ticket.epoch)
            self._render_epoch = ticket.epoch
        underflow = stream.stream.write(pcm)
        if tap is not None and ticket is not None:
            tap.commit(ticket, pcm, stream.stream, underflow=bool(underflow))
        return bool(underflow)

    def _output(self, active: bool) -> None:
        if active == self._output_active:
            return
        self._output_active = active
        observer = self._on_output
        if observer is not None:
            if active:
                # The microphone must discard its buffered audio before output.
                # A failed acknowledgement ends this request without a write.
                observer(active)
            else:
                try:
                    observer(active)
                except Exception:
                    _log.exception("tts: не удалось открыть микрофон после озвучки")

    def stats(self) -> PlayerStats:
        """Snapshot for DevTools and the tests."""
        with self._condition:
            stream = self._stream
            return PlayerStats(
                queued=len(self._normal) + len(self._urgent) + len(self._mixed),
                speaking=self._current is not None,
                played=self._stats.played,
                cancelled=self._stats.cancelled,
                failed=self._stats.failed,
                device_id=stream.device_id if stream is not None else "",
                sample_rate=stream.sample_rate if stream is not None else 0,
                underruns=self._stats.underruns,
            )

    # ----------------------------------------------------------- writer thread

    def _run(self) -> None:
        """Take phrases off the queues and write them, until stopped."""
        try:
            while True:
                request = self._next_request()
                if request is None:
                    break
                with self._condition:
                    while self._rescan_active:
                        self._condition.wait()
                    self._stream_busy = True
                try:
                    if request.trace is None:
                        with bind_lifetime(request.lifetime):
                            reason = self._play(request)
                    else:
                        with request.trace.bound(), bind_lifetime(request.lifetime):
                            reason = self._play(request)
                    if reason == PlaybackReason.ERROR:
                        self._abort_stream()
                    self._finish(request, reason)
                    self._drain_mix_voices()
                    if not self._mix_voices:
                        stream = self._stream
                        if stream is not None and stream.tap is not None:
                            stream.tap.idle()
                        self._output(False)
                finally:
                    with self._condition:
                        self._stream_busy = False
                        self._condition.notify_all()
        finally:
            self._close_stream()
            self._output(False)

    def _next_request(self) -> SpeechRequest | None:
        """Block until there is something to say, or the player stops.

        Returns:
            The next phrase, or ``None`` when :meth:`stop` was called. Urgent
            first, then in arrival order.
        """
        with self._condition:
            while self._running and not self._urgent and not self._normal and not self._mixed:
                self._condition.wait(_IDLE_WAIT_S)
            if not self._running:
                self._current = None
                return None
            queue = self._urgent if self._urgent else self._normal if self._normal else self._mixed
            request = queue.popleft()
            self._current = request
            self._cancel.clear()
            return request

    def _play(self, request: SpeechRequest) -> str:
        """Write one phrase to the device.

        The iterator is consumed lazily, so a streaming request has its next
        sentence synthesized while this one sounds. Failure of the source ends
        the phrase as an error and discards the device buffer. The audio already
        submitted remains an unknown tail, not confirmed spoken text.

        Returns:
            A :class:`PlaybackReason` value.
        """
        started = False
        iterator = None
        if request.trace is not None:
            request.trace.mark("tts_dequeued", link_id=request.request_id)
        try:
            if self._cancel.is_set() or (
                request.lifetime is not None and request.lifetime.cancelled
            ):
                return PlaybackReason.CANCELLED
            iterator = _PrefetchedChunks(
                request.chunks,
                lambda: self._cancel.is_set()
                or (request.lifetime is not None and request.lifetime.cancelled),
            )
            for chunk in iterator:
                if self._cancel.is_set():
                    return PlaybackReason.CANCELLED
                if chunk.empty:
                    continue
                if not started:
                    started = True
                    if request.trace is not None:
                        request.trace.mark("first_pcm", link_id=request.request_id)
                    self._announce(request, chunk)
                if not self._write_chunk(chunk, request, prefetch=iterator.prefetch):
                    return PlaybackReason.CANCELLED
        except AudioError as exc:
            _log.warning("tts: воспроизведение прервано: %s", exc)
            return PlaybackReason.ERROR
        except Exception:
            _log.exception("tts: источник аудио отказал")
            return PlaybackReason.ERROR
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    _log.exception("tts: не удалось закрыть источник аудио")
        if self._cancel.is_set():
            return PlaybackReason.CANCELLED
        if not started:
            # Nothing speakable: an empty answer or a text of only punctuation.
            self._announce(request, None)
            request.playback_tail_unknown = request.synthesis_incomplete
        elif not request.mix:
            try:
                reason = self._drain_request(request)
            except AudioError as exc:
                _log.warning("tts: не удалось возобновить вывод: %s", exc)
                return PlaybackReason.ERROR
            if reason != PlaybackReason.COMPLETED:
                return reason
        return PlaybackReason.COMPLETED

    def _drain_request(self, request: SpeechRequest) -> str:
        """Подтвердить целые фрагменты после drain, без пауз между предложениями.

        RenderTap хранит оценку DAC clock для AEC. Она не доказывает, что
        буфер действительно доиграл: прерванный хвост остаётся неизвестным.
        Старый backend без drain сохраняет эту неизвестность и при completed.
        """
        stream = self._stream
        if stream is None:
            return PlaybackReason.ERROR
        drain = getattr(stream.stream, "drain", None)
        if not callable(drain):
            return PlaybackReason.COMPLETED
        try:
            drained = drain() is True
        except Exception:
            _log.exception("tts: не удалось подтвердить конец воспроизведения")
            drained = False
        if drained and not request.playback_has_signal:
            request.playback_tail_unknown = request.synthesis_incomplete
        elif drained and not request.playback_discontinuous:
            fragments = (
                tuple(request.synthesized_fragments)
                if request.fragment_boundaries
                else (request.text,) if request.text else ()
            )
            request.spoken_fragments = fragments
            request.playback_tail_unknown = request.synthesis_incomplete
        # Успешный drain подтверждает вывод даже при отмене сразу после него.
        # Сам backend обязан отличать завершённый drain от прерванного abort.
        if self._cancel.is_set():
            return PlaybackReason.CANCELLED
        if not drained:
            return PlaybackReason.ERROR
        if stream.tap is not None:
            stream.tap.idle()
        # stop/drain оставляет устройство открытым; начать следующую реплику
        # можно тем же stream, без повторной инициализации PortAudio.
        with self._condition:
            if self._cancel.is_set():
                return PlaybackReason.CANCELLED
            stream.stream.start()
        return PlaybackReason.COMPLETED

    def _announce(self, request: SpeechRequest, first: AudioChunk | None) -> None:
        """Report that sound is starting, once per phrase."""
        if first is not None:
            self._output(True)
        # Mix requests use their private completion callback; they must not
        # publish a public TtsStarted with no matching TtsFinished.
        if request.mix:
            return
        duration = request.duration_estimate_ms
        if duration <= 0 and first is not None:
            duration = int(first.duration_ms)
        try:
            self._on_started(request, max(0, duration))
        except Exception:
            # A failing observer must not silence the assistant.
            _log.exception("tts: обработчик начала озвучки упал")

    def _finish(self, request: SpeechRequest, reason: str) -> None:
        """Clear the current phrase and report how it ended."""
        self._mark_playback_finished(request, reason)
        with self._condition:
            self._current = None
            if request.mix:
                pass
            elif reason == PlaybackReason.COMPLETED:
                self._stats.played += 1
            elif reason == PlaybackReason.CANCELLED:
                self._stats.cancelled += 1
            else:
                self._stats.failed += 1
        self._cancel.clear()
        self._notify_private_finish(request, reason)
        if request.mix:
            return
        try:
            self._on_finished(request, reason)
        except Exception:
            _log.exception("tts: обработчик конца озвучки упал")

    def _write_chunk(
        self,
        chunk: AudioChunk,
        request: SpeechRequest,
        *,
        prefetch: Callable[[], None] | None = None,
    ) -> bool:
        """Write one sentence, in blocks, checking for cancel between them.

        Returns:
            ``False`` when the phrase was cancelled part-way. A device that
            vanished is retried once on the current default; if that fails too
            the :class:`~ayris.core.errors.AudioError` propagates and the phrase
            ends as an error.

        Raises:
            AudioError: The device could not be opened at all.
        """
        previous = self._stream
        stream = self._ensure_stream(chunk)
        if request.audio_submitted and stream is not previous:
            # Drain нового устройства не подтверждает буфер прежнего потока.
            request.playback_discontinuous = True
        if prefetch is not None:
            prefetch()
        for piece in stream.convert_blocks(chunk):
            if self._cancel.is_set():
                return False
            gain = self._volume if request.gain is None else _clamp_volume(request.gain)
            speech_pcm = _with_volume(piece, gain)
            if any(piece) and not any(speech_pcm):
                request.playback_discontinuous = True
            if any(speech_pcm):
                request.playback_has_signal = True
                request.playback_tail_unknown = True
            mixed = self._mix_piece(speech_pcm, stream, speech=not request.mix)
            try:
                if self._write_output(stream, mixed):
                    request.playback_discontinuous = True
            except AudioError as exc:
                if self._cancel.is_set():
                    # Writing into a stream that cancel() just aborted. Expected.
                    self._fail_mix_write(PlaybackReason.CANCELLED)
                    return False
                _log.warning("tts: устройство вывода потеряно: %s", exc)
                self._stats.underruns += 1
                request.playback_discontinuous = True
                geometry = (stream.sample_rate, stream.channels)
                self._close_stream()
                # One retry: an unplugged headset usually means the audio should
                # continue on the built-in speakers, and the user would rather
                # hear the rest of the answer there than lose it.
                try:
                    stream = self._ensure_stream(chunk)
                    if (stream.sample_rate, stream.channels) != geometry:
                        raise AudioError(
                            "output format changed during playback",
                            user_message="Устройство вывода изменилось. Повторите озвучку.",
                        )
                    if self._write_output(stream, mixed):
                        request.playback_discontinuous = True
                except AudioError:
                    self._fail_mix_write(PlaybackReason.ERROR)
                    raise
            self._mark_mix_write()
            if not request.audio_submitted:
                request.audio_submitted = True
                if request.trace is not None:
                    request.trace.mark("first_audio_submitted", link_id=request.request_id)
        return True

    def _mix_piece(self, base: bytes, stream: _Stream, *, speech: bool) -> bytes:
        """Add all eligible macro sounds to one device block."""
        self._mix_write_marks.clear()
        self._activate_mix_voices(stream, allow_deferred=not speech)
        if not self._mix_voices:
            return base
        mixed = array("h")
        mixed.frombytes(base)
        finished: list[_MixVoice] = []
        for voice in self._mix_voices:
            request = voice.request
            if request.request_id in self._cancelled_mix:
                finished.append(voice)
                self._notify_private_finish(request, PlaybackReason.CANCELLED)
                continue
            end = min(len(voice.pcm), voice.offset + len(base))
            part = voice.pcm[voice.offset : end]
            voice.offset = end
            self._mix_write_marks.append((request, voice.offset >= len(voice.pcm)))
            gain = _clamp_volume(request.gain if request.gain is not None else 1.0)
            if speech:
                gain *= max(0.0, request.duck_gain)
            samples = array("h")
            samples.frombytes(_with_volume(part, gain))
            for index, sample in enumerate(samples):
                mixed[index] = max(-32768, min(32767, mixed[index] + sample))
            if voice.offset >= len(voice.pcm):
                finished.append(voice)
                self._notify_private_finish(request, PlaybackReason.COMPLETED, mark=False)
        for voice in finished:
            self._mix_voices.remove(voice)
            self._cancelled_mix.discard(voice.request.request_id)
        return mixed.tobytes()

    def _mark_mix_write(self) -> None:
        """Отметки относятся к успешной записи блока, а не к подготовке микса."""
        for request, finished in self._mix_write_marks:
            if request.trace is None:
                continue
            if not request.audio_submitted:
                request.audio_submitted = True
                request.trace.mark("first_audio_submitted", link_id=request.request_id)
            if finished:
                self._mark_playback_finished(request, PlaybackReason.COMPLETED)
        self._mix_write_marks.clear()

    def _fail_mix_write(self, reason: str) -> None:
        for request, _finished in self._mix_write_marks:
            self._mark_playback_finished(request, reason)
        self._mix_write_marks.clear()

    def _activate_mix_voices(self, stream: _Stream, *, allow_deferred: bool) -> None:
        """Materialise queued mixable requests that may start in this block."""
        with self._condition:
            selected = [
                request
                for request in self._mixed
                if allow_deferred or not request.defer_while_speaking
            ]
            selected_ids = {id(request) for request in selected}
            self._mixed = deque(
                request for request in self._mixed if id(request) not in selected_ids
            )
        for request in selected:
            if request.trace is not None:
                request.trace.mark("tts_dequeued", link_id=request.request_id)
            try:
                trace_context = (
                    request.trace.bound() if request.trace is not None else contextlib.nullcontext()
                )
                with trace_context, bind_lifetime(request.lifetime):
                    if request.lifetime is not None and request.lifetime.cancelled:
                        self._notify_private_finish(request, PlaybackReason.CANCELLED)
                        continue
                    pcm = _materialise_for_stream(request, stream)
            except Exception:
                _log.exception("tts: не удалось подготовить звук для микширования")
                self._notify_private_finish(request, PlaybackReason.ERROR)
                continue
            if request.lifetime is not None and request.lifetime.cancelled:
                self._notify_private_finish(request, PlaybackReason.CANCELLED)
                continue
            if pcm:
                if request.trace is not None:
                    request.trace.mark("first_pcm", link_id=request.request_id)
                self._mix_voices.append(_MixVoice(request, pcm))
            else:
                self._notify_private_finish(request, PlaybackReason.COMPLETED)

    @staticmethod
    def _mark_playback_finished(request: SpeechRequest, reason: str) -> None:
        if request.trace is not None and not request.playback_marked:
            request.playback_marked = True
            request.trace.mark(
                "playback_finished",
                link_id=request.request_id,
                ok=reason == PlaybackReason.COMPLETED,
            )

    @staticmethod
    def _notify_private_finish(request: SpeechRequest, reason: str, *, mark: bool = True) -> None:
        if request.remove_cancel is not None:
            request.remove_cancel()
            request.remove_cancel = None
        if mark:
            TtsPlayer._mark_playback_finished(request, reason)
        if request.on_finished is None:
            return
        try:
            request.on_finished(reason)
        except Exception:
            _log.exception("tts: обработчик конца звука упал")

    def _drain_mix_voices(self) -> None:
        """Finish active sounds in silence, unless queued speech can carry them."""
        while self._mix_voices and self._running:
            with self._condition:
                if self._urgent or self._normal:
                    return
                stream = self._stream
            if stream is None:
                return
            silence = bytes(_block_bytes(stream.sample_rate, stream.channels))
            try:
                self._write_output(stream, self._mix_piece(silence, stream, speech=False))
                self._mark_mix_write()
            except AudioError:
                _log.exception("tts: вывод смешанного звука прерван")
                self._fail_mix_write(PlaybackReason.ERROR)
                for voice in self._mix_voices:
                    self._notify_private_finish(voice.request, PlaybackReason.ERROR)
                self._mix_voices.clear()
                return

    # ------------------------------------------------------------------ device

    def _ensure_stream(self, chunk: AudioChunk) -> _Stream:
        """Return an open stream that can take ``chunk``, opening one if needed.

        Raises:
            AudioError: No device could be opened.
        """
        with self._condition:
            stream = self._stream
        if (
            stream is not None
            and (stream.raw or stream.channels == chunk.channels)
            and stream.device_spec == self._device_spec
            and stream.raw == self._raw
            and stream.stream.active
            and (stream.tap is None or not stream.tap.closed)
        ):
            return stream
        if stream is not None:
            self._close_stream()
        opened = self._open_stream(chunk)
        with self._condition:
            self._stream = opened
        return opened

    def _open_stream(self, chunk: AudioChunk) -> _Stream:
        """Open the device, at the chunk's rate if it will take it.

        Falls back through :data:`_FALLBACK_RATES` and resamples, because a
        device refusing 22.05 kHz is common enough on Windows - shared-mode
        WASAPI usually wants 48 kHz - that failing there would make Piper
        unusable on ordinary hardware.

        Raises:
            AudioError: Every rate was refused, or the device is gone.
        """
        device_spec, raw = self._device_spec, self._raw
        # Release _stream_busy while resolving/rescanning (stream is already closed)
        # so a concurrent rescan from another playback owner cannot deadlock.
        with self._condition:
            was_busy = self._stream_busy
            self._stream_busy = False
            self._condition.notify_all()
        try:
            device, effective_raw = resolve_playback_device(
                self._backend,
                device_spec,
                fallback=not raw,
                raw=raw,
                owner=self,
            )
        finally:
            with self._condition:
                while self._rescan_active:
                    self._condition.wait()
                self._stream_busy = was_busy

        attempts: list[bool] = [True, False] if effective_raw else [False]
        errors: list[str] = []
        for attempt_raw in attempts:
            stream = self._try_open_output(
                chunk,
                device,
                device_spec=device_spec,
                config_raw=raw,
                attempt_raw=attempt_raw,
                errors=errors,
            )
            if stream is not None:
                if effective_raw and not attempt_raw:
                    _log.warning(
                        "tts: устройство %s отклонило WASAPI RAW, открыто в обычном режиме",
                        device.label,
                    )
                return stream
        raise AudioError(
            f"cannot open output device {device.id!r}: {'; '.join(errors)}",
            user_message=(
                f"Не удалось открыть устройство вывода «{device.label}». "
                "Выберите другое в настройках."
            ),
        )

    def _try_open_output(
        self,
        chunk: AudioChunk,
        device: AudioDevice,
        *,
        device_spec: str,
        config_raw: bool,
        attempt_raw: bool,
        errors: list[str],
    ) -> _Stream | None:
        channels = (
            max(1, min(2, device.channels))
            if attempt_raw
            else max(1, min(chunk.channels, max(1, device.channels)))
        )
        default_rate = int(device.default_sample_rate)
        if attempt_raw:
            rates: tuple[int, ...] = (default_rate,)
        else:
            candidates = list(_rate_candidates(chunk.sample_rate))
            if default_rate > 0 and default_rate not in candidates:
                candidates.append(default_rate)
            rates = tuple(candidates)
        for rate in rates:
            request = PlaybackRequest(
                device_index=device.index,
                sample_rate=rate,
                channels=channels,
                block_frames=max(1, rate * BLOCK_MS // 1000),
                raw=attempt_raw,
            )
            stream = None
            try:
                stream = self._backend.open_output_stream(request)
                stream.start()
            except AudioError as exc:
                if stream is not None:
                    stream.close()
                errors.append(f"{rate} Hz: {exc}")
                continue
            _log.info(
                "tts: вывод открыт на %s, %d Гц, %d кан.",
                device.label,
                stream.sample_rate,
                stream.channels,
            )
            return _Stream(
                stream=stream,
                device_id=device.id,
                sample_rate=stream.sample_rate,
                channels=stream.channels,
                device_spec=device_spec,
                raw=config_raw,
                tap=RenderTap(
                    "tts",
                    stream.sample_rate,
                    stream.channels,
                    self._render,
                    route_snapshot=getattr(stream, "route_snapshot", None) if attempt_raw else None,
                ),
            )
        return None

    def _abort_stream(self) -> None:
        """Throw away what the driver still holds, without closing the device."""
        with self._condition:
            stream = self._stream
        if stream is not None:
            if stream.tap is not None:
                stream.tap.begin_stop()
            try:
                stopped = stream.stream.stop() is not False
            except Exception:
                stopped = False
                _log.exception("tts: не удалось остановить устройство вывода")
            if stream.tap is not None:
                stream.tap.end(reason="output_abort" if stopped else "output_error")

    def _close_stream(self) -> None:
        """Release the device if one is open."""
        with self._condition:
            stream = self._stream
            self._stream = None
        if stream is not None:
            if stream.tap is not None:
                stream.tap.begin_stop()
            stopped = closed = False
            try:
                stopped = stream.stream.stop() is not False
            except Exception:
                _log.exception("tts: не удалось остановить устройство вывода")
            if stopped and stream.tap is not None:
                # Observer ещё открыт: terminal marker сохраняет реальный тракт.
                stream.tap.end(reason="output_abort")
            try:
                closed = stream.stream.close() is not False
            except Exception:
                _log.exception("tts: не удалось закрыть устройство вывода")
            if not stopped and not closed:
                # Старое устройство могло продолжить звучать. Новый stream или
                # observer не подтверждает тишину старого: bypass до перезапуска.
                self._reference_failed = True
            if stream.tap is not None:
                stream.tap.end(reason="output_abort" if stopped or closed else "output_error")

    # ------------------------------------------------------------------ queues

    def _clear_locked(self) -> None:
        """Drop every pending phrase. Caller holds the condition."""
        for request in (*self._urgent, *self._normal, *self._mixed):
            self._stats.cancelled += 1
            self._report_dropped(request)
        self._urgent.clear()
        self._normal.clear()
        self._mixed.clear()

    def _drop_locked(self, request_id: str) -> int:
        """Remove queued phrases with this identifier. Caller holds the condition."""
        removed = 0
        for queue in (self._urgent, self._normal, self._mixed):
            kept = [item for item in queue if item.request_id != request_id]
            removed += len(queue) - len(kept)
            for item in queue:
                if item.request_id == request_id:
                    self._report_dropped(item)
            queue.clear()
            queue.extend(kept)
        self._stats.cancelled += removed
        return removed

    def _report_dropped(self, request: SpeechRequest) -> None:
        """Tell the observer a queued phrase will never be spoken.

        Called with the condition held, so the callback must not call back into
        the player. It publishes an event, which is exactly that.
        """
        self._notify_private_finish(request, PlaybackReason.CANCELLED)
        if request.mix:
            return
        try:
            self._on_finished(request, PlaybackReason.CANCELLED)
        except Exception:
            _log.exception("tts: обработчик конца озвучки упал")


@dataclass(slots=True)
class _Counters:
    """Mutable counters behind :class:`PlayerStats`."""

    played: int = 0
    cancelled: int = 0
    failed: int = 0
    underruns: int = 0


# ------------------------------------------------------------------- helpers


def chunks_from(audio: AudioChunk) -> Iterator[AudioChunk]:
    """Wrap a finished chunk as a one-item stream.

    Sugar for the common case: a cached phrase is already whole, and
    :attr:`SpeechRequest.chunks` wants something iterable either way.
    """
    yield audio


def _materialise_for_stream(request: SpeechRequest, stream: _Stream) -> bytes:
    """Convert every chunk of a mixable request to the open stream format."""
    result = bytearray()
    converter = _Stream(stream.stream, stream.device_id, stream.sample_rate, stream.channels)
    for chunk in request.chunks:
        if request.lifetime is not None and request.lifetime.cancelled:
            return b""
        if chunk.empty:
            continue
        result.extend(converter.convert(chunk))
    return bytes(result)


def _rate_candidates(native: int) -> tuple[int, ...]:
    """Rates to try, native first and then the usual device rates."""
    seen = [native] if native > 0 else []
    seen.extend(rate for rate in _FALLBACK_RATES if rate != native)
    return tuple(seen)


def _block_bytes(sample_rate: int, channels: int) -> int:
    """Bytes in one :data:`BLOCK_MS` write."""
    frames = max(1, sample_rate * BLOCK_MS // 1000)
    return frames * channels * SAMPLE_WIDTH


def _with_volume(pcm: bytes, volume: float) -> bytes:
    """Scale samples, skipping the pass when the gain is 1.0.

    Reuses :func:`ayris.audio.capture.apply_gain`, which already clips and has
    tests, rather than a second scaling loop in this file. The limiter is off:
    speech from an engine is never near full scale, and a limiter's knee would
    audibly compress a loud sentence.
    """
    if volume >= 0.999:
        return pcm
    if volume <= 0.001:
        return bytes(len(pcm))
    return apply_gain(pcm, volume, limiter=False)


def _clamp_volume(volume: float) -> float:
    """Hold the gain in 0.0-1.0."""
    return min(max(volume, 0.0), 1.0)


def _default_backend() -> PlaybackBackend:
    """PortAudio, imported here so the tests can avoid it entirely."""
    from ayris.audio.devices import SoundDeviceBackend

    return SoundDeviceBackend()
