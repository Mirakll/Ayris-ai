"""The audio worker process: owns the microphone, publishes what it hears.

Capture lives in its own process for two reasons.  PortAudio's callback has a
hard deadline - a few milliseconds of GC pause in the GUI process would be
audible as a dropped block - and the process can be given a raised priority
without making the whole application aggressive about scheduling.  Section 12
of the specification asks for exactly that, and
:func:`~ayris.workers.base.apply_process_priority` applies
``performance.audio_priority`` before this class is even constructed.

The worker is a thin shell around :class:`~ayris.audio.capture.AudioCapture`:
it translates configuration into :class:`~ayris.audio.capture.CaptureSettings`,
exposes control over the wire, and turns the capture callbacks into worker
events.  Audio itself does *not* stream over the pipe frame by frame; consumers
ask for a slice of the ring buffer when they need one (task 09 for the wake
word), and only levels are pushed, at 20 Hz.

Detection rides along on the same callback.  Every frame capture produces goes
through :class:`~ayris.audio.denoise.DenoiseStream` and then
:class:`~ayris.audio.segmenter.Segmenter`, here in the audio process, because
the alternative - shipping raw frames to the parent and segmenting there - would
put a GIL-bound consumer between the microphone and the phrase boundary.  What
crosses the pipe is the *result*: ``speech_started`` and ``speech_ended`` with
positions and lengths.  The audio of a finished phrase stays here until somebody
asks for it with :meth:`AudioWorker.segment`, so a wake word that did not match
costs nothing to discard.

:func:`translate_audio_event` closes the loop on the parent's side by mapping
those events onto the bus.  The manager cannot know that ``level`` means
:class:`~ayris.core.events.AudioLevelChanged`, so the subsystem says so itself.
The bus classes are imported *inside* that function on purpose: it only ever
runs in the main process, and a top-level import would drag the settings model
- and with it pydantic - into every audio worker start.
"""

from __future__ import annotations

import base64
import math
import threading
from collections import OrderedDict, deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, perf_counter, perf_counter_ns
from typing import TYPE_CHECKING, Any, ClassVar, Final
from uuid import uuid4

from ayris.audio.acoustic_acceptance import RECEIPT_NAME, AcousticAcceptance, config_digest
from ayris.audio.aec import AecSettings, EchoCanceller
from ayris.audio.aec_webrtc import BACKEND as WEBRTC_BACKEND
from ayris.audio.barge_in import capability as barge_in_capability
from ayris.audio.calibration import (
    DEFAULT_PHRASE_SEC,
    DEFAULT_SILENCE_SEC,
    calibrate_pcm,
)
from ayris.audio.capture import (
    TARGET_SAMPLE_RATE,
    AudioCapture,
    AudioLevel,
    CaptureCallbacks,
    CapturedFrame,
    CaptureSettings,
    CaptureState,
    Resampler,
    apply_gain,
    pcm_level,
)
from ayris.audio.denoise import DenoiseMode, DenoiseSettings, DenoiseStream
from ayris.audio.devices import AudioBackend, AudioDevice, DeviceChange, SoundDeviceBackend
from ayris.audio.endpointing import endpoint_rules
from ayris.audio.music_commands import STOP_WORD
from ayris.audio.render_reference import decode_batch
from ayris.audio.ring_buffer import DEFAULT_PRE_ROLL_MS
from ayris.audio.segmenter import (
    EndReason,
    Segmenter,
    SegmenterCallbacks,
    SegmenterSettings,
    SpeechSegment,
    SpeechStart,
)
from ayris.audio.vad import VadSettings
from ayris.audio.wake_word import (
    DEFAULT_SENSITIVITY,
    PTT_PHRASE,
    WakePhrase,
    WakeWordCallbacks,
    WakeWordDetector,
    WakeWordSettings,
    phrases_from,
)
from ayris.audio.wake_word.base import engine_class
from ayris.audio.wake_word.manager import DEFAULT_DEBOUNCE_MS
from ayris.core.errors import AudioError, AyrisError
from ayris.core.models import JsonObject
from ayris.core.paths import get_paths
from ayris.core.request_scope import RequestScope, current_scope
from ayris.utils.logger import get_logger
from ayris.workers.base import Worker, method
from ayris.workers.protocol import AudioChunk, open_audio

if TYPE_CHECKING:
    from ayris.audio.calibration import CalibrationReport
    from ayris.audio.wake_word import WakeDetection
    from ayris.audio.wake_word.verification import WakeVerifier
    from ayris.core.events import Event
    from ayris.workers.base import WorkerContext

__all__ = ["EVENT_TRANSLATOR", "AudioWorker", "translate_audio_event"]

#: Module logger, for the helpers that run outside a worker instance.
_log: Final = get_logger(__name__)

#: Largest slice :meth:`AudioWorker.read` will put on the pipe.  Ten seconds of
#: 16 kHz mono is 320 KiB; anything longer belongs in a WAV file, not in a
#: pickled response.
MAX_READ_MS: Final = 10_000

#: Where debug recordings go when the caller does not name a file.
_DUMP_DIR: Final = "audio"

#: Microphone mode in which the wake word is not listened for at all - the user
#: activates the assistant with a hotkey.  Spelled out rather than imported from
#: :class:`~ayris.core.state.MicMode`, because that module pulls in the event
#: bus and, behind it, the whole settings model: a cost the audio process should
#: not pay to compare two strings.
_PTT_ONLY_MODE: Final = "ptt"

#: How long after an activation a finished phrase is still counted as the answer
#: to it, when the configuration does not say.
_DEFAULT_LISTEN_WINDOW_SEC: Final = 6.0

# Проверка имени не может превратить старое обращение в новую сессию.
_MAX_VERIFICATION_SEC: Final = 12.0
_MAX_CONTINUATION_WAIT_SEC: Final = 1.5
_MAX_CACHED_SEGMENTS: Final = 32
_MAX_CACHED_AUDIO_SEC: Final = 130
_MAX_PENDING_WAKE_VERIFICATIONS: Final = 1
_BARGE_OPENWAKEWORD_GAIN: Final = 32.0
_SHORTCUT_TARGET_RMS: Final = 0.08
_SHORTCUT_MIN_RMS: Final = 0.002
_SHORTCUT_MAX_GAIN: Final = 4.0
_SHORTCUT_AEC_MAX_GAIN: Final = 8.0
_WAKE_TEST_LEASE_SEC: Final = 8.0


@dataclass(frozen=True, slots=True)
class _WakeVerification:
    detection: WakeDetection
    wake: WakeWordDetector | None
    capture: AudioCapture | None
    phrases: tuple[WakePhrase, ...]
    verifier: WakeVerifier | None
    fallback_verifier: WakeVerifier | None
    revision: int
    capture_generation: int
    started: float
    sample_rate: int
    position: int
    first: int
    pcm: bytes
    verification_phrases: tuple[str, ...]
    manual: bool
    barge: bool
    test: bool = False


class AudioWorker(Worker):
    """Microphone capture, as seen from the supervisor.

    The methods mirror :class:`~ayris.audio.capture.AudioCapture` one for one.
    They return plain JSON-ish dictionaries so that DevTools can display a
    response without knowing anything about this module.
    """

    kind: ClassVar[str] = "audio"

    def __init__(self, context: WorkerContext) -> None:
        super().__init__(context)
        self._capture: AudioCapture | None = None
        self._aec = EchoCanceller()
        self._aec_settings = AecSettings()
        self._acoustic_acceptance = AcousticAcceptance()
        self._diagnostic_token = ""
        self._diagnostic_until = 0.0
        self._audio_cutoff = 0.0
        self._denoise: DenoiseStream | None = None
        self._recognition_pending = bytearray()
        self._segmenter: Segmenter | None = None
        # Serialises the detection chain (denoiser + segmenter) between the
        # capture processing thread, which pushes frames through it, and the
        # dispatcher/monitor threads, which rebuild, reconfigure or flush it when
        # a setting changes live or the stream stops. Reentrant because
        # _configure_detection may fall back to _build_detection while holding it.
        self._detect_lock = threading.RLock()
        self._detection_changed = threading.Condition(self._detect_lock)
        self._wake: WakeWordDetector | None = None
        self._wake_timeline: tuple[WakeWordDetector, int, int, int, int] | None = None
        self._music: WakeWordDetector | None = None
        # Last contiguous shortcut frame: position, AEC route, drops and errors.
        self._shortcut_input: tuple[int, int | None, int, int] | None = None
        self._shortcut_gain = 1.0
        self._wake_verifier: WakeVerifier | None = None
        self._wake_fallback_verifier: WakeVerifier | None = None
        self._wake_jobs: deque[_WakeVerification] = deque()
        self._wake_verify_thread: threading.Thread | None = None
        self._wake_revision = 0
        self._wake_test_until = 0.0
        self._wake_eligible_from = 0
        self._segment_events: OrderedDict[int, JsonObject] = OrderedDict()
        self._segment_origin: int | None = None
        self._speech_start: SpeechStart | None = None
        self._detection_position: int | None = None
        self._music_loading = False
        self._remote_wake_lock = threading.Lock()
        self._remote_wake_pending: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self._music_revision = 0
        self._music_config: tuple[str, str, int, bool] | None = None
        self._music_error = ""
        self._music_retry_at = 0.0
        self._gigaam_retry_at = 0.0
        self._music_enabled = False
        self._music_playing = False
        self._music_generation = 0
        self._input_ready_generation = -1
        self._voice_enabled = True
        self._microphone_muted = False
        self._tts_active = False
        self._tts_render_epoch = 0
        self._barge_shadow = False
        self._barge_route_revision: int | None = None
        self._barge_in_pending: JsonObject | None = None
        self._barge_in_capture: AudioCapture | None = None
        self._barge_in_capture_generation = 0
        self._barge_in_owner = RequestScope()
        self._manual_capture = False
        self._blocked_until = 0.0
        self._closing = False
        self._capture_transitions = 0
        self._last_segment: SpeechSegment | None = None
        self._last_segment_id = 0
        self._evicted_through_position = -1
        self._segments: OrderedDict[int, SpeechSegment] = OrderedDict()
        self._segment_scopes: dict[int, RequestScope] = {}
        self._input_scope = RequestScope()
        self._speech_scope = RequestScope()
        self._segment_id = 0
        self._calibration_noise: bytes = b""
        # Deadline, on the monotonic clock, until which a finished phrase still
        # counts as the answer to an activation.
        self._listen_until = 0.0
        self._listen_window_sec = _DEFAULT_LISTEN_WINDOW_SEC

    # ------------------------------------------------------------ lifecycle

    def build_backend(self) -> AudioBackend:
        """Create the audio backend.

        A separate method so that tests can drive the whole worker against a
        fake sound card; production always gets PortAudio.
        """
        return SoundDeviceBackend()

    def on_start(self) -> None:
        """Open the microphone and start capturing.

        A missing or busy device does *not* fail the start.  Failing would make
        the supervisor restart the process, and restarting cannot conjure a
        microphone; instead capture enters ``device_lost`` and its monitor
        thread picks the device up as soon as it appears, which is what a user
        who plugs a headset in after launch expects.

        The same is true of the wake word: a profile with no model downloaded
        starts, captures, and says so in :meth:`wake`, rather than leaving the
        user without a level meter or dictation because one file is missing.
        """
        with self._detect_lock:
            self._closing = False
        self._acoustic_acceptance.load(get_paths().root / RECEIPT_NAME, self.params)
        # Этот параметр отсутствует в продуктовом WorkerPlan. Его передаёт
        # только headless harness в отдельном профиле до запуска процесса.
        diagnostic_profile = self.params.get("diagnostic_profile")
        token = self.params.get("diagnostic_token")
        self._diagnostic_token = ""
        self._diagnostic_until = 0.0
        if (
            isinstance(diagnostic_profile, str)
            and isinstance(token, str)
            and len(token) == 32
            and Path(diagnostic_profile).resolve() == get_paths().root.resolve()
        ):
            self._diagnostic_token = token
        diagnostic_muted = (
            bool(self._diagnostic_token) and self.params.get("diagnostic_start_muted") is True
        )
        with self._detect_lock:
            self._microphone_muted = diagnostic_muted
        self._build_detection(self.params)
        self._build_wake(self.params)
        self._configure_music(self.params)
        self._aec_settings = AecSettings.from_params(self.params)
        self._aec.configure(self._aec_settings)
        capture = AudioCapture(
            settings=self._settings_from_params(self.params),
            backend=self.build_backend(),
            callbacks=CaptureCallbacks(
                on_level=self._on_level,
                on_state=self._on_state,
                on_devices=self._on_devices,
                on_timed_frames=self._on_timed_frames,
            ),
            aec=self._aec,
        )
        self._capture = capture
        # Set both gates before start(): the first backend callback may be
        # synchronous, and worker restarts must keep a diagnostic probe idle.
        if diagnostic_muted:
            capture.mute(True)
        try:
            capture.start()
        except AudioError as exc:
            self.log.warning("микрофон недоступен при запуске: %s", exc.technical)

    def on_stop(self) -> None:
        """Release the device."""
        self._acoustic_acceptance.close()
        with self._detect_lock:
            self._closing = True
            self._diagnostic_until = 0.0
            self._music_revision += 1
            self._discard_audio_locked()
            self._wake_jobs.clear()
            self._detection_changed.notify_all()
            music, self._music = self._music, None
            self._wake_verifier = None
            self._wake_fallback_verifier = None
        if music is not None:
            music.stop()
        if self._wake is not None:
            self._wake.stop()
            self._wake = None
        if self._capture is not None:
            self._capture.stop()
            self._capture = None
        self._aec.close()
        with self._remote_wake_lock:
            for event, box in self._remote_wake_pending.values():
                box["cancelled"] = True
                event.set()
            self._remote_wake_pending.clear()
        with self._detect_lock:
            self._denoise = None
            self._segmenter = None

    def on_configure(self, params: JsonObject) -> None:
        """Пороги применяются между репликами; смена тракта отменяет неполный PCM."""
        with self._detect_lock:
            self._diagnostic_until = 0.0
            self._acoustic_acceptance.revoke()
        capture = self._capture
        settings = self._settings_from_params(params)
        aec = AecSettings.from_params(params)
        change_capture = capture is not None and (
            capture.settings != settings or self._aec_settings != aec
        )
        with self._capture_transition() if change_capture else nullcontext():
            self._configure_detection(params)
            self._configure_wake(params)
            self._configure_music(params)
            if change_capture and capture is not None:
                # Capture вызывает state под своим lock: detect_lock уже отпущен.
                capture.configure(settings, aec=aec)
                self._aec_settings = aec
        # Receipt описывает применённый тракт, а не ещё выполняемый configure.
        # Любая ошибка выше оставляет допуск отозванным.
        self._acoustic_acceptance.load(get_paths().root / RECEIPT_NAME, params)

    @method()
    def render_reference(self, params: JsonObject) -> JsonObject:
        """Принять ограниченный batch PCM; reader закрывается до ответа manager."""
        chunk = AudioChunk.from_params(params)
        pcm = b""
        if chunk is not None:
            if type(chunk.nbytes) is not int or not 0 < chunk.nbytes <= 128 * 1024:
                raise ValueError("render_reference: неверный размер shared PCM")
            with open_audio(chunk) as view:
                if view.nbytes != chunk.nbytes:
                    raise ValueError("render_reference: shared PCM короче descriptor")
                pcm = bytes(view)
        packets, overflow = decode_batch(params, pcm)
        self._aec.enqueue(packets, overflow=overflow, resync=bool(params.get("resync", False)))
        return {"accepted": len(packets)}

    # --------------------------------------------------------------- events

    def _on_level(self, level: AudioLevel) -> None:
        """Forward a level measurement.

        Already throttled by capture - see
        :attr:`~ayris.audio.capture.CaptureSettings.level_interval_ms`.  The
        detector's verdict rides along because the overlay needs both numbers at
        once: a meter that moves while the sphere stays dark is precisely the
        picture of a gate set too high.
        """
        with self._detect_lock:
            segmenter = self._segmenter
            vad = segmenter.vad if segmenter is not None else None
            gate_db = vad.gate_db if vad is not None else None
            vad_db = vad.rms_db if vad is not None and not self._input_blocked_locked() else None
            is_speech = bool(segmenter is not None and vad_db is not None and segmenter.is_speech)
            if self._microphone_muted:
                level = AudioLevel()
        self.emit(
            "level",
            {
                "rms": level.rms,
                "peak": round(level.peak, 4),
                "clipped": level.clipped,
                "is_speech": is_speech,
                "gate_db": gate_db,
                "vad_db": vad_db,
            },
        )

    def _on_timed_frames(self, frame: CapturedFrame) -> None:
        self._on_frames(frame.pcm, frame=frame)

    def _on_frames(self, pcm: bytes, *, frame: CapturedFrame | None = None) -> None:
        """Run captured audio through denoising, phrase detection and the wake word.

        Called from capture's processing thread, so it must stay cheap: the gate
        costs a fraction of a millisecond per frame and the detector less than
        that, which :meth:`vad` reports so a slow machine can be spotted rather
        than guessed at.  The wake word costs nothing *here* - it only queues the
        block - because its inference runs on its own thread; scoring a model on
        this callback would overrun the block period and drop the very audio the
        wake word is in.

        VAD получает шумоподавленный PCM. Wake и запись для STT получают
        допущенные кадры после AEC и gain: RNNoise может убрать гласную вместе
        с шумом. Парные буферы сохраняют одинаковые координаты; закрытые гейтом
        и потерянные кадры не восстанавливаются из общего capture ring.
        """
        with self._detect_lock:
            capture = self._capture
            if frame is not None:
                if capture is None or not capture.accepts(frame):
                    return
                recorded_at = (
                    frame.timestamp
                    if math.isfinite(frame.timestamp)
                    else frame.received_at - len(pcm) / (2 * frame.sample_rate)
                )
                if recorded_at < self._audio_cutoff or (
                    not self._manual_capture and recorded_at < self._blocked_until
                ):
                    self._wake_eligible_from = frame.position
                    return
            shadow_allowed = False
            aec = None
            route_revision = None
            if (
                self._tts_active
                and frame is not None
                and frame.aec_trustworthy
                and not frame.discontinuity
            ):
                aec = self._aec.status()
                shadow_allowed = not self._manual_capture and bool(
                    self._barge_in_status_locked(dict(aec))["available"]
                )
                route_revision = aec.get("route_revision")
            if self._input_blocked_locked() and not shadow_allowed:
                if self._barge_shadow:
                    if self._barge_in_owner.active:
                        self._cancel_detection_locked(advance_cutoff=False)
                    else:
                        self._discard_audio_locked(advance_cutoff=False)
                if self._capture is not None:
                    self._wake_eligible_from = frame.position if frame else self._capture.position
                self._push_shortcuts_locked(pcm, frame, aec)
                return
            position = (
                frame.position
                if frame is not None
                else (
                    capture.position
                    if capture is not None
                    else (self._detection_position or 0) + len(pcm) // 2
                )
            )
            first = position - len(pcm) // 2
            if (frame is not None and frame.discontinuity) or (
                self._detection_position is not None and first != self._detection_position
            ):
                # Ring positions stay contiguous even when the device drops PCM.
                # Capture discontinuities must also invalidate queued detections.
                self._cancel_detection_locked(advance_cutoff=False)
                self._wake_eligible_from = first
            if self._segment_origin is None:
                self._segment_origin = first
            self._barge_shadow = shadow_allowed
            self._barge_route_revision = route_revision if shadow_allowed else None
            self._detection_position = position
            self._detection_changed.notify_all()
            if self._wake is not None:
                generation = self._wake.generation
                stats = self._wake.stats
                timeline = self._wake_timeline
                if (
                    timeline is not None
                    and timeline[:2] == (self._wake, generation)
                    and timeline[3:] != (stats.dropped, stats.errors)
                ):
                    # Потерянный PCM разрывает часы детектора, даже если нового
                    # кандидата ещё нет. Старую проверку инвалидирует generation;
                    # следующий блок начинает новую шкалу в текущем capture.
                    self._wake.reset()
                    generation = self._wake.generation
                    self._wake_eligible_from = first
                    self._wake_timeline = None
                    timeline = None
                if (
                    stats.running
                    and stats.loaded
                    and (timeline is None or timeline[:2] != (self._wake, generation))
                ):
                    self._wake_timeline = (
                        self._wake,
                        generation,
                        first,
                        stats.dropped,
                        stats.errors,
                    )
                # После AEC тихие слоги могут выпасть из оценки OpenWakeWord.
                # Усиливаем только копию для поиска кандидата. Проверка имени
                # и вся команда по-прежнему получают исходный PCM после AEC.
                wake_pcm = (
                    apply_gain(pcm, _BARGE_OPENWAKEWORD_GAIN)
                    if shadow_allowed and self._wake.settings.engine == "openwakeword"
                    else pcm
                )
                self._wake.push(wake_pcm)
            self._push_shortcuts_locked(pcm, frame, aec)
            segmenter = self._segmenter
            denoiser = self._denoise
            if segmenter is None or denoiser is None:
                return
            self._recognition_pending.extend(pcm)
            clean = denoiser.push(pcm)
            if clean:
                if len(clean) > len(self._recognition_pending) or len(clean) % 2:
                    # Несовпадение границ не позволяет подменить потерянное
                    # начало новыми кадрами или передать неполную реплику.
                    self._cancel_detection_locked(advance_cutoff=False)
                    return
                recording = bytes(self._recognition_pending[: len(clean)])
                del self._recognition_pending[: len(clean)]
                if not shadow_allowed and self._input_ready_generation != self._music_generation:
                    self._input_ready_generation = self._music_generation
                    self.emit(
                        "input_ready",
                        {"generation": self._music_generation},
                        scope=self._input_scope,
                    )
                segmenter.push(clean, recording=recording)
        needs_verifier = self._wake is not None and self._wake.settings.enabled
        now = monotonic()
        if (
            (self._music_enabled or self._voice_stop_enabled_locked())
            and self._music is None
            and now >= self._music_retry_at
        ) or (needs_verifier and self._wake_verifier is None and now >= self._gigaam_retry_at):
            self._ensure_music_detector()

    def _queue_wake(self, detection: WakeDetection) -> None:
        """Зафиксировать кандидата и вернуть управление детектору без STT."""
        self._on_wake(detection, background=detection.phrase != PTT_PHRASE)

    def _on_wake(self, detection: WakeDetection, *, background: bool = False) -> None:
        """Forward an activation and open the listening window.

        Координаты и поколение фиксируются на потоке детектора. Независимый
        STT работает на одном отдельном потоке с ограниченной очередью.
        Ручное открытие окна остаётся синхронным.
        """
        with self._detect_lock:
            manual = detection.phrase == PTT_PHRASE
            barge = (
                not manual
                and self._tts_active
                and self._barge_shadow
                and self._input_scope.active
                and self._barge_in_pending is None
                and not self._barge_in_owner.active
                and bool(self._barge_in_status_locked()["available"])
            )
            if self._closing or self._capture_transitions or self._microphone_muted:
                return
            if not manual and (
                (self._input_scope.active and not barge)
                or (self._input_blocked_locked() and not barge)
                or self._wake is None
                or detection.generation != self._wake.generation
            ):
                return
            capture = self._capture
            phrases = self._wake.phrases if self._wake is not None else ()
            position = capture.position if capture is not None else 0
            sample_rate = (
                capture.settings.sample_rate if capture is not None else TARGET_SAMPLE_RATE
            )
            if not manual and detection.timestamp > 0 and self._wake is not None:
                timeline = self._wake_timeline
                stats = self._wake.stats
                if (
                    timeline is None
                    or timeline[:2] != (self._wake, detection.generation)
                    or timeline[3:] != (stats.dropped, stats.errors)
                    or not math.isfinite(detection.timestamp)
                ):
                    self._wake.reset()
                    _log.info("wake rejected: detector timeline changed")
                    return
                # В очереди уже может лежать продолжение команды. Окно
                # относится к обработанному кандидату, а не текущему ring.
                position = timeline[2] + round(detection.timestamp * sample_rate)
                if position > (self._detection_position or 0):
                    return
            revision = self._wake_revision
            capture_generation = getattr(capture, "generation", 0)
            verification_started = monotonic()
            verifier = self._wake_verifier if not manual else None
            first = position
            pcm = b""
            verification_phrases: tuple[str, ...] = ()
            if not manual:
                if capture is None or verifier is None:
                    _log.info("wake rejected: address verifier not ready")
                    return
                try:
                    verification_phrases = verifier.phrases(phrases)
                    from ayris.nlu.normalize import DEFAULT_ADDRESS_FORMS

                    primary_covers = detection.phrase in verification_phrases or (
                        detection.phrase in DEFAULT_ADDRESS_FORMS
                        and any(text in DEFAULT_ADDRESS_FORMS for text in verification_phrases)
                    )
                    if not primary_covers and self._wake_fallback_verifier is not None:
                        verifier = self._wake_fallback_verifier
                        verification_phrases = verifier.phrases(phrases)
                except Exception as exc:
                    _log.warning("wake rejected: verifier vocabulary error=%s", type(exc).__name__)
                    return
                if not verification_phrases:
                    _log.warning("wake rejected: configured names unavailable to verifier")
                    return
                first = max(self._wake_eligible_from, position - 3 * sample_rate, 0)
                if position <= first:
                    return
                read = capture.read_from(first, max_frames=position - first)
                if read.dropped or read.position != position:
                    _log.info("wake rejected: incomplete verification audio")
                    return
                pcm = read.pcm

            job = _WakeVerification(
                detection=detection,
                wake=self._wake,
                capture=capture,
                phrases=phrases,
                verifier=verifier,
                fallback_verifier=(
                    self._wake_fallback_verifier
                    if (
                        not manual
                        and verifier is self._wake_verifier
                        and verifier is not self._wake_fallback_verifier
                    )
                    else None
                ),
                revision=revision,
                capture_generation=capture_generation,
                started=verification_started,
                sample_rate=sample_rate,
                position=position,
                first=first,
                pcm=pcm,
                verification_phrases=verification_phrases,
                manual=manual,
                barge=barge,
                test=not manual and verification_started < self._wake_test_until,
            )
            if background:
                if len(self._wake_jobs) >= _MAX_PENDING_WAKE_VERIFICATIONS:
                    _log.info("wake rejected: verification queue full")
                    return
                self._wake_jobs.append(job)
                if self._wake_verify_thread is None:
                    thread = threading.Thread(
                        target=self._verify_queued_wakes, name="ayris-wake-verify", daemon=True
                    )
                    self._wake_verify_thread = thread
                    try:
                        thread.start()
                    except Exception:
                        self._wake_verify_thread = None
                        self._wake_jobs.clear()
                        raise
                return
        self._verify_wake(job)

    def _verify_queued_wakes(self) -> None:
        while True:
            with self._detect_lock:
                if self._closing or not self._wake_jobs:
                    self._wake_jobs.clear()
                    self._wake_verify_thread = None
                    return
                job = self._wake_jobs.popleft()
            try:
                self._verify_wake(job)
            except Exception:
                self.log.exception("ошибка независимой проверки слова активации")

    def _wake_verification_current_locked(self, job: _WakeVerification) -> bool:
        """Отменённый кандидат не запускает второй независимый декодер."""
        if (
            self._closing
            or self._capture_transitions
            or self._microphone_muted
            or job.revision != self._wake_revision
            or job.wake is not self._wake
            or job.capture is not self._capture
            or job.capture_generation != getattr(self._capture, "generation", 0)
            or monotonic() - job.started > _MAX_VERIFICATION_SEC
        ):
            return False
        if job.manual:
            return True
        return not (
            self._wake is None
            or job.detection.generation != self._wake.generation
            or job.first < self._wake_eligible_from
            or (self._input_scope.active and not job.barge)
            or (self._input_blocked_locked() and not job.barge)
            or (
                job.barge
                and (
                    not self._tts_active
                    or not self._barge_shadow
                    or self._barge_in_pending is not None
                    or not self._barge_in_status_locked()["available"]
                )
            )
            or (
                job.capture is not None
                and job.capture.position - job.position > job.sample_rate * _MAX_VERIFICATION_SEC
            )
        )

    def _verify_wake(self, job: _WakeVerification) -> None:
        detection, capture, phrases = job.detection, job.capture, job.phrases
        verifier, revision = job.verifier, job.revision
        capture_generation, verification_started = job.capture_generation, job.started
        sample_rate, position, first, pcm = job.sample_rate, job.position, job.first, job.pcm
        verification_phrases, manual, barge = job.verification_phrases, job.manual, job.barge
        with self._detect_lock:
            if not self._wake_verification_current_locked(job):
                return

        # Декодирование не держит lock и не останавливает scoring openWakeWord.
        confirmed = None
        if verifier is not None:
            # При double-talk длинное ожидание может пережить короткий разрыв
            # эталона. Попробовать независимый CTC на уже допущенном начале.
            ctc = job.fallback_verifier or verifier
            early_sec = getattr(ctc, "barge_partial_lookahead_sec", 0.0)
            attempts = [(verifier, False), (job.fallback_verifier, False)]
            if barge and detection.engine == "vosk" and detection.word_end_lag == 0 and early_sec:
                attempts.insert(0, (ctc, True))
            for attempt, early in attempts:
                if attempt is None:
                    break
                with self._detect_lock:
                    if not self._wake_verification_current_locked(job):
                        return
                    if (
                        attempt is job.fallback_verifier
                        and attempt is not self._wake_fallback_verifier
                    ):
                        return
                try:
                    verification_phrases = (
                        attempt.phrases(phrases)
                        if attempt is job.fallback_verifier
                        else job.verification_phrases
                    )
                    if not verification_phrases:
                        continue
                    # Каждый декодер получает исходный capture и собственное
                    # фиксированное продолжение, а не PCM предыдущего resampler.
                    input_pcm = job.pcm
                    lookahead = getattr(attempt, "lookahead_sec", 0.0)
                    if detection.word_end_lag > 0:
                        lookahead = max(
                            lookahead, getattr(attempt, "delayed_word_lookahead_sec", 0.0)
                        )
                    continuation_sec = getattr(attempt, "continuation_sec", None)
                    if callable(continuation_sec):
                        lookahead = continuation_sec(detection)
                    if early:
                        lookahead = early_sec
                    if lookahead and capture is not None:
                        continuation = self._read_wake_continuation(
                            capture,
                            first=first,
                            last=position + round(lookahead * sample_rate),
                            revision=revision,
                            capture_generation=capture_generation,
                            wake_generation=detection.generation,
                        )
                        if continuation is None:
                            return
                        input_pcm = continuation
                    pcm = Resampler(sample_rate, attempt.sample_rate).process(input_pcm)
                    verify_window = getattr(attempt, "verify_window", None)
                    if callable(verify_window):
                        confirmed = verify_window(
                            pcm, verification_phrases, lookahead_sec=lookahead
                        )
                    else:
                        confirmed = attempt.verify(pcm, verification_phrases)
                    verifier = attempt
                except Exception as exc:
                    _log.warning("wake rejected: verifier error=%s", type(exc).__name__)
                    if early:
                        continue
                    return
                if early and confirmed is not None:
                    # В коротком окне старое имя перед KWS не подтверждает
                    # текущий partial. Границы даны в шкале исходного capture.
                    anchor = (position - first) / sample_rate
                    if confirmed.end < anchor - early_sec or confirmed.start > anchor:
                        confirmed = None
                if confirmed is not None:
                    break
                if early:
                    continue
                # Короткий unrestricted CTC может сомневаться в имени до
                # завершения команды. Повторно проверяется только этот же
                # кандидат, на том же допущенном PCM и с прежними границами
                # имени. Новое обращение в хвосте не подтверждает старое.
                verify_context = None
                if detection.engine == "vosk" and attempt is job.fallback_verifier:
                    verify_context = getattr(attempt, "verify_command_context", None)
                elif detection.engine == "openwakeword" and attempt is job.verifier:
                    context_method = (
                        "verify_barge_command_context" if barge else "verify_command_context"
                    )
                    verify_context = getattr(attempt, context_method, None)
                if callable(verify_context) and capture is not None:
                    with self._detect_lock:
                        if not self._wake_verification_current_locked(job):
                            return
                    context_sec = getattr(attempt, "command_context_sec", 0.0)
                    continuation = self._read_wake_continuation(
                        capture,
                        first=first,
                        last=position + round(context_sec * sample_rate),
                        revision=revision,
                        capture_generation=capture_generation,
                        wake_generation=detection.generation,
                        max_wait_sec=context_sec,
                    )
                    if continuation is None:
                        return
                    try:
                        pcm = Resampler(sample_rate, attempt.sample_rate).process(continuation)
                        confirmed = verify_context(pcm, verification_phrases)
                    except Exception as exc:
                        _log.warning(
                            "wake rejected: contextual verifier error=%s", type(exc).__name__
                        )
                        return
                    if confirmed is not None:
                        break
            if confirmed is None:
                _log.info(
                    "wake rejected: address unconfirmed score=%.4f position=%d",
                    detection.score,
                    position,
                )
                return

        with self._detect_lock:
            if (
                self._closing
                or self._capture_transitions
                or self._microphone_muted
                or revision != self._wake_revision
                or job.wake is not self._wake
                or capture is not self._capture
                or capture_generation != getattr(self._capture, "generation", 0)
            ):
                return
            if not manual and (
                # Координатор не переактивирует занятую реплику обычным wake.
                # Owner мог появиться, пока декодер работал вне lock: сохраняем
                # текущие VAD/PCM вместо бесхозного replay отвергнутой активации.
                (self._input_scope.active and not barge)
                or (self._input_blocked_locked() and not barge)
                or (
                    barge
                    and (
                        not self._tts_active
                        or not self._barge_shadow
                        or self._barge_in_pending is not None
                        or not self._barge_in_status_locked()["available"]
                    )
                )
                or self._wake is None
                or detection.generation != self._wake.generation
                or monotonic() - verification_started > _MAX_VERIFICATION_SEC
                or (
                    capture is not None
                    and capture.position - position > sample_rate * _MAX_VERIFICATION_SEC
                )
            ):
                return
            if not manual and detection.timestamp > 0 and self._wake is not None:
                timeline = self._wake_timeline
                stats = self._wake.stats
                if (
                    timeline is None
                    or timeline[:2] != (self._wake, detection.generation)
                    or timeline[3:] != (stats.dropped, stats.errors)
                ):
                    # Очередь может потерять PCM, пока проверяющий декодирует имя.
                    # Его положительный ответ уже относится к старой шкале времени.
                    self._wake.reset()
                    _log.info("wake rejected: detector timeline changed during verification")
                    return
            if confirmed is not None:
                wake_start = first + round(confirmed.start * sample_rate)
                if self._evicted_through_position >= wake_start:
                    _log.info("wake rejected: beginning of verified utterance evicted")
                    return
            if job.test:
                if monotonic() >= self._wake_test_until:
                    return
                self._wake_revision += 1
                self.emit(
                    "wake_word",
                    {
                        "phrase": confirmed.phrase if confirmed is not None else detection.phrase,
                        "score": detection.score,
                        "engine": detection.engine,
                        "test": True,
                    },
                )
                return
            if barge and confirmed is not None:
                self._wake_revision += 1
                self._barge_in_pending = {
                    "input_generation": self._music_generation,
                    "position": position,
                    "wake_start": first + round(confirmed.start * sample_rate),
                    "wake_end": first + round(confirmed.end * sample_rate),
                    "created_at": monotonic(),
                    "session_id": self._input_scope.session_id,
                    "request_generation": self._input_scope.generation,
                }
                self._barge_in_capture = capture
                self._barge_in_capture_generation = capture_generation
                self.emit(
                    "barge_in",
                    {
                        "phrase": confirmed.phrase,
                        "confidence": confirmed.confidence,
                        "engine": detection.engine,
                        "input_generation": self._music_generation,
                        "monotonic_ns": perf_counter_ns(),
                        "position": position,
                        "sample_position": position,
                    },
                    scope=self._input_scope,
                )
                return
            self._listen_until = monotonic() + self._listen_window_sec
            self._wake_revision += 1
            threshold = next(
                (phrase.threshold for phrase in phrases if phrase.text == detection.phrase),
                None,
            )
            _log.info(
                "wake: engine=%s phrase=%r score=%.4f threshold=%s "
                "generation=%d position=%d music=%s manual=%s",
                detection.engine,
                detection.phrase,
                detection.score,
                f"{threshold:.4f}" if threshold is not None else "manual",
                detection.generation,
                position,
                self._music_playing,
                manual,
            )
            # Проверенное новое обращение ещё не получило session_id от
            # координатора. Не наследуем владельца предыдущей реплики.
            self._input_scope = RequestScope()
            self._speech_scope = RequestScope()
            self.emit(
                "wake_word",
                {
                    "phrase": detection.phrase,
                    "score": round(detection.score, 4),
                    "engine": detection.engine,
                    "timestamp": round(detection.timestamp, 3),
                    "monotonic_ns": perf_counter_ns(),
                    "manual": manual,
                    "position": position,
                },
            )
            if confirmed is not None:
                _log.info(
                    "wake confirmed: phrase=%r confidence=%.3f verifier=%s "
                    "candidate_position=%d window_start=%d window_frames=%d",
                    confirmed.phrase,
                    confirmed.confidence,
                    type(verifier).__name__,
                    position,
                    first,
                    len(pcm) // 2,
                )
                # Декодер работал вне lock. Передаём все уже накопленные части
                # одной ограниченной цепочки, а не только первые 500 мс за именем.
                # До последней части координатор не запускает STT и действия.
                wake_start = first + round(confirmed.start * sample_rate)
                wake_end = first + round(confirmed.end * sample_rate)
                boundary = wake_end + round(self._listen_window_sec * sample_rate)
                selected: list[tuple[int, JsonObject]] = []
                for segment_id, event in self._segment_events.items():
                    start = int(_as_float(event.get("start_position"), -1.0))
                    end = int(_as_float(event.get("end_position"), -1.0))
                    if (
                        (segment_id in self._segments or not event.get("accepted"))
                        and not event.get("after_wake")
                        and end >= wake_start
                        and start <= boundary
                    ):
                        selected.append((segment_id, event))
                        # Следующая часть должна начаться в том же окне ожидания.
                        boundary = end + round(self._listen_window_sec * sample_rate)
                active_start = self._speech_start_position()
                continuing = (
                    active_start is not None
                    and wake_start <= (self._detection_position or 0)
                    and active_start <= boundary
                )
                for index, (segment_id, event) in enumerate(selected):
                    replay: JsonObject = {
                        **event,
                        "after_wake": True,
                        "handoff_pending": index < len(selected) - 1 or continuing,
                        "handoff_replay": True,
                    }
                    self._segment_events[segment_id] = replay
                    if segment_id in self._segments:
                        self._segment_scopes[segment_id] = RequestScope()
                    self.emit("speech_ended", replay, scope=RequestScope())
                if selected:
                    self._listen_until = 0.0
                if continuing and self._speech_start is not None:
                    # Повторный onset нужен после replay прошлого endpoint.
                    self._on_speech_started(self._speech_start)

    def _read_wake_continuation(
        self,
        capture: AudioCapture,
        *,
        first: int,
        last: int,
        revision: int,
        capture_generation: int,
        wake_generation: int,
        max_wait_sec: float | None = None,
    ) -> bytes | None:
        """Дождаться конца имени на том же PCM-тракте, не блокируя capture/PTT.

        Границы фиксируются при кандидате. Поздние кадры и время декодирования
        не сдвигают окно к следующей команде. Учитывается обработанная позиция,
        поскольку наличие PCM в ring ещё не подтверждает его допуск после AEC.
        """
        deadline = monotonic() + (
            _MAX_CONTINUATION_WAIT_SEC if max_wait_sec is None else max_wait_sec
        )
        with self._detection_changed:
            while True:
                if (
                    self._closing
                    or self._capture_transitions
                    or self._microphone_muted
                    or revision != self._wake_revision
                    or capture is not self._capture
                    or capture_generation != getattr(capture, "generation", 0)
                    or self._wake is None
                    or wake_generation != self._wake.generation
                    or first < self._wake_eligible_from
                ):
                    return None
                if self._detection_position is not None and self._detection_position >= last:
                    read = capture.read_from(first, max_frames=last - first)
                    if not read.dropped and read.position == last:
                        return read.pcm
                    _log.info("wake rejected: incomplete continuation audio")
                    return None
                remaining = deadline - monotonic()
                if remaining <= 0:
                    _log.info("wake rejected: address continuation timed out")
                    return None
                self._detection_changed.wait(min(remaining, 0.05))

    def _voice_stop_enabled_locked(self) -> bool:
        return self._voice_enabled and (
            self.params.get("mic_mode") != _PTT_ONLY_MODE or self._input_scope.active
        )

    def _reset_shortcuts_locked(self) -> None:
        self._shortcut_input = None
        self._shortcut_gain = 1.0
        if self._music is not None:
            self._music.reset()

    def _push_shortcuts_locked(
        self, pcm: bytes, frame: CapturedFrame | None, aec: JsonObject | None
    ) -> None:
        detector = self._music
        if detector is None:
            return
        route = None
        if self._tts_active:
            allowed = (
                aec is not None
                and self._voice_stop_enabled_locked()
                and bool(self._barge_in_status_locked(dict(aec), for_stop=True)["available"])
            )
            revision = aec.get("route_revision") if aec is not None else None
            route = revision if type(revision) is int else None
        else:
            allowed = not self._input_blocked_locked() and (
                self._music_enabled or self._voice_stop_enabled_locked()
            )
        if not allowed or (frame is not None and frame.discontinuity):
            if self._shortcut_input is not None:
                self._reset_shortcuts_locked()
            return
        previous = self._shortcut_input
        first = frame.position - len(pcm) // 2 if frame is not None else (previous or (0,))[0]
        stats = detector.stats
        if previous is not None and previous != (first, route, stats.dropped, stats.errors):
            detector.reset()
        self._shortcut_input = (first + len(pcm) // 2, route, stats.dropped, stats.errors)
        detector.push(self._boost_shortcut_pcm(pcm, after_aec=self._tts_active))

    def _boost_shortcut_pcm(self, pcm: bytes, *, after_aec: bool) -> bytes:
        """Apply speech-gated soft-limited AGC to the Vosk shortcut stream.

        Lifts quiet far-field speech (music commands and «стоп») into Vosk's
        preferred loudness range without clipping close-up speech or amplifying
        room silence.  Leaves the raw capture, wake-word and STT buffers intact.
        """
        level = pcm_level(pcm)
        max_gain = _SHORTCUT_AEC_MAX_GAIN if after_aec else _SHORTCUT_MAX_GAIN
        if level.rms < _SHORTCUT_MIN_RMS:
            desired = 1.0
        else:
            desired = min(max_gain, max(1.0, _SHORTCUT_TARGET_RMS / level.rms))
        current = self._shortcut_gain
        coeff = 0.35 if desired < current else 0.08
        gain = current + (desired - current) * coeff
        self._shortcut_gain = gain
        if abs(gain - 1.0) < 0.05:
            return pcm
        return apply_gain(pcm, gain, limiter=True)

    def _on_music(self, detection: WakeDetection, *, revision: int | None = None) -> None:
        with self._detect_lock:
            if (
                self._music is None
                or (revision is not None and revision != self._music_revision)
                or detection.generation != self._music.generation
            ):
                return
            if detection.phrase == STOP_WORD and self._voice_stop_enabled_locked():
                self._on_voice_stop_locked(detection)
                return
            if not self._music_enabled or self._input_blocked_locked() or self._tts_active:
                return
            _log.info(
                "music_command: phrase=%r score=%.4f generation=%d",
                detection.phrase,
                detection.score,
                self._music_generation,
            )
            # A shortcut supersedes any wake candidate still being verified.
            self._wake_revision += 1
            self.emit(
                "music_command",
                {
                    "phrase": detection.phrase,
                    "score": detection.score,
                    "generation": self._music_generation,
                    "monotonic_ns": perf_counter_ns(),
                },
            )

    def _on_voice_stop_locked(self, detection: WakeDetection) -> None:
        detector = self._music
        last = self._shortcut_input
        if detector is None or last is None or not 0.8 <= detection.score <= 1.0:
            return
        stats = detector.stats
        if last[2:] != (stats.dropped, stats.errors):
            return
        if self._tts_active:
            aec = self._aec.status()
            if (
                aec.get("route_revision") != last[1]
                or not self._barge_in_status_locked(aec, for_stop=True)["available"]
            ):
                return
        elif self._input_blocked_locked():
            return
        # Отбрасываем и PCM слова, и кандидатов имени, ожидающих подтверждения.
        self._listen_until = 0.0
        self._manual_capture = False
        self._discard_audio_locked()
        _log.info("voice_stop: generation=%d tts=%s", self._music_generation, self._tts_active)
        self.emit(
            "voice_stop",
            {"generation": self._music_generation, "score": detection.score},
            scope=self._input_scope,
        )

    def _barge_in_status_locked(
        self, aec: JsonObject | None = None, *, for_stop: bool = False
    ) -> JsonObject:
        if aec is None:
            aec = self._aec.status()
        if self._tts_render_epoch:
            sources = aec.get("sources")
            tts = sources.get("tts") if isinstance(sources, dict) else None
            epoch = tts.get("epoch") if isinstance(tts, dict) else None
            if type(epoch) is not int or epoch < self._tts_render_epoch:
                aec["state"] = "awaiting_reference"
        # WebRTC сверяет наблюдаемый RAW-тракт и PCM каждого кадра. Запись
        # приёмки остаётся в диагностике и не привязывает этот допуск к TTS.
        if aec.get("backend") == WEBRTC_BACKEND:
            if (
                not for_stop
                and self._barge_shadow
                and aec.get("route_revision") != self._barge_route_revision
            ):
                aec["route_problem"] = "route_changed_during_barge_in"
        else:
            aec["physical_acceptance"] = self._acoustic_acceptance.permits(
                aec, self._aec.route_context()
            )
        diagnostic = bool(self._diagnostic_token) and perf_counter() < self._diagnostic_until
        wake = self._wake
        ready = (
            wake is not None and wake.settings.enabled and wake.stats.loaded and wake.stats.running
        )
        verifier_ready = False
        if not for_stop and ready and self._wake_verifier is not None and wake is not None:
            with suppress(Exception):
                verifier_ready = bool(self._wake_verifier.phrases(wake.phrases))
        capture = self._capture
        return barge_in_capability(
            aec,
            capture_ready=(
                capture is not None
                and getattr(capture, "detection_ready", False)
                and not self._closing
                and not self._capture_transitions
                and (not self._diagnostic_token or diagnostic)
            ),
            wake_ready=self._music is not None if for_stop else ready,
            verifier_ready=for_stop or verifier_ready,
            voice_enabled=self._voice_enabled,
            muted=self._microphone_muted,
            diagnostic=diagnostic,
            allow_music=for_stop,
        )

    @method()
    def acoustic_probe(self, params: JsonObject) -> JsonObject:
        """Ограниченный допуск лишь для заранее изолированного diagnostic worker.

        RPC не выдаёт приёмку и не пишет receipt. Каждый кадр всё равно требует
        полного reference, RAW metadata и независимой проверки имени.
        """
        with self._detect_lock:
            if params.get("stop") is True:
                self._diagnostic_until = 0.0
            else:
                if not self._diagnostic_token or params.get("token") != self._diagnostic_token:
                    raise ValueError("Диагностический профиль не подготовлен")
                duration = params.get("seconds", 120)
                if type(duration) not in (int, float) or not 1 <= duration <= 180:
                    raise ValueError("Проба должна длиться от 1 до 180 секунд")
                if self._aec_settings.mode != "webrtc":
                    raise ValueError("Проба требует проверяемого RAW-тракта WebRTC")
                self._diagnostic_until = perf_counter() + duration
            return {
                "diagnostic": perf_counter() < self._diagnostic_until,
                "physical_acceptance": False,
            }

    def _replay_barge_in_locked(self, pending: JsonObject) -> None:
        """Единоразовый перенос сохранённой цепочки в адресованный новый scope."""
        capture = self._capture
        sample_rate = capture.settings.sample_rate if capture is not None else TARGET_SAMPLE_RATE
        wake_start = int(pending["wake_start"])
        boundary = int(pending["wake_end"]) + round(self._listen_window_sec * sample_rate)
        selected: list[tuple[int, JsonObject]] = []
        for segment_id, event in self._segment_events.items():
            start = int(_as_float(event.get("start_position"), -1.0))
            end = int(_as_float(event.get("end_position"), -1.0))
            if (
                (segment_id in self._segments or not event.get("accepted"))
                and not event.get("after_wake")
                and end >= wake_start
                and start <= boundary
            ):
                selected.append((segment_id, event))
                boundary = end + round(self._listen_window_sec * sample_rate)
        active_start = self._speech_start_position()
        continuing = active_start is not None and active_start <= boundary
        self._speech_scope = self._input_scope
        self._barge_in_owner = self._input_scope
        self._listen_until = monotonic() + self._listen_window_sec
        self._input_ready_generation = self._music_generation
        self.emit("input_ready", {"generation": self._music_generation}, scope=self._input_scope)
        for index, (segment_id, event) in enumerate(selected):
            replay: JsonObject = {
                **event,
                "after_wake": True,
                "handoff_pending": index < len(selected) - 1 or continuing,
                "handoff_replay": True,
                "input_generation": self._music_generation,
            }
            self._segment_events[segment_id] = replay
            if segment_id in self._segments:
                self._segment_scopes[segment_id] = self._input_scope
            self.emit("speech_ended", replay, scope=self._input_scope)
        if selected:
            self._listen_until = 0.0
        if continuing and self._speech_start is not None:
            self._on_speech_started(self._speech_start)
        self._barge_in_pending = None

    def _input_blocked_locked(self) -> bool:
        return (
            self._closing
            or self._capture_transitions > 0
            or self._microphone_muted
            or not self._voice_enabled
            or (
                not self._manual_capture and (self._tts_active or monotonic() < self._blocked_until)
            )
        )

    def _discard_audio_locked(self, *, advance_cutoff: bool = True) -> None:
        # A gate discards PCM. Flushing would publish the assistant's own voice.
        if advance_cutoff:
            self._audio_cutoff = perf_counter()
        self._last_segment = None
        self._barge_shadow = False
        self._barge_route_revision = None
        self._barge_in_pending = None
        self._barge_in_capture = None
        self._barge_in_owner = RequestScope()
        self._last_segment_id = 0
        self._evicted_through_position = -1
        self._segments.clear()
        self._segment_events.clear()
        self._segment_scopes.clear()
        self._speech_scope = RequestScope()
        self._input_ready_generation = -1
        self._wake_revision += 1
        self._detection_changed.notify_all()
        if self._capture is not None:
            self._wake_eligible_from = self._capture.position
        self._reset_segment_clock_locked()
        if self._wake is not None:
            self._wake.reset()
        self._reset_shortcuts_locked()

    def _cancel_detection_locked(self, *, advance_cutoff: bool = True) -> None:
        """Остановка/разрыв тракта отменяет реплику, не создавая final из её начала."""
        if (
            self._barge_in_owner.active or not (self._tts_active and not self._manual_capture)
        ) and (
            (self._segmenter is not None and self._segmenter.is_speech)
            or self._listen_until > 0
            or self._manual_capture
            or self._input_scope.active
            or any(event.get("handoff_pending") for event in self._segment_events.values())
        ):
            self.emit(
                "speech_ended",
                {"reason": "flush", "accepted": False},
                scope=self._speech_scope if self._speech_scope.active else self._input_scope,
            )
        self._listen_until = 0.0
        self._manual_capture = False
        self._discard_audio_locked(advance_cutoff=advance_cutoff)

    @contextmanager
    def _capture_transition(self) -> Iterator[None]:
        """Блокировать старый поток до окончания смены тракта, включая ошибку."""
        with self._detect_lock:
            self._capture_transitions += 1
            self._cancel_detection_locked()
        try:
            yield
        finally:
            with self._detect_lock:
                self._discard_audio_locked()
                self._capture_transitions -= 1

    def _reset_segment_clock_locked(self) -> None:
        self._segment_origin = None
        self._speech_start = None
        self._detection_position = None
        self._recognition_pending.clear()
        self._segment_events.clear()
        if self._segmenter is not None:
            self._segmenter.reset()
        if self._denoise is not None:
            self._denoise.reset()

    @method()
    def voice_context(self, params: JsonObject) -> JsonObject:
        """Apply dialogue/TTS gates without reconfiguring or flushing capture."""
        with self._detect_lock:
            enabled = bool(params.get("enabled", True))
            tts = bool(params.get("tts", False))
            music = enabled and bool(params.get("music", False))
            # При паузе «продолжай» остаётся доступно. Проверка обращения
            # обязательна независимо от состояния проигрывателя.
            music_playing = enabled and bool(params.get("music_playing", music))
            generation = int(_as_float(params.get("generation"), 0.0))
            if "generation" in params and generation < self._music_generation:
                return {"stale": True, "generation": self._music_generation}
            epoch = params.get("render_epoch", self._tts_render_epoch)
            if type(epoch) is not int or not 0 <= epoch <= 2**63 - 1:
                raise ValueError("Неверная эпоха вывода")
            if epoch > self._tts_render_epoch:
                self._tts_render_epoch = epoch
                self._cancel_detection_locked()
            owner = RequestScope(
                session_id=str(params.get("session_id", "")),
                generation=int(_as_float(params.get("request_generation"), 0.0)),
            )
            pending = self._barge_in_pending
            preserve_barge = (
                pending is not None
                and enabled
                and owner.active
                and owner != self._input_scope
                and not self._microphone_muted
                and not self._closing
                and not self._capture_transitions
                and self._capture is self._barge_in_capture
                and getattr(self._capture, "generation", 0) == self._barge_in_capture_generation
                and self._input_scope.session_id == pending["session_id"]
                and self._input_scope.generation == pending["request_generation"]
                and monotonic() - float(pending["created_at"]) <= _MAX_VERIFICATION_SEC
                and self._evicted_through_position < pending["wake_start"]
                and params.get("barge_in_generation") == pending["input_generation"]
                and params.get("barge_in_position") == pending["position"]
                and bool(self._barge_in_status_locked()["available"])
            )
            continuing_barge = (
                self._barge_in_owner.active
                and owner == self._barge_in_owner
                and enabled
                and not self._microphone_muted
                and not self._closing
                and not self._capture_transitions
                and self._capture is self._barge_in_capture
                and getattr(self._capture, "generation", 0) == self._barge_in_capture_generation
                and bool(self._barge_in_status_locked()["available"])
            )
            preserve_audio = preserve_barge or continuing_barge
            if self._barge_in_owner.active and not continuing_barge:
                self._cancel_detection_locked()
            if self._input_scope.active and owner != self._input_scope and not preserve_audio:
                self._discard_audio_locked()
                self._speech_scope = RequestScope()
            self._input_scope = owner
            if not preserve_audio and (
                music != self._music_enabled
                or music_playing != self._music_playing
                or generation != self._music_generation
            ):
                self._wake_revision += 1
                # generation нумерует контексты, включая присвоение scope после
                # wake. Это не разрыв микрофона: AEC ещё выдаёт продолжение
                # команды. Cutoff меняют только реальные шлюзы и смена владельца.
            if tts != self._tts_active or enabled != self._voice_enabled:
                # PTT already discarded the old audio before its activation event.
                if not preserve_audio and (not self._manual_capture or tts):
                    self._discard_audio_locked()
                if tts:
                    self._manual_capture = False
                elif self._tts_active and not preserve_audio:
                    self._blocked_until = monotonic() + 0.6
                elif preserve_audio:
                    self._blocked_until = 0.0
            if not bool(params.get("manual", False)) and not tts:
                self._manual_capture = False
            if generation != self._music_generation:
                self._reset_shortcuts_locked()
            self._voice_enabled = enabled
            self._tts_active = tts
            self._music_enabled = music
            self._music_playing = music_playing
            self._music_generation = generation
            if preserve_barge and pending is not None:
                self._barge_shadow = tts
                self._replay_barge_in_locked(pending)
                if not tts:
                    self._barge_in_owner = RequestScope()
                    self._barge_in_capture = None
            if continuing_barge and not tts:
                self._barge_shadow = False
                self._barge_in_owner = RequestScope()
                self._barge_in_capture = None
            needs_shortcuts = music or (self._voice_stop_enabled_locked() and self._music is None)
        if needs_shortcuts:
            self._ensure_music_detector()
        return {
            "enabled": enabled,
            "music": music,
            "music_playing": music_playing,
            "tts": tts,
            "render_epoch": self._tts_render_epoch,
            "generation": generation,
            "music_ready": self._music is not None,
            "music_error": self._music_error,
            "barge_in_handoff": preserve_barge,
            "session_id": owner.session_id,
            "request_generation": owner.generation,
        }

    def _configure_music(self, params: JsonObject) -> None:
        options = params.get("wake_options")
        model = str(options.get("model_path", "")) if isinstance(options, dict) else ""
        key = (
            model,
            str(params.get("music_model", "")),
            int(_as_float(params.get("sample_rate"), TARGET_SAMPLE_RATE)),
            _gigaam_verifies_openwakeword(params),
        )
        with self._detect_lock:
            if key == self._music_config:
                return
            self._music_config = key
            self._music_revision += 1
            self._wake_revision += 1
            if self._capture is not None:
                self._wake_eligible_from = self._capture.position
            self._music_retry_at = 0.0
            self._gigaam_retry_at = 0.0
            previous, self._music = self._music, None
            self._shortcut_input = None
            self._wake_verifier = None
            self._wake_fallback_verifier = None
        if previous is not None:
            previous.stop()
        # «Стоп» нужен и при выключенном распознавании имени.
        if params.get("mic_mode") != _PTT_ONLY_MODE:
            self._ensure_music_detector()

    @method()
    def wake_verify_result(self, params: JsonObject) -> JsonObject:
        """Deliver a wake-word verification verdict from the shared ``stt_worker``."""
        job_id = str(params.get("job_id", ""))
        with self._remote_wake_lock:
            entry = self._remote_wake_pending.get(job_id)
            if entry is not None:
                event, box = entry
                box.update(params)
                event.set()
        return {"ok": entry is not None}

    def _remote_verify(
        self,
        pcm: bytes,
        phrases: Sequence[str],
        *,
        lookahead_sec: float,
        mode: str,
    ) -> Any:
        from ayris.audio.wake_word.verification import VerifiedWake

        job_id = uuid4().hex
        event = threading.Event()
        box: dict[str, Any] = {}
        with self._remote_wake_lock:
            if self._closing:
                return None
            self._remote_wake_pending[job_id] = (event, box)
        try:
            self.emit(
                "wake_verify_request",
                {
                    "job_id": job_id,
                    "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                    "phrases": list(phrases),
                    "lookahead_sec": float(lookahead_sec),
                    "mode": mode,
                },
            )
            if not event.wait(timeout=8.0) or box.get("cancelled") or not box.get("verified"):
                return None
            return VerifiedWake(
                phrase=str(box.get("phrase", "")),
                confidence=float(box.get("confidence", 0.0)),
                start=float(box.get("start", 0.0)),
                end=float(box.get("end", 0.0)),
            )
        finally:
            with self._remote_wake_lock:
                self._remote_wake_pending.pop(job_id, None)

    def _ensure_music_detector(self) -> None:
        with self._detect_lock:
            params = dict(self.params)
            gigaam_primary = _gigaam_verifies_openwakeword(params)
            now = monotonic()
            need_music = self._music is None and now >= self._music_retry_at
            need_gigaam = (
                gigaam_primary and self._wake_verifier is None and now >= self._gigaam_retry_at
            )
            if not (need_music or need_gigaam) or self._music_loading or self._closing:
                return
            self._music_loading = True
            revision = self._music_revision

        def load_gigaam() -> WakeVerifier | None:
            model = _wake_verifier_model_path(params)
            if params.get("shared_gigaam_verifier") is True and model is not None:
                from ayris.audio.wake_word.verification import RemoteWakeVerifier

                return RemoteWakeVerifier(self._remote_verify)
            if model is None:
                return None
            from ayris.audio.wake_word.verification import GigaAmWakeVerifier

            try:
                return GigaAmWakeVerifier.load(model)
            except Exception:
                self.log.exception("GigaAM для проверки слова активации недоступен")
                return None

        def load() -> None:
            from ayris.audio.music_commands import MUSIC_PHRASES
            from ayris.audio.wake_word.vosk_music import VoskMusicEngine

            detector: WakeWordDetector | None = None
            fatal_music_error = False
            try:
                if need_gigaam:
                    verifier = load_gigaam()
                    with self._detect_lock:
                        if self._closing or revision != self._music_revision:
                            return
                        self._wake_verifier = verifier
                        if verifier is not None:
                            self.log.info("Проверка слова активации OpenWakeWord: GigaAM")
                if not need_music:
                    return
                model = _music_model_path(params)
                if model is None:
                    with self._detect_lock:
                        if revision == self._music_revision:
                            self._music_error = "Для «Стоп» и музыкальных команд нужна модель Vosk."
                    self.log.warning(
                        "«Стоп» и музыкальные команды недоступны: Vosk не найден в %s",
                        get_paths().stt_models_dir,
                    )
                    return
                from ayris.core.paths import ensure_native_dir, native_path_problem

                opened_model = ensure_native_dir(model)
                if opened_model is None:
                    err = native_path_problem(model, what="модель распознавания")
                    fatal_music_error = True
                    with self._detect_lock:
                        if revision == self._music_revision:
                            self._music_error = err
                    self.log.warning(
                        "«Стоп» и музыкальные команды отключены до смены пути модели "
                        "(повторные попытки каждые 30 с остановлены): %s",
                        err,
                    )
                    return
                if opened_model != str(model):
                    self.log.info(
                        "Vosk: используется ASCII-ссылка %s для %s",
                        opened_model,
                        model,
                    )
                engine = VoskMusicEngine()
                detector = WakeWordDetector(
                    WakeWordSettings(
                        engine="vosk_music",
                        debounce_ms=800,
                        phrases=tuple(
                            WakePhrase(text=p, sensitivity=0.5) for p in sorted(MUSIC_PHRASES)
                        ),
                        source_rate=int(_as_float(params.get("sample_rate"), TARGET_SAMPLE_RATE)),
                        options={"model_path": opened_model},
                    ),
                    callbacks=WakeWordCallbacks(
                        on_detected=lambda detection: self._on_music(detection, revision=revision),
                        on_error=self._on_wake_error,
                    ),
                    engine=engine,
                    own_engine=True,
                )
                detector.start()
                if not detector.stats.loaded:
                    err = detector.stats.error
                    fatal_music_error = (
                        "cannot open a non-ASCII model path" in err or "не из латиницы" in err
                    )
                    with self._detect_lock:
                        if revision == self._music_revision:
                            self._music_error = err
                    if fatal_music_error:
                        self.log.warning(
                            "«Стоп» и музыкальные команды отключены до смены пути модели "
                            "(повторные попытки каждые 30 с остановлены): %s",
                            err,
                        )
                    return
                verifier = fallback_verifier = None
                if not gigaam_primary:
                    verifier = engine.wake_verifier()
                    fallback_verifier = load_gigaam()
                with self._detect_lock:
                    if not self._closing and revision == self._music_revision:
                        detector.reset()
                        self._music = detector
                        if not gigaam_primary:
                            self._wake_verifier = verifier
                            self._wake_fallback_verifier = fallback_verifier
                        self._music_error = ""
                        self.log.info(
                            "Проверка слова активации: %s; музыкальные команды: Vosk (%s)",
                            type(self._wake_verifier).__name__,
                            model,
                        )
                        detector = None
            except Exception:
                with self._detect_lock:
                    if revision == self._music_revision:
                        self._music_error = "Не удалось загрузить распознавание музыкальных команд."
                self.log.exception("ошибка загрузки проверки слова активации и музыкальных команд")
            finally:
                if detector is not None:
                    detector.stop()
                with self._detect_lock:
                    self._music_loading = False
                    stale = revision != self._music_revision
                    if stale:
                        self._music_retry_at = 0.0
                        self._gigaam_retry_at = 0.0
                    else:
                        retry_ts = monotonic() + 30.0
                        if need_music:
                            self._music_retry_at = float("inf") if fatal_music_error else retry_ts
                        if need_gigaam and self._wake_verifier is None:
                            self._gigaam_retry_at = retry_ts
                if stale:
                    self._ensure_music_detector()

        threading.Thread(target=load, name="ayris-music-load", daemon=True).start()

    def _on_wake_error(self, error: AyrisError) -> None:
        """Record a wake word failure without taking capture down with it."""
        self.log.warning("слово активации: %s", error.technical)

    def _on_speech_started(self, start: SpeechStart) -> None:
        """Forward a confirmed onset."""
        capture = self._capture
        self._speech_start = start
        settings = self._segmenter.settings if self._segmenter is not None else SegmenterSettings()
        self._speech_scope = self._input_scope
        if self._barge_shadow and not self._barge_in_owner.active:
            return
        self.emit(
            "speech_started",
            {
                "frame_index": start.frame_index,
                "monotonic_ns": perf_counter_ns(),
                "pre_roll_ms": start.pre_roll_ms,
                "position": capture.position if capture is not None else 0,
                "endpoint_profile": settings.profile,
                "recording_timeout_sec": (settings.max_utterance_ms + settings.silence_ms) / 1000,
                "input_generation": self._music_generation,
            },
            scope=self._speech_scope,
        )

    def _speech_start_position(self) -> int | None:
        if self._speech_start is None or self._segment_origin is None or self._segmenter is None:
            return None
        vad = self._segmenter.vad.settings
        return (
            self._segment_origin
            + self._speech_start.frame_index * vad.sample_rate * vad.frame_ms // 1000
        )

    def _on_speech_ended(self, segment: SpeechSegment) -> None:
        """Forward a finished phrase, keeping its audio here.

        The PCM is deliberately left out of the event: a rejected segment is
        never asked for, and an accepted one is fetched once by whoever is going
        to recognise it.  Pushing every phrase across the pipe would double the
        cost of a wake word that did not match.
        """
        owner = self._speech_scope if self._speech_scope.active else self._input_scope
        self._speech_start = None
        self._segment_id += 1
        if segment.accepted:
            self._last_segment = segment
            self._last_segment_id = self._segment_id
        if segment.accepted or segment.reason is EndReason.TOO_SHORT:
            # Короткая часть проверенной цепочки может быть первым словом команды.
            # Самостоятельно она по-прежнему не отправляется в STT.
            self._segments[self._segment_id] = segment
            self._segment_scopes[self._segment_id] = owner
        after_wake = segment.accepted and monotonic() <= self._listen_until
        if after_wake:
            # One activation, one phrase.  Leaving the window open would make
            # the next sentence in the room look addressed to the assistant.
            self._listen_until = 0.0
        capture = self._capture
        event: JsonObject = {
            "frame_index": segment.frame_index,
            "monotonic_ns": perf_counter_ns(),
            "endpoint_silence_ms": segment.endpoint_silence_ms,
            "duration_ms": segment.duration_ms,
            "speech_ms": segment.speech_ms,
            "pre_roll_ms": segment.pre_roll_ms,
            "reason": segment.reason.value,
            "accepted": segment.accepted,
            "after_wake": after_wake,
            "frames": segment.frames,
            "position": capture.position if capture is not None else 0,
            "segment_id": self._segment_id,
            "endpoint_profile": segment.profile,
            "max_utterance_ms": segment.max_utterance_ms,
            "input_generation": self._music_generation,
        }
        if self._segment_origin is not None and self._segmenter is not None:
            frame_samples = segment.sample_rate * self._segmenter.vad.settings.frame_ms // 1000
            start_position = self._segment_origin + segment.frame_index * frame_samples
            event["start_position"] = start_position
            event["end_position"] = start_position + segment.frames
        self._segment_events[self._segment_id] = event
        while (
            len(self._segment_events) > _MAX_CACHED_SEGMENTS
            or sum(item.frames / item.sample_rate for item in self._segments.values())
            > _MAX_CACHED_AUDIO_SEC
        ):
            old_id = next(iter(self._segment_events))
            old_event = self._segment_events[old_id]
            self._evicted_through_position = max(
                self._evicted_through_position,
                int(_as_float(old_event.get("end_position"), -1)),
            )
            self._drop_segment_locked(old_id)
        if self._barge_shadow and not self._barge_in_owner.active:
            return
        self.emit(
            "speech_ended",
            event,
            scope=owner,
        )

    def _on_state(self, state: CaptureState, detail: str) -> None:
        """Forward a state transition."""
        if state is not CaptureState.RUNNING:
            with self._detect_lock:
                self._cancel_detection_locked()
        self.emit("state", {"state": state.value, "detail": detail})

    def _on_devices(self, change: DeviceChange) -> None:
        """Forward an appeared/disappeared device."""
        self.emit(
            "devices",
            {
                "added": [device.label for device in change.added],
                "removed": [device.label for device in change.removed],
                "default_changed": change.default_changed,
            },
        )

    # -------------------------------------------------------------- control

    @method()
    def start(self, _params: JsonObject) -> JsonObject:
        """Open the device and begin capturing."""
        self._require().start()
        return self.status({})

    @method()
    def stop(self, _params: JsonObject) -> JsonObject:
        """Stop capturing and release the device."""
        with self._capture_transition():
            self._require().stop()
        return self.status({})

    @method()
    def pause(self, params: JsonObject) -> JsonObject:
        """Release the device but keep the buffered audio."""
        with self._capture_transition():
            self._require().pause(str(params.get("reason", "")))
        return self.status({})

    @method()
    def resume(self, _params: JsonObject) -> JsonObject:
        """Re-open the device after ``pause``."""
        self._require().resume()
        return self.status({})

    @method()
    def mute(self, params: JsonObject) -> JsonObject:
        """Mute or unmute the microphone in software.

        Args:
            params: ``muted`` (default ``True``).
        """
        capture = self._require()
        muted = bool(params.get("muted", True))
        with self._detect_lock:
            if muted != self._microphone_muted:
                self._microphone_muted = muted
                self._cancel_detection_locked()
        # Capture can emit state while holding its own lock. Do not invert that
        # lock order by holding detect_lock across a capture control operation.
        capture.mute(muted)
        return self.status({})

    @method()
    def set_device(self, params: JsonObject) -> JsonObject:
        """Switch to another microphone without restarting the worker.

        Args:
            params: ``device`` - identifier or name; empty means the system
                default.
        """
        capture = self._require()
        device = str(params.get("device", ""))
        if device != capture.settings.device:
            with self._capture_transition():
                self._acoustic_acceptance.revoke()
                self._diagnostic_until = 0.0
                try:
                    capture.set_device(device)
                finally:
                    self.params["device"] = capture.settings.device
        return self.status({})

    @method()
    def set_gain(self, params: JsonObject) -> JsonObject:
        """Change the software gain.

        Args:
            params: ``gain`` - linear factor, ``1.0`` for unity.
        """
        capture = self._require()
        gain = _as_float(params.get("gain"), 1.0)
        if gain != capture.settings.gain:
            with self._capture_transition():
                self._acoustic_acceptance.revoke()
                self._diagnostic_until = 0.0
                try:
                    capture.set_gain(gain)
                finally:
                    self.params["gain"] = capture.settings.gain
        return self.status({})

    # ----------------------------------------------------------------- data

    @method()
    def devices(self, params: JsonObject) -> JsonObject:
        """List input devices.

        Args:
            params: ``rescan`` - re-scan the hardware first.  Ignored while a
                stream is open, because re-initialising PortAudio would kill it.
        """
        capture = self._require()
        found = capture.devices(rescan=bool(params.get("rescan", False)))
        current = capture.device
        return {
            "devices": [_describe(device) for device in found],
            "current": current.id if current else "",
        }

    @method()
    def status(self, _params: JsonObject) -> JsonObject:
        """Everything DevTools shows about capture."""
        capture = self._capture
        with self._detect_lock:
            barge_status = self._barge_in_status_locked()
            aec_status = self._aec.status()
            routes = self._aec.route_context()
            aec_status["physical_acceptance"] = self._acoustic_acceptance.permits(
                aec_status, routes
            )
            aec_status["routes"] = routes
            aec_status["config_digest"] = config_digest(self.params)
            aec_status["diagnostic"] = perf_counter() < self._diagnostic_until
        if capture is None:
            return {
                "state": CaptureState.STOPPED.value,
                "running": False,
                "aec": aec_status,
                "barge_in": barge_status,
            }
        stats = capture.stats()
        return {
            "state": stats.state.value,
            "running": stats.state is CaptureState.RUNNING,
            "device": stats.device_id,
            "device_name": stats.device_name,
            "device_sample_rate": stats.device_sample_rate,
            "device_channels": stats.device_channels,
            "sample_rate": capture.settings.sample_rate,
            "muted": stats.muted,
            "recording": stats.recording,
            "frames": stats.frames,
            "dropped_blocks": stats.dropped_blocks,
            "overflows": stats.overflows,
            "buffered_ms": stats.buffered_ms,
            "rms": round(stats.level.rms, 4),
            "peak": round(stats.level.peak, 4),
            "rms_dbfs": round(stats.level.rms_db, 1),
            "input_rms": round(stats.input_level.rms, 7),
            "input_peak": round(stats.input_level.peak, 7),
            "input_rms_dbfs": round(stats.input_level.rms_db, 1),
            "input_silence_ms": stats.input_silence_ms,
            "position": capture.position,
            "capture_generation": capture.generation,
            "aec": aec_status,
            "barge_in": barge_status,
        }

    @method()
    def read(self, params: JsonObject) -> JsonObject:
        """Return captured audio.

        Two modes, because consumers come in two shapes.  A one-shot consumer
        asks for the last ``ms`` milliseconds; a streaming one passes the
        ``position`` from its previous answer and gets everything since, plus
        the count of frames it was too slow to collect.

        Args:
            params: ``ms`` (default :data:`~ayris.audio.ring_buffer.DEFAULT_PRE_ROLL_MS`)
                or ``position``.

        Returns:
            ``pcm`` as little-endian ``int16`` mono bytes, with the rate and the
            position to continue from.
        """
        capture = self._require()
        rate = capture.settings.sample_rate
        if "position" in params:
            limit = capture.buffer.frames_for_ms(MAX_READ_MS)
            read = capture.read_from(int(params["position"]), max_frames=limit)
            return {
                "pcm": read.pcm,
                "sample_rate": rate,
                "frames": read.frames,
                "position": read.position,
                "dropped": read.dropped,
            }
        ms = min(_as_float(params.get("ms"), float(DEFAULT_PRE_ROLL_MS)), float(MAX_READ_MS))
        pcm = capture.read_recent(ms)
        return {
            "pcm": pcm,
            "sample_rate": rate,
            "frames": len(pcm) // 2,
            "position": capture.position,
            "dropped": 0,
        }

    # ------------------------------------------------------------ debugging

    @method()
    def dump_wav(self, params: JsonObject) -> JsonObject:
        """Write the tail of the ring buffer to a WAV file.

        The DevTools button behind "что услышал микрофон": the fastest way to
        tell a dead microphone from a wake word that simply did not match.

        Args:
            params: ``path`` (default ``<cache>/audio/capture_<n>.wav``) and
                ``ms`` (default: the whole buffer).
        """
        capture = self._require()
        path = self._dump_path(params, "capture")
        ms = params.get("ms")
        written = capture.dump_wav(path, int(ms) if ms is not None else None)
        return {"path": str(written), "bytes": written.stat().st_size}

    @method()
    def record(self, params: JsonObject) -> JsonObject:
        """Start or stop recording captured audio to a WAV file.

        Unlike :meth:`dump_wav` this follows the stream, which is what
        collecting wake word samples needs.

        Args:
            params: ``enabled`` (default ``True``), ``path``, ``pre_roll_ms``;
                optional ``input_path`` records the same frames before AEC/gain.
        """
        capture = self._require()
        if not bool(params.get("enabled", True)):
            stopped = capture.stop_recording()
            return {
                "recording": False,
                "path": str(stopped) if stopped else "",
                "timing_path": str(stopped.with_suffix(".timing.json")) if stopped else "",
            }
        path = capture.start_recording(
            self._dump_path(params, "record"),
            pre_roll_ms=int(_as_float(params.get("pre_roll_ms"), 0.0)),
            input_path=(
                self._dump_path({"path": params["input_path"]}, "record-input")
                if params.get("input_path")
                else None
            ),
        )
        return {"recording": True, "path": str(path)}

    # ------------------------------------------------------------ detection

    @method()
    def endpoint(self, params: JsonObject) -> JsonObject:
        """Согласованный снимок порогов; повтор применения не перезапускает захват."""
        with self._detect_lock:
            segmenter = self._segmenter
            if segmenter is None:
                return {"running": False}
            if params:
                profile = params.get("endpoint_profile")
                silence = params.get("silence_ms")
                maximum = params.get("max_utterance_sec")
                if (
                    profile not in ("command", "normal", "dictation", "custom")
                    or type(silence) is not int
                    or not 200 <= silence <= 5000
                    or not isinstance(maximum, int | float)
                    or isinstance(maximum, bool)
                    or not 2 <= maximum <= 120
                ):
                    raise ValueError("invalid endpoint settings")
                rules = endpoint_rules(str(profile), silence_ms=silence, max_utterance_sec=maximum)
                updated = {
                    **self.params,
                    "endpoint_profile": str(profile),
                    "silence_ms": silence,
                    "max_utterance_sec": maximum,
                }
                if config_digest(updated) != config_digest(self.params):
                    self._acoustic_acceptance.revoke()
                    self._diagnostic_until = 0.0
                segmenter.configure_endpoint(
                    replace(
                        segmenter.settings,
                        profile=rules.profile,
                        silence_ms=rules.silence_ms,
                        tail_ms=rules.silence_ms,
                        min_speech_ms=rules.min_speech_ms,
                        max_utterance_ms=rules.max_utterance_ms,
                        reject_on_limit=True,
                    )
                )
                # Следующая настройка захвата должна сохранить подтверждённый
                # профиль, даже если предыдущее полное configure не удалось.
                self.params.update(
                    endpoint_profile=str(profile),
                    silence_ms=silence,
                    max_utterance_sec=maximum,
                )

            def snapshot(settings: SegmenterSettings) -> JsonObject:
                return {
                    "profile": settings.profile,
                    "silence_ms": settings.silence_ms,
                    "min_speech_ms": settings.min_speech_ms,
                    "max_utterance_ms": settings.max_utterance_ms,
                }

            return {
                "running": not self._closing,
                "actual": snapshot(segmenter.settings),
                "pending": (
                    snapshot(segmenter.pending_settings) if segmenter.pending_settings else None
                ),
            }

    @method()
    def vad(self, _params: JsonObject) -> JsonObject:
        """Everything the settings window shows about detection.

        The two halves answer different questions.  ``gate_db`` versus the level
        meter explains *why* a phrase was or was not heard; ``avg_ms`` and
        ``fallback`` explain what the machine is actually running, which is the
        first thing to check when detection works on one computer and not on
        another.
        """
        segmenter = self._segmenter
        denoiser = self._denoise
        if segmenter is None or denoiser is None:
            return {"running": False}
        stats = segmenter.stats
        settings = segmenter.vad.settings
        denoise = denoiser.stats
        return {
            "running": True,
            "engine": segmenter.vad.engine,
            "aggressiveness": settings.aggressiveness,
            "threshold": settings.threshold,
            "noise_floor_db": settings.noise_floor_db,
            "gate_db": segmenter.vad.gate_db,
            "frame_ms": settings.frame_ms,
            "state": stats.state.value,
            "is_speech": segmenter.is_speech,
            "frames": stats.frames,
            "speech_frames": stats.speech_frames,
            "speech_ratio": round(stats.speech_ratio, 3),
            "segments": stats.segments,
            "rejected": stats.rejected,
            "truncated": stats.truncated,
            "current_ms": stats.current_ms,
            "silence_ms": segmenter.settings.silence_ms,
            "min_speech_ms": segmenter.settings.min_speech_ms,
            "max_utterance_ms": segmenter.settings.max_utterance_ms,
            "endpoint_profile": segmenter.settings.profile,
            "pending_endpoint_profile": (
                segmenter.pending_settings.profile if segmenter.pending_settings is not None else ""
            ),
            "denoise": {
                "mode": denoise.mode.value,
                "engine": denoise.engine.value,
                "fallback": denoise.fallback,
                "latency_ms": round(denoise.latency_ms, 1),
                "avg_ms": round(denoise.avg_ms, 3),
                "max_ms": round(denoise.max_ms, 3),
                "realtime_factor": round(denoise.realtime_factor, 3),
                "reduction_db": round(denoise.reduction_db, 1),
            },
        }

    @method()
    def wake_test(self, params: JsonObject) -> JsonObject:
        """Keep test detections out of the conversation while the settings tab is open."""
        enabled = params.get("enabled") is True
        capture = self._capture
        if enabled:
            status = self.wake({})
            if capture is None or not capture.detection_ready or not self._voice_enabled:
                return {"active": False, "error": "Нет сигнала с микрофона."}
            if not status.get("enabled") or not status.get("verification_required"):
                return {"active": False, "error": "Включите активацию голосом в настройках."}
            if not status.get("running") or not status.get("loaded"):
                return {
                    "active": False,
                    "error": status.get("error") or "Детектор слова активации ещё не готов.",
                }
        with self._detect_lock:
            now = monotonic()
            if enabled != (now < self._wake_test_until):
                self._wake_revision += 1
            self._wake_test_until = now + _WAKE_TEST_LEASE_SEC if enabled else 0.0
        return {"active": enabled}

    @method()
    def wake(self, _params: JsonObject) -> JsonObject:
        """Everything the settings window shows about the wake word.

        The counters are the point.  ``below_threshold`` and ``debounced`` split
        the detections that did not become activations by reason, which is what
        makes the sensitivity slider usable: "it never triggers" and "it
        triggers twice per phrase" look identical from outside and need opposite
        corrections.  ``rate_per_min`` puts the rejections in the unit a user
        actually perceives - how often the assistant twitched during a call.

        ``avg_ms`` and ``dropped`` answer the other question: whether the
        machine can run the model at all.  A non-zero ``dropped`` means audio
        never reached the engine, and no amount of tuning will help.
        """
        detector = self._wake
        if detector is None:
            return {"running": False, "enabled": False}
        stats = detector.stats
        with self._detect_lock:
            verifier = self._wake_verifier
            verification_required = detector.settings.enabled
            verification_error = ""
            verification_phrases: tuple[str, ...] = ()
            if verifier is None:
                verification_error = self._music_error or (
                    "Проверка слова активации загружается."
                    if self._music_loading
                    else "Проверка слова активации недоступна."
                )
                if _gigaam_verifies_openwakeword(self.params):
                    verification_error = (
                        "Проверка слова активации GigaAM загружается."
                        if self._music_loading
                        else "Для проверки слова активации нужна рабочая модель GigaAM CTC."
                    )
            else:
                try:
                    verification_phrases = verifier.phrases(detector.phrases)
                    if not verification_phrases and self._wake_fallback_verifier is not None:
                        verifier = self._wake_fallback_verifier
                        verification_phrases = verifier.phrases(detector.phrases)
                except Exception:
                    verification_error = "Не удалось проверить словарь слова активации."
                if not verification_phrases and not verification_error:
                    verification_error = "Проверка не поддерживает настроенные слова активации."
            verification_ready = bool(verification_phrases)
        return {
            "running": stats.running,
            "enabled": True,
            "engine": stats.engine,
            "loaded": stats.loaded and (not verification_required or verification_ready),
            "error": stats.error or (verification_error if verification_required else ""),
            "detector_loaded": stats.loaded,
            "verification_required": verification_required,
            "verification_ready": verification_ready,
            "verification_error": verification_error,
            "verification_engine": type(verifier).__name__ if verifier is not None else "",
            "verification_fallback_engine": (
                type(self._wake_fallback_verifier).__name__
                if self._wake_fallback_verifier is not None
                else ""
            ),
            "verification_lookahead_ms": (
                round(getattr(verifier, "lookahead_sec", 0.0) * 1000) if verifier is not None else 0
            ),
            "verification_phrases": list(verification_phrases),
            "phrases": [
                {
                    "phrase": phrase.text,
                    "sensitivity": round(phrase.sensitivity, 3),
                    "threshold": round(phrase.threshold, 3),
                    "enabled": phrase.enabled,
                }
                for phrase in detector.phrases
            ],
            "debounce_ms": int(detector.settings.debounce_sec * 1000.0),
            "listen_window_sec": self._listen_window_sec,
            "listening": monotonic() <= self._listen_until,
            "frames": stats.frames,
            "audio_sec": stats.audio_sec,
            "candidates": stats.candidates,
            "fired": stats.fired,
            "manual": stats.manual,
            "below_threshold": stats.below_threshold,
            "debounced": stats.debounced,
            "rejected": stats.rejected,
            "rate_per_min": round(stats.false_positive_rate, 2),
            "dropped": stats.dropped,
            "errors": stats.errors,
            "last_phrase": stats.last_phrase,
            "last_score": stats.last_score,
            "last_fired_sec": stats.last_fired_sec,
            "avg_ms": stats.avg_ms,
            "max_ms": stats.max_ms,
            "fired_by_phrase": dict(stats.fired_by_phrase),
            "rejected_by_phrase": dict(stats.rejected_by_phrase),
        }

    @method()
    def trigger_manual(self, params: JsonObject) -> JsonObject:
        """Activate the assistant without the microphone: Push-to-Talk.

        The global hotkey that calls this is task 37.  What lives here is the
        path it uses, and the point of having it is that the path is the same
        one a spoken activation takes: the same ``wake_word`` event, the same
        listening window, the same counters.  A caller downstream cannot tell
        the difference except by the ``manual`` flag, which is exactly what
        makes the hybrid microphone mode work.

        Works in every microphone mode, including ``ptt``, where no engine is
        loaded at all - which is the whole reason the detector is built even
        when the wake word is switched off.

        Args:
            params: ``source`` - what triggered it, for the log.

        Returns:
            The activation that was published.
        """
        source = str(params.get("source", "hotkey"))
        with self._detect_lock:
            detector = self._wake
            if detector is None:
                raise AudioError(
                    "wake word detector is not initialised",
                    user_message="Захват звука ещё не запущен.",
                )
            if self._closing or self._capture_transitions or self._microphone_muted:
                raise AudioError(
                    "audio input is unavailable during manual activation",
                    user_message="Микрофон сейчас недоступен. Повторите после его подключения.",
                )
            self._discard_audio_locked()
            self._manual_capture = True
            self._blocked_until = 0.0
            # Callback синхронный: смена capture не может вклиниться между
            # очисткой старого PCM и началом новой PTT-сессии.
            detection = detector.trigger_manual(source)
        return {
            "phrase": detection.phrase,
            "score": detection.score,
            "source": source,
            "listening": True,
        }

    @method()
    def wake_phrases(self, params: JsonObject) -> JsonObject:
        """Add, remove or retune a variant of the wake word while listening.

        Changing sensitivity has to work on a live stream: a user tunes it by
        saying the word and watching whether anything happens, and a change that
        restarted capture would make that impossible to judge.

        Args:
            params: ``action`` - ``add``, ``remove``, ``sensitivity`` or
                ``list``; ``phrase`` - the variant; ``sensitivity`` - 0.0-1.0
                for ``add`` and ``sensitivity``.

        Returns:
            The resulting list, in the same shape :meth:`wake` reports.

        Raises:
            AudioError: If the worker has no detector, or the action is unknown.
        """
        with self._detect_lock:
            detector = self._wake
            if detector is None:
                raise AudioError(
                    "wake word detector is not initialised",
                    user_message="Захват звука ещё не запущен.",
                )
            action = str(params.get("action", "list"))
            text = str(params.get("phrase", ""))
            before = detector.phrases
            changed = True
            if action in {"add", "remove", "sensitivity"}:
                self._wake_revision += 1
            try:
                if action == "add":
                    detector.add_phrase(
                        WakePhrase(
                            text=text,
                            sensitivity=_as_float(params.get("sensitivity"), DEFAULT_SENSITIVITY),
                            engine_model=str(params.get("model", "")),
                        )
                    )
                elif action == "remove":
                    changed = detector.remove_phrase(text)
                elif action == "sensitivity":
                    changed = detector.set_sensitivity(
                        text, _as_float(params.get("sensitivity"), DEFAULT_SENSITIVITY)
                    )
                elif action != "list":
                    raise AudioError(
                        f"unknown wake phrase action {action!r}",
                        user_message="Неизвестное действие со словом активации.",
                    )
            finally:
                if detector.phrases != before:
                    self._acoustic_acceptance.revoke()
                    self._diagnostic_until = 0.0
                    self.params["wake_phrases"] = [
                        {
                            "phrase": phrase.text,
                            "sensitivity": phrase.sensitivity,
                            "model": phrase.engine_model,
                        }
                        for phrase in detector.phrases
                        if phrase.enabled
                    ]
            return {
                "changed": changed,
                "phrases": [
                    {
                        "phrase": phrase.text,
                        "sensitivity": round(phrase.sensitivity, 3),
                        "threshold": round(phrase.threshold, 3),
                        "enabled": phrase.enabled,
                    }
                    for phrase in detector.phrases
                ],
            }

    @method()
    def cleanup_scope(self, _params: JsonObject) -> JsonObject:
        """Удалить записи только отменённой реплики, сохранив текущий захват."""
        scope = current_scope()
        with self._detect_lock:
            ids = [
                key
                for key, owner in self._segment_scopes.items()
                if not scope.active or owner == scope
            ]
            for key in ids:
                self._drop_segment_locked(key)
            if not scope.active or scope == self._input_scope:
                self._input_scope = RequestScope()
                self._speech_scope = RequestScope()
                self._listen_until = 0.0
                self._discard_audio_locked()
        return {"released": len(ids)}

    def _drop_segment_locked(self, segment_id: int) -> None:
        self._segments.pop(segment_id, None)
        self._segment_scopes.pop(segment_id, None)
        self._segment_events.pop(segment_id, None)
        if segment_id == self._last_segment_id:
            self._last_segment = None
            self._last_segment_id = 0

    @method()
    def segment(self, params: JsonObject) -> JsonObject:
        """Return the audio of the last accepted phrase.

        Args:
            params: ``keep`` - leave the segment available for another caller.
                The default consumes it, so that a recogniser polling after a
                restart cannot pick up a phrase from before it.

        Returns:
            ``pcm`` with its metadata, or ``available: False`` when nothing has
            been detected yet.
        """
        with self._detect_lock:
            segment_id = int(_as_float(params.get("segment_id"), 0))
            explicit_id = bool(segment_id)
            segment_id = segment_id or self._last_segment_id
            segment = self._segments.get(segment_id)
            owner = self._segment_scopes.get(segment_id, RequestScope())
            requested = current_scope()
            if owner != requested and (
                owner.active or not explicit_id or requested != self._input_scope
            ):
                return {"available": False, "pcm": b"", "sample_rate": TARGET_SAMPLE_RATE}
            if segment is None:
                return {"available": False, "pcm": b"", "sample_rate": TARGET_SAMPLE_RATE}
            if not bool(params.get("keep", False)):
                self._drop_segment_locked(segment_id)
        return {
            "available": True,
            "pcm": segment.pcm,
            "sample_rate": segment.sample_rate,
            "frames": segment.frames,
            "frame_index": segment.frame_index,
            "duration_ms": segment.duration_ms,
            "speech_ms": segment.speech_ms,
            "pre_roll_ms": segment.pre_roll_ms,
            "reason": segment.reason.value,
        }

    @method()
    def calibrate(self, params: JsonObject) -> JsonObject:
        """Measure the room and propose settings, one stage per call.

        Nothing here blocks: the audio is already in the ring buffer, so a stage
        reads backwards over the last few seconds.  The caller drives the
        prompts - show "помолчите", wait, call ``silence``; show "скажите
        фразу", wait, call ``phrase`` - which keeps the GUI responsive and lets
        a user who coughed simply repeat a stage.

        Args:
            params: ``stage`` - ``silence``, ``phrase``, ``report`` or
                ``reset``; ``seconds`` - how far back to read.

        Returns:
            For ``silence``: the measured floor.  For ``phrase`` and ``report``:
            the full report from :func:`~ayris.audio.calibration.calibrate_pcm`.

        Raises:
            AudioError: When ``phrase`` or ``report`` is asked for before
                ``silence`` - the floor is what every threshold hangs off, and
                guessing it would make the report a fiction.
        """
        capture = self._require()
        stage = str(params.get("stage", "silence"))
        if stage == "reset":
            self._calibration_noise = b""
            return {"stage": stage, "ready": False}
        if stage == "silence":
            seconds = _as_float(params.get("seconds"), DEFAULT_SILENCE_SEC)
            self._calibration_noise = capture.read_recent(seconds * 1000.0)
            report = self._calibration_report(capture, None)
            return {"stage": stage, "ready": True, **report.as_dict()}
        if not self._calibration_noise:
            raise AudioError(
                "calibration: silence stage has not run",
                user_message="Сначала измерьте уровень тишины.",
            )
        if stage == "report":
            return {
                "stage": stage,
                "ready": True,
                **self._calibration_report(capture, None).as_dict(),
            }
        if stage != "phrase":
            raise AudioError(
                f"unknown calibration stage {stage!r}",
                user_message="Неизвестный этап калибровки.",
            )
        seconds = _as_float(params.get("seconds"), DEFAULT_PHRASE_SEC)
        spoken = capture.read_recent(seconds * 1000.0)
        return {
            "stage": stage,
            "ready": True,
            **self._calibration_report(capture, spoken).as_dict(),
        }

    def _calibration_report(self, capture: AudioCapture, phrase: bytes | None) -> CalibrationReport:
        """Analyse the recorded stages against the settings currently in force."""
        segmenter = self._segmenter
        denoiser = self._denoise
        return calibrate_pcm(
            self._calibration_noise,
            phrase,
            sample_rate=capture.settings.sample_rate,
            vad_settings=segmenter.vad.settings if segmenter is not None else None,
            segmenter_settings=segmenter.settings if segmenter is not None else None,
            base_gain=capture.settings.gain,
            base_denoise=(denoiser.settings.mode if denoiser is not None else DenoiseMode.RNNOISE),
        )

    # -------------------------------------------------------------- helpers

    def _build_detection(self, params: JsonObject) -> None:
        """Create the denoiser and the segmenter for ``params``."""
        with self._detect_lock:
            self._denoise = DenoiseStream(_denoise_settings_from_params(params))
            self._segmenter = Segmenter(
                _segmenter_settings_from_params(params),
                _vad_settings_from_params(params),
                callbacks=SegmenterCallbacks(
                    on_speech_started=self._on_speech_started,
                    on_speech_ended=self._on_speech_ended,
                ),
            )
            self._reset_segment_clock_locked()

    def _configure_detection(self, params: JsonObject) -> None:
        """Apply new thresholds to the running detector."""
        with self._detect_lock:
            if self._denoise is None or self._segmenter is None:
                self._build_detection(params)
                return
            vad = _vad_settings_from_params(params)
            denoise = _denoise_settings_from_params(params)
            endpoint = _segmenter_settings_from_params(params)
            if vad == self._segmenter.vad.settings and denoise == self._denoise.settings:
                self._segmenter.configure_endpoint(endpoint)
                return
            self._cancel_detection_locked()
            self._segmenter.configure(endpoint, vad)
            self._denoise.configure(denoise)

    def _build_wake(self, params: JsonObject) -> None:
        """Create the wake word detector for ``params`` and start it.

        Built even when the wake word is switched off, because Push-to-Talk goes
        through the same object: :meth:`trigger_manual` has to work in the
        ``ptt`` microphone mode, where no engine is ever loaded.
        """
        self._listen_window_sec = _as_float(
            params.get("listen_window_sec"), _DEFAULT_LISTEN_WINDOW_SEC
        )
        self._listen_until = 0.0
        detector = WakeWordDetector(
            _wake_settings_from_params(params),
            callbacks=WakeWordCallbacks(
                on_detected=self._queue_wake,
                on_error=self._on_wake_error,
            ),
        )
        self._wake = detector
        detector.start()

    def _configure_wake(self, params: JsonObject) -> None:
        """Apply new wake word settings to the running detector.

        Delegated to :meth:`~ayris.audio.wake_word.WakeWordDetector.configure`,
        which decides for itself whether the change needs the model reloaded: a
        moved sensitivity slider must not interrupt the stream the user is
        testing it on.
        """
        with self._detect_lock:
            self._listen_window_sec = _as_float(
                params.get("listen_window_sec"), _DEFAULT_LISTEN_WINDOW_SEC
            )
            if self._wake is None:
                self._build_wake(params)
                return
            settings = _wake_settings_from_params(params)
            if settings != self._wake.settings:
                self._wake_revision += 1
                self._wake.configure(settings)

    def _require(self) -> AudioCapture:
        """Return the capture pipeline.

        Raises:
            AudioError: If a method is called before ``on_start``, which means
                the worker is being driven out of order.
        """
        if self._capture is None:
            raise AudioError(
                "audio capture is not initialised",
                user_message="Захват звука ещё не запущен.",
            )
        return self._capture

    def _dump_path(self, params: JsonObject, prefix: str) -> Path:
        """Resolve the destination of a debug recording."""
        raw = params.get("path")
        if raw:
            return Path(str(raw)).expanduser()
        directory = get_paths().cache_dir / _DUMP_DIR
        directory.mkdir(parents=True, exist_ok=True)
        existing = len(list(directory.glob(f"{prefix}_*.wav")))
        return directory / f"{prefix}_{existing + 1:03d}.wav"

    @staticmethod
    def _settings_from_params(params: JsonObject) -> CaptureSettings:
        """Turn worker parameters into capture settings.

        The buffer and throttle values have no home in ``config.toml`` yet -
        the settings window is task 43 - so they are read from the parameters
        with the defaults from the specification, and a later task can start
        sending them without touching this code.
        """
        return CaptureSettings(
            device=str(params.get("device", "")),
            sample_rate=int(_as_float(params.get("sample_rate"), float(TARGET_SAMPLE_RATE))),
            frame_ms=int(_as_float(params.get("frame_ms"), 20.0)),
            gain=_as_float(params.get("gain"), 1.0),
            buffer_seconds=_as_float(params.get("buffer_seconds"), 30.0),
            pre_roll_ms=int(_as_float(params.get("pre_roll_ms"), float(DEFAULT_PRE_ROLL_MS))),
            level_interval_ms=int(_as_float(params.get("level_interval_ms"), 50.0)),
            mute_stops_stream=bool(params.get("mute_stops_stream", False)),
            raw=params.get("aec") == "webrtc",
        )


def _vad_settings_from_params(params: JsonObject) -> VadSettings:
    """Turn worker parameters into detector settings.

    The names match ``voice.audio_input`` one for one, so the settings window
    can hand its section over unchanged.
    """
    return VadSettings(
        sample_rate=int(_as_float(params.get("sample_rate"), float(TARGET_SAMPLE_RATE))),
        frame_ms=int(_as_float(params.get("frame_ms"), 20.0)),
        aggressiveness=int(_as_float(params.get("vad_aggressiveness"), 2.0)),
        threshold=_as_float(params.get("vad_threshold"), 0.5),
        noise_floor_db=_as_float(params.get("noise_floor_db"), -45.0),
    )


def _segmenter_settings_from_params(params: JsonObject) -> SegmenterSettings:
    """Turn worker parameters into phrase thresholds.

    ``max_utterance_sec`` is seconds in the configuration and milliseconds
    everywhere below it; the conversion belongs here rather than in the
    segmenter, which should not have to know what a TOML file looks like.
    """
    silence = int(_as_float(params.get("silence_ms"), 800.0))
    maximum = _as_float(params.get("max_utterance_sec"), 30.0)
    profile = str(
        params.get("endpoint_profile", "custom" if (silence, maximum) != (800, 30) else "normal")
    )
    rules = endpoint_rules(profile, silence_ms=silence, max_utterance_sec=maximum)
    return SegmenterSettings(
        silence_ms=rules.silence_ms,
        # VAD может принять тихое окончание за тишину. Оно уже записано:
        # передаём весь хвост до endpoint, не срезая последние слова повторно.
        tail_ms=rules.silence_ms,
        min_speech_ms=rules.min_speech_ms,
        max_utterance_ms=rules.max_utterance_ms,
        profile=rules.profile,
        reject_on_limit=True,
        pre_roll_ms=int(_as_float(params.get("pre_roll_ms"), float(DEFAULT_PRE_ROLL_MS))),
    )


def _denoise_settings_from_params(params: JsonObject) -> DenoiseSettings:
    """Turn worker parameters into suppression settings.

    An unknown mode falls back to ``rnnoise`` rather than raising: the value
    comes from a file a user can edit, and refusing to capture over a typo would
    be a poor trade.
    """
    raw = str(params.get("denoise", DenoiseMode.RNNOISE.value))
    try:
        mode = DenoiseMode(raw)
    except ValueError:
        mode = DenoiseMode.RNNOISE
    return DenoiseSettings(
        mode=mode,
        sample_rate=int(_as_float(params.get("sample_rate"), float(TARGET_SAMPLE_RATE))),
        frame_ms=int(_as_float(params.get("frame_ms"), 20.0)),
        noise_floor_db=_as_float(params.get("noise_floor_db"), -45.0),
    )


def _gigaam_verifies_openwakeword(params: JsonObject) -> bool:
    stt = params.get("stt_identity")
    return (
        params.get("wake_engine") == "openwakeword"
        and isinstance(stt, dict)
        and stt.get("engine") == "gigaam"
    )


def _wake_verifier_model_path(params: JsonObject) -> Path | None:
    """Установленный GigaAM CTC; проверка имени никогда не скачивает веса."""
    from ayris.audio.wake_word.verification import gigaam_verifier_model

    return gigaam_verifier_model(get_paths().stt_models_dir, str(params.get("music_model", "")))


def _music_model_path(params: JsonObject) -> Path | None:
    """Resolve an installed Vosk model independently of the main wake engine."""
    root = get_paths().stt_models_dir
    options = params.get("wake_options")
    explicit = str(options.get("model_path", "")) if isinstance(options, dict) else ""
    configured = str(params.get("music_model", ""))
    candidates = [Path(p).expanduser() for p in (explicit, configured) if p]
    if configured:
        candidates.append(root / configured)
    if root.is_dir():
        candidates.extend(sorted(p for p in root.iterdir() if p.is_dir()))
    return next((p for p in candidates if (p / "am").is_dir()), None)


def _wake_settings_from_params(params: JsonObject) -> WakeWordSettings:
    """Turn worker parameters into wake word settings.

    Two of the values are not copied straight across.  ``enabled`` folds in the
    microphone mode: in ``ptt`` the user activates the assistant with a key, and
    loading a model to listen for a word nobody will say costs a permanent core.
    ``access_key`` is not in the parameters at all - it comes from the Windows
    credential store, by the reference the configuration names, so that a
    vendor key never reaches ``config.toml`` or a worker's log line.
    """
    engine = str(params.get("wake_engine", "openwakeword"))
    listening = bool(params.get("wake_enabled", True)) and (
        str(params.get("mic_mode", "hybrid")) != _PTT_ONLY_MODE
    )
    raw = params.get("wake_phrases")
    phrases = phrases_from(raw) if isinstance(raw, list) else ()
    raw_opts = params.get("wake_options")
    options = {str(k): str(v) for k, v in raw_opts.items()} if isinstance(raw_opts, dict) else {}
    paths = get_paths()
    # Preserve VoskKwsEngine's normal wake-directory precedence. A missing
    # explicit choice is only filled from STT when none of those locations exist.
    wake_model_present = engine == "vosk" and any(
        (paths.wake_models_dir / name).is_dir() for name in ("vosk", "kws", "stt", "am")
    )
    if engine == "vosk" and not options.get("model_path") and not wake_model_present:
        installed = _music_model_path(params)
        if installed is not None:
            options["model_path"] = str(installed)
    return WakeWordSettings(
        enabled=listening and bool(phrases),
        engine=engine,
        phrases=phrases,
        debounce_ms=int(_as_float(params.get("wake_debounce_ms"), float(DEFAULT_DEBOUNCE_MS))),
        source_rate=int(_as_float(params.get("sample_rate"), float(TARGET_SAMPLE_RATE))),
        models_dir=paths.wake_models_dir,
        access_key=_wake_access_key(engine, str(params.get("wake_credential_ref", ""))),
        options=options,
    )


def _wake_access_key(engine: str, ref: str) -> str:
    """Read the vendor credential for an engine that needs one.

    Only asked for when the selected engine actually requires it, because
    opening the credential store costs a COM call on Windows and would be a
    daily prompt on a machine where the store is locked - for a key openWakeWord
    has no use for.

    A missing store is not an error here.  The engine raises the sentence the
    user needs to read when it finds no key; failing at settings-parsing time
    would take capture down with it.
    """
    if not ref:
        return ""
    try:
        needs = engine_class(engine).needs_credential
    except AyrisError:
        # An unknown engine name: the detector reports it properly when it tries
        # to load, and guessing about credentials for it here helps nobody.
        return ""
    if not needs:
        return ""
    # Imported lazily: the credential store pulls in keyring, which is Windows
    # machinery the audio process should not load to run openWakeWord.
    from ayris.core.secrets import get_secrets

    try:
        return get_secrets().get(ref) or ""
    except AyrisError as exc:
        _log.warning("wake word credential %r unavailable: %s", ref, exc.technical)
        return ""


def _describe(device: AudioDevice) -> JsonObject:
    """Flatten a device for the settings window."""
    return {
        "id": device.id,
        "name": device.name,
        "label": device.label,
        "host_api": device.host_api,
        "channels": device.channels,
        "sample_rate": int(device.default_sample_rate),
        "default": device.is_default,
    }


def _as_float(value: object, fallback: float) -> float:
    """Read a number out of the parameters, tolerating strings and ``None``."""
    if isinstance(value, bool) or value is None:
        return fallback
    if isinstance(value, int | float):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return fallback


def translate_audio_event(kind: str, payload: JsonObject) -> Event | None:
    """Turn an audio worker event into a bus event.

    Registered by :func:`~ayris.workers.manager.install_workers`.  Returning
    ``None`` drops the event, which is the right answer for the transitions
    that only matter in the log.
    """
    # Imported here, never at module level: this function only ever runs in the
    # main process, where the events module is loaded anyway, while a top-level
    # import would drag the settings model - and with it pydantic - into every
    # audio worker start.
    from ayris.core.events import AudioLevelChanged

    if kind == "level":
        gate_db = payload.get("gate_db")
        vad_db = payload.get("vad_db")
        return AudioLevelChanged(
            rms=float(payload.get("rms", 0.0)),
            peak=float(payload.get("peak", 0.0)),
            is_speech=bool(payload.get("is_speech", False)),
            gate_db=float(gate_db) if isinstance(gate_db, int | float) else None,
            vad_db=float(vad_db) if isinstance(vad_db, int | float) else None,
        )
    if kind == "speech_started":
        return _speech_started(payload)
    if kind == "input_ready":
        from ayris.core.events import AudioInputReady

        return AudioInputReady(generation=int(_as_float(payload.get("generation"), 0.0)))
    if kind == "wake_word":
        return _wake_word(payload)
    if kind == "barge_in":
        from ayris.core.events import BargeInDetected

        return BargeInDetected(
            phrase=str(payload.get("phrase", "")),
            confidence=_as_float(payload.get("confidence", payload.get("score")), 0.0),
            engine=str(payload.get("engine", "")),
            input_generation=int(_as_float(payload.get("input_generation"), 0.0)),
            monotonic_ns=int(_as_float(payload.get("monotonic_ns"), 0.0)),
            sample_position=int(_as_float(payload.get("position"), 0.0)),
        )
    if kind == "music_command":
        from ayris.core.events import MusicCommandDetected

        return MusicCommandDetected(
            phrase=str(payload.get("phrase", "")),
            confidence=_as_float(payload.get("score"), 0.0),
            generation=int(_as_float(payload.get("generation"), 0.0)),
            monotonic_ns=int(_as_float(payload.get("monotonic_ns"), 0.0)),
        )
    if kind == "voice_stop":
        from ayris.core.events import VoiceStopDetected

        generation = payload.get("generation")
        if type(generation) is not int:
            return None
        return VoiceStopDetected(
            generation=generation,
            confidence=_as_float(payload.get("score"), 0.0),
        )
    if kind == "speech_ended":
        return _speech_ended(payload)
    if kind == "state":
        return _state_notification(payload)
    if kind == "devices":
        return _devices_notification(payload)
    return None


def _wake_word(payload: JsonObject) -> Event:
    """An activation became a bus event.

    Manual triggers are published exactly like spoken ones - the phrase is
    :data:`~ayris.audio.wake_word.PTT_PHRASE` and the engine is the source of
    the press.  A subscriber that wants to tell them apart looks at the phrase;
    every subscriber that does not, and there are more of those, needs no
    special case at all.
    """
    from ayris.core.events import WakeWordDetected

    return WakeWordDetected(
        phrase=str(payload.get("phrase", "")),
        confidence=_as_float(payload.get("score"), 0.0),
        engine=str(payload.get("engine", "")),
        monotonic_ns=int(payload.get("monotonic_ns", 0)),
        sample_position=int(payload.get("position", 0)),
        test=payload.get("test") is True,
    )


def _speech_started(payload: JsonObject) -> Event:
    """An onset became a bus event."""
    from ayris.core.events import SpeechStarted

    return SpeechStarted(
        source="vad",
        monotonic_ns=int(payload.get("monotonic_ns", 0)),
        sample_position=int(payload.get("position", 0)),
        endpoint_profile=str(payload.get("endpoint_profile", "")),
        recording_timeout_sec=_as_float(payload.get("recording_timeout_sec"), 0.0),
    )


def _speech_ended(payload: JsonObject) -> Event | None:
    """A finished phrase became a bus event.

    Rejected segments are published too, with ``reason="too_short"``.  They have
    to be: the onset was confirmed and ``SpeechStarted`` went out, so the
    overlay is sitting in its listening state and something must take it out of
    there.  Subscribers that only want real speech filter on the reason, which
    is one check in one place instead of a stuck animation.
    """
    from ayris.core.events import SpeechEnded

    return SpeechEnded(
        duration_ms=int(_as_float(payload.get("duration_ms"), 0.0)),
        reason=str(payload.get("reason", "silence")),
        segment_id=int(_as_float(payload.get("segment_id"), 0.0)),
        monotonic_ns=int(payload.get("monotonic_ns", 0)),
        sample_position=int(payload.get("position", 0)),
        endpoint_silence_ms=(
            int(payload["endpoint_silence_ms"]) if "endpoint_silence_ms" in payload else None
        ),
        start_position=int(payload["start_position"]) if "start_position" in payload else None,
        end_position=int(payload["end_position"]) if "end_position" in payload else None,
        endpoint_profile=str(payload.get("endpoint_profile", "")),
        max_utterance_ms=int(_as_float(payload.get("max_utterance_ms"), 0.0)),
        handoff_pending=bool(payload.get("handoff_pending", False)),
        handoff_replay=bool(payload.get("handoff_replay", False)),
    )


def _state_notification(payload: JsonObject) -> Event | None:
    """Notify only about the transitions a user can act on."""
    from ayris.core.events import NotificationRequested

    state = str(payload.get("state", ""))
    detail = str(payload.get("detail", ""))
    if state == CaptureState.DEVICE_LOST.value:
        return NotificationRequested(
            title="Микрофон недоступен",
            message=detail or "Устройство записи отключено.",
            level="warning",
        )
    if state == CaptureState.RUNNING.value and detail:
        # Only the recovery path fills ``detail`` for a running stream, so this
        # cannot fire on an ordinary start.
        return NotificationRequested(title="Микрофон", message=detail, timeout_ms=3000)
    return None


def _devices_notification(payload: JsonObject) -> Event | None:
    """Tell the user when a microphone appears, stay quiet otherwise.

    A disappearing device is already covered by the ``device_lost`` transition
    when it was the one in use, and is noise when it was not.
    """
    from ayris.core.events import NotificationRequested

    added = payload.get("added")
    if not isinstance(added, list) or not added:
        return None
    names = ", ".join(str(item) for item in added)
    return NotificationRequested(
        title="Подключено устройство записи",
        message=names,
        timeout_ms=4000,
    )


#: What the supervisor registers for this worker.
EVENT_TRANSLATOR: Final = translate_audio_event
