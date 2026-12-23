"""AEC перед gain, ring buffer, wake/VAD и RNNoise.

TTS L/R и YM L/R остаются четырьмя независимыми reference-каналами.
Пропавший reference не считается тишиной. Каждый process возвращает ровно
столько байтов, сколько получил; при отказе возвращается исходный PCM.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ayris.audio.aec_native import SpeexEcho, SpeexResampler
from ayris.audio.aec_route import StreamRoute
from ayris.audio.aec_webrtc import BACKEND, WebRtcEcho
from ayris.audio.render_reference import RenderPacket, state_packet


@dataclass(frozen=True, slots=True)
class AecSettings:
    """Экспериментальный backend включается только без AEC драйвера."""

    mode: str = "off"
    driver_aec: str = "unknown"
    sample_rate: int = 16000
    filter_ms: int = 256
    alignment_ms: int = 60
    holdback_ms: int = 100

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> AecSettings:
        """Параметры audio worker; диапазоны проверяются в configure."""
        return cls(
            mode=str(params.get("aec", "off")),
            driver_aec=str(params.get("driver_aec", "unknown")),
            sample_rate=int(params.get("sample_rate", 16000)),
            filter_ms=int(params.get("aec_filter_ms", 256)),
            alignment_ms=int(params.get("aec_alignment_ms", 60)),
            holdback_ms=int(params.get("aec_holdback_ms", 100)),
        )


@dataclass(frozen=True, slots=True)
class AecFrame:
    """PCM и доказательство обработки всего блока, без единого bypass."""

    pcm: bytes
    trustworthy: bool


@dataclass(slots=True)
class _Span:
    start: float
    end: float
    channels: int = 0  # Ноль означает подтверждённую тишину, не потерю пакета.
    samples: array[int] = field(default_factory=lambda: array("h"))


@dataclass(slots=True)
class _Source:
    epoch: int
    sequence: int = 0
    rate: int = 0
    channels: int = 0
    sample_format: str = ""
    input_end: float = 0.0
    cursor: float = 0.0
    ended_at: float | None = None
    stopping_at: float | None = None
    unknown: bool = False
    unknown_reason: str = "reference_missing"
    spans: deque[_Span] = field(default_factory=deque)
    resampler: SpeexResampler | None = None
    speed: float = 1.0
    route: StreamRoute | None = None
    preserve_filter: bool = False

    def close(self) -> None:
        if self.resampler is not None:
            resampler = self.resampler
            self.resampler = None
            resampler.close()


class EchoCanceller:
    """RPC ставит пакеты в ограниченную очередь; DSP живёт в capture thread.

    Reference выбирается в capture_time + alignment. Адаптивный causal FIR
    видит задержку physical_delay + alignment - DAC_estimation_error.
    Holdback обеспечивает доставку этих будущих samples; при недоставке bypass.
    """

    def __init__(
        self,
        settings: AecSettings | None = None,
        *,
        factory: Callable[..., SpeexEcho | WebRtcEcho] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._queue_lock = threading.Lock()
        self._queue: deque[RenderPacket] = deque()
        self._queue_bytes = 0
        self._lost = 0
        self._resync = False
        self._latest: dict[str, RenderPacket] = {}
        self._native: SpeexEcho | WebRtcEcho | None = None
        self._factory = factory
        self._sources: dict[str, _Source] = {}
        self._capture_end = 0.0
        self._last_render = 0.0
        self._filter_live = False
        self._state, self._reason = "disabled", "configuration_off"
        self._processed = self._bypassed = self._resets = 0
        self._stale = self._overflows = 0
        self._clipped_capture = self._clipped_render = 0
        self._last_ms = self._max_ms = 0.0
        self._capture_route: StreamRoute | None = None
        self._route_revision = 0
        self.settings = AecSettings()
        self.configure(settings or self.settings)

    @property
    def holdback_seconds(self) -> float:
        """Никакой дополнительной задержки при выключенном/недоступном backend."""
        return self.settings.holdback_ms / 1000 if self._native is not None else 0.0

    def configure(self, settings: AecSettings) -> None:
        """Изменение настройки не открывает устройство и не меняет TTS gate."""
        with self._lock:
            if settings == self.settings and self._native is not None:
                return
            self._dispose_native()
            self._clear(keep_latest=True)
            self.settings = settings
            if settings.mode == "off":
                self._state, self._reason = "disabled", "configuration_off"
                return
            if settings.mode not in {"speex", "webrtc"} or settings.sample_rate != 16000:
                self._state, self._reason = "unavailable", "unsupported_mode_or_rate"
                return
            if settings.mode == "speex" and settings.driver_aec != "off":
                self._state, self._reason = "blocked", "driver_aec_not_confirmed_off"
                return
            if not (
                64 <= settings.filter_ms <= 512
                and 0 <= settings.alignment_ms <= 120
                and settings.alignment_ms + 32 <= settings.filter_ms
                and settings.alignment_ms + 20 <= settings.holdback_ms <= 200
            ):
                self._state, self._reason = "unavailable", "invalid_timing_configuration"
                return
            try:
                if self._factory is not None:
                    self._native = self._factory(filter_ms=settings.filter_ms, speakers=4)
                elif settings.mode == "webrtc":
                    self._native = WebRtcEcho(
                        filter_ms=settings.filter_ms, speakers=4, delay_ms=settings.alignment_ms
                    )
                else:
                    self._native = SpeexEcho(filter_ms=settings.filter_ms, speakers=4)
            except Exception as exc:
                self._state, self._reason = "unavailable", str(exc)
                return
            self._state, self._reason = "awaiting_reference", "no_render_samples"
            self._sources = {name: _Source(0, unknown=True) for name in ("tts", "ym")}

    def close(self) -> None:
        """Идемпотентное освобождение; shared PCM освобождает только manager."""
        with self._lock:
            self._dispose_native()
            self._clear()
            self._state, self._reason = "disabled", "closed"

    def _dispose_native(self) -> None:
        native, self._native = self._native, None
        if native is not None:
            with contextlib.suppress(Exception):
                native.close()
        self._filter_live = False

    def _fault(self, exc: Exception) -> None:
        self._route_revision += 1
        self._dispose_native()
        self._state, self._reason = "fault", f"{type(exc).__name__}: {exc}"

    def _clear(self, *, keep_latest: bool = False) -> None:
        self._capture_route = None
        self._route_revision += 1
        for source in self._sources.values():
            with contextlib.suppress(Exception):
                source.close()
        self._sources.clear()
        self._capture_end = self._last_render = 0.0
        self._filter_live = False
        with self._queue_lock:
            self._queue.clear()
            self._queue_bytes = self._lost = 0
            self._resync = False
            if keep_latest:
                self._restore_queue()
            else:
                self._latest.clear()

    def reset(self, reason: str = "capture_restart") -> None:
        """Смена capture stream сбрасывает адаптацию, сохраняя порядок render.

        Удалять reference нельзя: во время pause колонки продолжают играть.
        Старые spans ограничены одной секундой и не попадут в новый timestamp.
        """
        with self._lock:
            self._route_revision += 1
            self._capture_route = None
            self._capture_end = 0.0
            try:
                self._reset_filter()
            except Exception as exc:
                self._fault(exc)
            if self._native is not None:
                self._state, self._reason = "awaiting_reference", reason

    def _reset_filter(self) -> None:
        if self._native is not None and self._filter_live:
            self._native.reset()
            self._resets += 1
        self._filter_live = False

    def _bypass(self, pcm: bytes, reason: str) -> bytes:
        self._reset_filter()
        self._state, self._reason = "awaiting_reference", reason
        self._bypassed += len(pcm) // 2
        return pcm

    def set_capture_route(self, route: StreamRoute | None) -> None:
        """Наблюдение именно открытого stream, переданное capture перед DSP.

        RPC ACK эталона не подтверждает маршрут: output проверяется только
        после применения соответствующего RenderPacket в capture thread.
        """
        with self._lock:
            previous = self._capture_route
            if previous is not None and (
                route is None
                or (previous.stream_id, previous.revision, previous.identity)
                != (route.stream_id, route.revision, route.identity)
            ):
                self._route_revision += 1
                try:
                    self._reset_filter()
                except Exception as exc:
                    self._fault(exc)
            self._capture_route = route

    def _route_problem(self, now: float) -> str:
        if self.settings.mode != "webrtc":
            return ""
        capture = self._capture_route
        if capture is None or not capture.verified(now):
            return "capture_route_unverified"
        for source in self._sources.values():
            # Подтверждённый end разрешает нулевой reference после хвоста,
            # но не подтверждает тракт следующего output stream.
            if source.ended_at is not None and not source.unknown:
                continue
            route = source.route
            if route is None or not route.verified(now):
                return "render_route_unverified"
        return ""

    def route_context(self) -> dict[str, Any]:
        """Применённые маршруты для локальной приёмки, без аудио и COM."""
        with self._lock:
            capture = self._capture_route
            return {
                "revision": self._route_revision,
                "problem": self._route_problem(time.perf_counter()),
                "capture": list(capture.identity) if capture is not None else None,
                "sources": {
                    name: {
                        "identity": (
                            list(source.route.identity) if source.route is not None else None
                        ),
                        "active": source.ended_at is None or source.unknown,
                        "epoch": source.epoch,
                        "sequence": source.sequence,
                    }
                    for name, source in self._sources.items()
                },
            }

    def enqueue(
        self, packets: list[RenderPacket], *, overflow: int = 0, resync: bool = False
    ) -> None:
        """≤512 KiB / 128 packets, без DSP и тяжёлых преобразований в RPC."""
        with self._queue_lock:
            self._lost += max(0, overflow)
            if resync:
                self._resync = True
                self._queue.clear()
                self._queue_bytes = 0
            for packet in packets:
                if packet.source not in {"tts", "ym"}:
                    continue
                previous = self._latest.get(packet.source)
                if previous is not None and (
                    (packet.epoch, packet.sequence) < (previous.epoch, previous.sequence)
                    or (
                        (packet.epoch, packet.sequence) == (previous.epoch, previous.sequence)
                        and not ((overflow or resync) and not packet.pcm)
                    )
                ):
                    self._stale += 1
                    continue
                self._latest[packet.source] = state_packet(packet)
                if self._native is None:
                    continue
                if len(packet.pcm) > 128 * 1024:
                    self._lost += 1
                    self._restore_queue()
                    continue
                if self._queue_bytes + len(packet.pcm) > 512 * 1024 or len(self._queue) >= 128:
                    self._lost += 1
                    self._restore_queue()
                    continue
                self._queue.append(packet)
                self._queue_bytes += len(packet.pcm)

    def _restore_queue(self) -> None:
        self._queue.clear()
        self._queue.extend(self._latest.values())
        self._queue_bytes = 0

    def drain_render(self) -> None:
        """При выключенном микрофоне принимать опорный сигнал без обработки речи."""
        with self._lock:
            if self._native is None:
                return
            try:
                self._ingest(time.perf_counter())
            except Exception as exc:
                self._fault(exc)

    def _ingest(self, capture_time: float) -> None:
        with self._queue_lock:
            packets = list(self._queue)
            self._queue.clear()
            self._queue_bytes = 0
            lost, self._lost = self._lost, 0
            resync, self._resync = self._resync, False
        if lost or resync:
            self._overflows += lost
            self._reset_filter()
            self._last_render = 0.0
            # Не забываем существование играющего источника: потерянный end
            # нельзя превратить в бесконечную «известную тишину».
            for source in self._sources.values():
                source.close()
                source.rate = 0
                source.spans.clear()
                source.ended_at = None
                source.unknown = True
                source.unknown_reason = "reference_overflow" if lost else "reference_resync"
        for packet in packets:
            self._accept(packet, capture_time, recovery=bool(lost or resync))

    @staticmethod
    def _trim(source: _Source, end: float) -> None:
        while source.spans and source.spans[-1].start >= end:
            source.spans.pop()
        if source.spans and source.spans[-1].end > end:
            span = source.spans[-1]
            if span.channels:
                frames = len(span.samples) // span.channels
                count = max(0, math.ceil(frames * (end - span.start) / (span.end - span.start)))
                del span.samples[count * span.channels :]
            span.end = end

    def _append(self, source: _Source, pcm: bytes, *, limit: float | None = None) -> None:
        samples: array[int] = array("h")
        samples.frombytes(pcm)
        frames = len(samples) // source.channels
        if limit is not None:
            frames = min(frames, max(0, round((limit - source.cursor) * 16000 / source.speed)))
            del samples[frames * source.channels :]
        if not frames:
            return
        end = source.cursor + frames / 16000 * source.speed
        source.spans.append(_Span(source.cursor, end, source.channels, samples))
        source.cursor = end
        self._last_render = max(self._last_render, end)

    def _accept(self, packet: RenderPacket, capture_time: float, *, recovery: bool = False) -> None:
        width = 4 if packet.sample_format == "float32" else 2
        nominal = len(packet.pcm) / (width * max(1, packet.channels) * max(1, packet.sample_rate))
        duration = packet.duration or nominal
        if (
            packet.source not in {"tts", "ym"}
            or packet.channels not in {1, 2}
            or packet.sample_format not in {"int16", "float32"}
            or not 8000 <= packet.sample_rate <= 192000
            or not math.isfinite(packet.start)
            or not math.isfinite(duration)
            or len(packet.pcm) % (width * packet.channels)
            or packet.epoch <= 0
            or packet.sequence <= 0
            or (nominal and abs(duration / nominal - 1) > 0.0021)
        ):
            raise ValueError("invalid_render_packet")
        if packet.pcm and (
            packet.start + duration < capture_time - 1.0 or packet.start > capture_time + 1.0
        ):
            self._stale += 1
            return
        source = self._sources.get(packet.source)
        if source is not None and (
            packet.epoch < source.epoch
            or (
                packet.epoch == source.epoch
                and (
                    packet.sequence < source.sequence
                    or (packet.sequence == source.sequence and not (recovery and not packet.pcm))
                )
            )
        ):
            self._stale += 1
            return
        new_epoch = source is None or packet.epoch != source.epoch
        if source is None:
            source = _Source(packet.epoch)
            self._sources[packet.source] = source
        if new_epoch:
            previous = source.route
            route = packet.route
            source.preserve_filter = bool(
                source.ended_at is not None
                and not source.unknown
                and packet.reason == "output_active"
                and not packet.pcm
                and not recovery
                and previous is not None
                and route is not None
                and previous.verified(previous.observed_at)
                and route.verified()
                and (previous.stream_id, previous.revision, previous.identity)
                == (route.stream_id, route.revision, route.identity)
            )
            source.close()
            if source.ended_at is not None and packet.start > source.ended_at:
                source.spans.append(_Span(source.ended_at, packet.start))
            self._trim(source, packet.start)
            source.epoch = packet.epoch
            source.rate = 0
            source.ended_at = None
            source.stopping_at = None
            if not source.preserve_filter:
                self._reset_filter()
        elif packet.sequence != source.sequence + 1:
            source.preserve_filter = False
            source.close()
            source.rate = 0
            self._reset_filter()
        source.sequence = packet.sequence
        if source.route is not None and (
            packet.route is None
            or (source.route.stream_id, source.route.revision, source.route.identity)
            != (packet.route.stream_id, packet.route.revision, packet.route.identity)
        ):
            self._route_revision += 1
            self._reset_filter()
        source.route = packet.route
        if packet.route is not None and (
            packet.route.sample_rate,
            packet.route.channels,
            packet.route.sample_format,
        ) != (packet.sample_rate, packet.channels, packet.sample_format):
            raise ValueError("render_route_format_mismatch")
        if not packet.pcm:
            if packet.reason == "output_stopping":
                # Поздний capture ещё относится к известному PCM до stop.
                # После этой границы тишина не известна до terminal ACK.
                source.stopping_at = packet.start
                return
            if packet.reason in {
                "output_latency_unknown",
                "reference_unknown",
                "output_active",
                "output_error",
            }:
                source.unknown = True
                source.stopping_at = None
                source.unknown_reason = packet.reason
                source.ended_at = None
                self._trim(source, packet.start)
                source.close()
                source.rate = 0
                if packet.reason == "output_active":
                    # Только интервал от begin до первого write достоверен.
                    # Потерянные пакеты прошлого не превращаются в тишину.
                    source.cursor = packet.start
                if packet.reason != "output_active" or not source.preserve_filter:
                    source.preserve_filter = False
                    self._reset_filter()
                return
            if source.resampler is not None and source.rate:
                self._append(
                    source, source.resampler.finish(), limit=min(packet.start, source.input_end)
                )
            source.close()
            self._trim(source, packet.start)
            source.ended_at = packet.start
            source.stopping_at = None
            source.unknown = False
            return
        if source.ended_at is not None:
            self._stale += 1
            return
        if (
            source.unknown
            and source.unknown_reason == "output_active"
            and source.cursor < packet.start
        ):
            source.spans.append(_Span(source.cursor, packet.start))
        resume_verified_stream = (
            source.preserve_filter and source.unknown and source.unknown_reason == "output_active"
        )
        source.preserve_filter = False
        source.unknown = False
        changed = (source.rate, source.channels, source.sample_format) != (
            packet.sample_rate,
            packet.channels,
            packet.sample_format,
        )
        if changed or abs(packet.start - source.input_end) > 0.002:
            source.close()
            source.rate, source.channels = packet.sample_rate, packet.channels
            source.sample_format = packet.sample_format
            source.cursor = packet.start
            if self._native is not None and packet.sample_rate != 16000:
                source.resampler = self._native.resampler(packet.sample_rate, packet.channels)
            if not resume_verified_stream:
                self._reset_filter()
        source.speed = duration / nominal
        source.input_end = packet.start + duration
        if packet.sample_format == "float32":
            floats: array[float] = array("f")
            floats.frombytes(packet.pcm)
            if any(not math.isfinite(value) for value in floats):
                raise ValueError("non_finite_render_sample")
            self._clipped_render += sum(abs(value) >= 1 for value in floats)
            samples = array(
                "h", (max(-32768, min(32767, round(value * 32768))) for value in floats)
            )
        else:
            samples = array("h")
            samples.frombytes(packet.pcm)
            self._clipped_render += sum(value in {-32768, 32767} for value in samples)
        pcm = samples.tobytes()
        if source.resampler is not None:
            pcm = source.resampler.process(pcm)
        self._append(source, pcm)
        while source.spans and source.spans[0].end < capture_time - 1.0:
            source.spans.popleft()
        while len(source.spans) > 256:
            source.spans.popleft()

    def _reference(self, start: float) -> tuple[bytes | None, str]:
        result: array[int] = array("h", [0]) * 640
        for name, source in self._sources.items():
            if source.stopping_at is not None and start + 0.01 > source.stopping_at + 1e-7:
                return None, "output_stopping"
            base = 0 if name == "tts" else 2
            while source.spans and source.spans[0].end < start - 0.02:
                source.spans.popleft()
            if not source.spans:
                # Fast path when this render source (e.g. YMPlayer while muted/idle)
                # has no buffered spans: avoid allocating a 160-element list per frame.
                if source.ended_at is not None and start >= source.ended_at - 1e-7:
                    continue
                return None, source.unknown_reason if source.unknown else "reference_missing"
            covered = [
                source.ended_at is not None and start + i / 16000 >= source.ended_at - 1e-7
                for i in range(160)
            ]
            for span in source.spans:
                if span.start >= start + 0.01 or span.end <= start or span.end <= span.start:
                    continue
                first = max(0, math.ceil((span.start - start) * 16000 - 1e-4))
                last = min(160, math.ceil((span.end - start) * 16000 - 1e-4))
                frames = len(span.samples) // span.channels if span.channels else 0
                for index in range(first, last):
                    if not span.channels:
                        covered[index] = True
                        continue
                    if not frames:
                        continue
                    covered[index] = True
                    position = (
                        (start + index / 16000 - span.start) * frames / (span.end - span.start)
                    )
                    lower = min(frames - 1, max(0, int(position)))
                    upper = min(frames - 1, lower + 1)
                    fraction = max(0.0, min(1.0, position - lower))
                    for channel in range(span.channels):
                        left = span.samples[lower * span.channels + channel]
                        right = span.samples[upper * span.channels + channel]
                        result[index * 4 + base + channel] = round(left + (right - left) * fraction)
            if not all(covered):
                return None, source.unknown_reason if source.unknown else "reference_missing"
        return result.tobytes(), "estimated_render_clock"

    def process(self, pcm: bytes, timestamp: float, discontinuity: bool = False) -> bytes:
        """Mono int16; неполный хвост 10 мс отдаётся исходным, без скрытого carry.

        Каждый вызов сохраняет длину, включая ошибку native после частично
        обработанного блока. DSP state сбрасывается после неполного хвоста.
        """
        with self._lock:
            if self._native is None:
                self._bypassed += len(pcm) // 2
                return pcm
            started = time.perf_counter()
            processed = 0
            bypassed_before = self._bypassed
            try:
                if not math.isfinite(timestamp) or timestamp <= 0 or len(pcm) % 2:
                    return self._bypass(pcm, "capture_timestamp_or_format_unknown")
                if discontinuity or (
                    self._capture_end and abs(timestamp - self._capture_end) > 0.002
                ):
                    self._reset_filter()
                self._capture_end = timestamp + len(pcm) / 32000
                self._ingest(timestamp)
                route_problem = self._route_problem(time.perf_counter())
                if route_problem:
                    return self._bypass(pcm, route_problem)
                samples: array[int] = array("h")
                samples.frombytes(pcm)
                self._clipped_capture += sum(value in {-32768, 32767} for value in samples)
                output = bytearray()
                complete = len(pcm) // 320 * 320
                for offset in range(0, complete, 320):
                    frame = pcm[offset : offset + 320]
                    when = timestamp + offset / 32000 + self.settings.alignment_ms / 1000
                    reference, reason = self._reference(when)
                    if reference is None:
                        output.extend(self._bypass(frame, reason))
                    elif (
                        not self._last_render
                        or when > self._last_render + self.settings.filter_ms / 1000
                    ) and not all(
                        source.ended_at is not None and not source.unknown
                        for source in self._sources.values()
                    ):
                        output.extend(self._bypass(frame, "no_recent_render_samples"))
                    else:
                        # Полный reference после подтверждённого end — нули.
                        # Они тоже проходят DSP: задержка ACK остановки TTS
                        # не должна превращать непрерывную команду в bypass.
                        cleaned = self._native.process(frame, reference)
                        if len(cleaned) != len(frame):
                            raise RuntimeError("native_output_length_mismatch")
                        output.extend(cleaned)
                        processed += 160
                        self._filter_live = True
                        self._state, self._reason = "active", reason
                if complete < len(pcm):
                    output.extend(self._bypass(pcm[complete:], "partial_capture_frame"))
                self._processed += processed
                return bytes(output)
            except Exception as exc:
                self._fault(exc)
                self._bypassed = bypassed_before + len(pcm) // 2
                return pcm
            finally:
                self._last_ms = (time.perf_counter() - started) * 1000
                self._max_ms = max(self._max_ms, self._last_ms)

    def process_frame(self, pcm: bytes, timestamp: float, discontinuity: bool = False) -> AecFrame:
        """Покадровый допуск нельзя выводить из последнего общего state=active."""
        with self._lock:
            processed, bypassed = self._processed, self._bypassed
            continuous = not discontinuity and (
                not self._capture_end or abs(timestamp - self._capture_end) <= 0.002
            )
            cleaned = self.process(pcm, timestamp, discontinuity)
            trustworthy = (
                bool(pcm)
                and len(pcm) % 320 == 0
                and continuous
                and math.isfinite(timestamp)
                and timestamp > 0
                and self._native is not None
                and self._state == "active"
                and self._processed - processed == len(pcm) // 2
                and self._bypassed == bypassed
            )
            return AecFrame(cleaned, trustworthy)

    def status(self) -> dict[str, Any]:
        """Никакого PCM в диагностике; active не означает акустическую приёмку."""
        with self._lock:
            return {
                "state": self._state,
                "reason": self._reason,
                "backend": (
                    (BACKEND if self.settings.mode == "webrtc" else "speexdsp-1.2.1")
                    if self._native is not None
                    else ""
                ),
                "physical_acceptance": False,
                "runtime_digest": getattr(self._native, "runtime_digest", ""),
                "route_problem": self._route_problem(time.perf_counter()),
                "route_revision": self._route_revision,
                "driver_aec": self.settings.driver_aec,
                "frame_ms": 10,
                "filter_ms": self.settings.filter_ms,
                "alignment_ms": self.settings.alignment_ms,
                "holdback_ms": round(self.holdback_seconds * 1000),
                "processed_samples": self._processed,
                "bypassed_samples": self._bypassed,
                "resets": self._resets,
                "stale_packets": self._stale,
                "reference_overflows": self._overflows,
                "capture_clipped_samples": self._clipped_capture,
                "render_clipped_samples": self._clipped_render,
                "process_ms": round(self._last_ms, 3),
                "max_process_ms": round(self._max_ms, 3),
                "sources": {
                    key: {
                        "epoch": value.epoch,
                        "sequence": value.sequence,
                        "drift_ppm": round((value.speed - 1) * 1_000_000, 2),
                        "ended": value.ended_at is not None,
                        "unknown": value.unknown,
                    }
                    for key, value in self._sources.items()
                },
            }
