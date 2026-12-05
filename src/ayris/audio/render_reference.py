"""Эталон реального вывода: immutable PCM после gain/mix и ограниченный мост IPC.

Ни один вызов здесь не воспроизводит звук. Tap вызывается writer-потоками,
мост отправляет пакеты отдельным потоком; GUI и PortAudio callback не ждут RPC.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

from ayris.audio.aec_route import StreamRoute
from ayris.audio.clock import RenderClock

if TYPE_CHECKING:
    from ayris.workers.manager import WorkerManager


@dataclass(frozen=True, slots=True)
class RenderPacket:
    """PCM времени DAC (оценка), int16/float32 LE, 1–2 interleaved канала.

    source фиксирован (tts/ym); epoch принадлежит открытому output stream,
    sequence обнаруживает пропуски. Это не поколения RequestScope или воркера.
    Пустой PCM — маркер состояния. Только idle/abort/drained подтверждают
    тишину после start; active/unknown/error требуют следующих PCM-пакетов.
    """

    source: str
    epoch: int
    sequence: int
    start: float
    sample_rate: int
    channels: int
    pcm: bytes = b""
    sample_format: str = "int16"
    latency: float = 0.0
    reason: str = ""
    duration: float = 0.0
    route: StreamRoute | None = None


RenderSink = Callable[[RenderPacket], None]


def decode_batch(params: dict[str, Any], pcm: bytes) -> tuple[list[RenderPacket], int]:
    """Проверить весь IPC batch до изменения состояния AEC.

    PCM копируется reader-ом из shared memory; offsets образуют ровно один
    непрерывный payload. bool не считается числом, NaN/Inf не проходят в DSP.
    """
    items = params.get("items")
    overflow = params.get("overflow", 0)
    resync = params.get("resync", False)
    if (
        not isinstance(items, list)
        or len(items) > 16
        or len(pcm) > 128 * 1024
        or type(overflow) is not int
        or not 0 <= overflow <= 2**31 - 1
        or type(resync) is not bool
    ):
        raise ValueError("render_reference: неверный batch")
    packets: list[RenderPacket] = []
    consumed = 0
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("render_reference: неверный элемент")
        for key, int_lower, int_upper in (
            ("epoch", 1, 2**63 - 1),
            ("sequence", 1, 2**63 - 1),
            ("sample_rate", 8000, 192000),
            ("channels", 1, 2),
            ("offset", 0, len(pcm)),
            ("size", 0, len(pcm)),
        ):
            value = item.get(key)
            if type(value) is not int or not int_lower <= value <= int_upper:
                raise ValueError(f"render_reference: неверное поле {key}")
        for key, lower, upper in (
            ("start", 0.0, 1e12),
            ("duration", 0.0, 10.0),
            ("latency", 0.0, 1.0),
        ):
            value = item.get(key)
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not lower <= value <= upper
            ):
                raise ValueError(f"render_reference: неверное поле {key}")
        if (
            item.get("source") not in ("tts", "ym")
            or item.get("sample_format") not in ("int16", "float32")
            or item.get("reason")
            not in (
                "",
                "output_active",
                "output_stopping",
                "output_idle",
                "reference_unknown",
                "output_latency_unknown",
                "output_abort",
                "output_drained",
                "output_underflow",
                "output_gap",
                "output_error",
            )
            or item["start"] <= 0
            or item["offset"] != consumed
            or consumed + item["size"] > len(pcm)
        ):
            raise ValueError("render_reference: неверный формат или границы PCM")
        size = item["size"]
        width = 4 if item["sample_format"] == "float32" else 2
        nominal = size / (width * item["channels"] * item["sample_rate"])
        if (
            size % (width * item["channels"])
            or (size and abs(item["duration"] / nominal - 1) > 0.0021)
            or (not size and (item["duration"] != 0 or not item["reason"]))
        ):
            raise ValueError("render_reference: неверная длительность PCM")
        packets.append(
            RenderPacket(
                source=item["source"],
                epoch=item["epoch"],
                sequence=item["sequence"],
                start=float(item["start"]),
                sample_rate=item["sample_rate"],
                channels=item["channels"],
                pcm=pcm[consumed : consumed + size],
                sample_format=item["sample_format"],
                latency=float(item["latency"]),
                reason=item["reason"],
                duration=float(item["duration"]),
                route=StreamRoute.decode(item.get("route")),
            )
        )
        consumed += size
    if consumed != len(pcm):
        raise ValueError("render_reference: лишний PCM после batch")
    return packets, overflow


@dataclass(frozen=True, slots=True)
class WriteTicket:
    """Не даёт завершившемуся после abort write воскресить старый эталон."""

    epoch: int
    before: float


class RenderTap:
    """Один физический output stream и непрерывная оценка его sample clock.

    Blocking PortAudio не сообщает outputBufferDacTime. Используем latency,
    момент возврата write и предыдущий конец. Скорость оценивается по наклону
    времён блокирующих writes, коррекция ограничена 1000 ppm; скачки и underrun
    начинают новую эпоху. Это оценка, не измерение
    акустической задержки. Приёмка устройств должна проверить её отдельно.
    """

    def __init__(
        self,
        source: str,
        sample_rate: int,
        channels: int,
        sink: RenderSink | None = None,
        *,
        sample_format: str = "int16",
        route_snapshot: Callable[[], StreamRoute | None] | None = None,
    ) -> None:
        self.source = source
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_format = sample_format
        self.sink = sink
        self._route_snapshot = route_snapshot
        self._lock = threading.Lock()
        self._epoch = time.perf_counter_ns()
        self._sequence = 0
        self._end = 0.0
        self._clock = RenderClock()
        self._closed = False
        self._idle = True
        self._unknown = False

    @property
    def closed(self) -> bool:
        """После abort этот эталон нельзя использовать для новых writes."""
        with self._lock:
            return self._closed

    def set_sink(self, sink: RenderSink | None) -> None:
        """При подключении к уже работающему stream начать с честного snapshot."""
        with self._lock:
            self.sink = sink
            self._sequence += 1
            self._emit(
                RenderPacket(
                    self.source,
                    self._epoch,
                    self._sequence,
                    self._end or time.perf_counter(),
                    self.sample_rate,
                    self.channels,
                    sample_format=self.sample_format,
                    reason=(
                        "output_idle"
                        if (self._idle or self._closed) and not self._unknown
                        else "reference_unknown"
                    ),
                )
            )

    def begin(self) -> WriteTicket:
        """До write, без PCM/IPC/ожидания устройства."""
        with self._lock:
            now = time.perf_counter()
            if not self._closed and (self._sequence == 0 or self._idle):
                self._clock = RenderClock()
                self._epoch = time.perf_counter_ns()
                self._sequence = 1
                self._idle = False
                if self._end < now:
                    # Подтверждённый idle уже покрывает паузу до нового begin.
                    # Старый конец не означает пропуск первого write новой фразы.
                    self._end = 0.0
                self._emit(
                    RenderPacket(
                        self.source,
                        self._epoch,
                        self._sequence,
                        max(now, self._end),
                        self.sample_rate,
                        self.channels,
                        sample_format=self.sample_format,
                        reason="output_active",
                    )
                )
            return WriteTicket(self._epoch, now)

    def commit(
        self, ticket: WriteTicket, pcm: bytes, stream: Any, *, underflow: bool = False
    ) -> None:
        """После успешного write, ровно с переданными устройству samples."""
        if not pcm:
            return
        now = time.perf_counter()
        try:
            latency = float(stream.latency)
        except Exception:
            latency = 0.0
        if not math.isfinite(latency) or not 0 < latency <= 1.0:
            # Без известной задержки не выдаём неизвестный тайминг за рабочую AEC.
            with self._lock:
                if self._closed or ticket.epoch != self._epoch:
                    return
                self._unknown = True
                self._sequence += 1
                self._emit(
                    RenderPacket(
                        self.source,
                        self._epoch,
                        self._sequence,
                        now,
                        self.sample_rate,
                        self.channels,
                        sample_format=self.sample_format,
                        reason="output_latency_unknown",
                    )
                )
            return
        width = 4 if self.sample_format == "float32" else 2
        duration = len(pcm) / (width * self.channels * self.sample_rate)
        with self._lock:
            if self._closed or ticket.epoch != self._epoch:
                return
            reason = ""
            observed = max(ticket.before, now - duration) + latency
            gap = bool(self._end and ticket.before > self._end + 0.02)
            if self._unknown or underflow or gap:
                self._epoch = time.perf_counter_ns()
                self._sequence = 0
                self._end = 0.0
                self._clock = RenderClock()
                self._unknown = False
                reason = "output_underflow" if underflow else "output_gap"
            # Начало непрерывно; постоянная глубина очереди не должна
            # менять скорость reference или заставлять FIR догонять её.
            start = self._end if self._end else observed
            duration = self._clock.duration(duration, ticket.before, now)
            self._end = start + duration
            self._sequence += 1
            packet = RenderPacket(
                self.source,
                self._epoch,
                self._sequence,
                start,
                self.sample_rate,
                self.channels,
                pcm,
                self.sample_format,
                latency,
                reason,
                duration,
            )
            # Sink только bounded enqueue, под lock порядок commit/end строгий.
            self._emit(packet)

    def idle(self) -> None:
        """Writer больше не имеет PCM; известный буфер устройства доигрывает.

        Вызывать из writer после последнего write, не из GUI во время write.
        Следующий write получает новую эпоху; неизменный проверенный stream
        позволяет сохранить адаптацию при полном непрерывном reference.
        """
        with self._lock:
            if self._closed or self._idle:
                return
            self._idle = True
            self._sequence += 1
            self._emit(
                RenderPacket(
                    self.source,
                    self._epoch,
                    self._sequence,
                    self._end or time.perf_counter(),
                    self.sample_rate,
                    self.channels,
                    sample_format=self.sample_format,
                    reason="reference_unknown" if self._unknown else "output_idle",
                )
            )

    def begin_stop(self) -> None:
        """Закрыть writes, сохранив известный PCM до начала остановки.

        Исход stop ещё неизвестен. Этот маркер не подтверждает тишину и не
        превращает ранее доставленный PCM в потерянный эталон.
        """
        self.end(reason="output_stopping")

    def end(self, *, reason: str = "output_abort", drained: bool = False) -> None:
        """Закрыть epoch до abort, затем подтвердить результат остановки.

        reference_unknown инвалидирует незавершённый write, но не объявляет
        тишину. Повторный end после успешного stop/close подтверждает её.
        """
        with self._lock:
            if self._closed and not self._unknown:
                return
            self._closed = True
            self._unknown = reason in {
                "reference_unknown",
                "output_stopping",
                "output_error",
                "output_latency_unknown",
            }
            self._end = self._end if drained and self._end else time.perf_counter()
            self._sequence += 1
            self._emit(
                RenderPacket(
                    self.source,
                    self._epoch,
                    self._sequence,
                    self._end,
                    self.sample_rate,
                    self.channels,
                    sample_format=self.sample_format,
                    reason=reason,
                )
            )

    def _emit(self, packet: RenderPacket) -> None:
        if self._route_snapshot is not None:
            try:
                packet = replace(packet, route=self._route_snapshot())
            except Exception:
                packet = replace(packet, route=None)
        try:
            if self.sink is not None:
                self.sink(packet)
        except Exception:
            # Потеря доставки запрещает известную тишину и начинает новую
            # эпоху при следующем PCM. Сам transport остаётся подключённым.
            # Постоянный отказ дополнительно закрывает независимый input gate.
            self._unknown = True


def silent_source(source: str, sink: RenderSink | None) -> None:
    """У проигрывателя нет output stream при установке observer."""
    if sink is not None:
        with contextlib.suppress(Exception):
            sink(
                RenderPacket(
                    source,
                    time.perf_counter_ns(),
                    1,
                    time.perf_counter(),
                    16000,
                    1,
                    reason="output_idle",
                )
            )


def state_packet(packet: RenderPacket) -> RenderPacket:
    """Состояние без хранения звука: PCM означает активный, пока неизвестный эталон."""
    return (
        replace(packet, pcm=b"", duration=0.0, reason="reference_unknown") if packet.pcm else packet
    )


class ReferenceBridge:
    """≤512 KiB очереди, ≤128 KiB RPC, один outstanding shared PCM batch.

    Владелец shared memory — WorkerManager до Response/смерти процесса, даже
    при отмене future. Отправитель не запускает микрофон и не наследует scope
    реплики. Переполнение явно инвалидирует reference на стороне capture.
    """

    MAX_BYTES = 512 * 1024
    BATCH_BYTES = 128 * 1024
    MAX_PACKETS = 128

    def __init__(self, manager: WorkerManager) -> None:
        self._manager = manager
        self._queue: deque[RenderPacket] = deque()
        self._latest: dict[str, RenderPacket] = {}
        self._bytes = 0
        self._overflow = 0
        self._resync = False
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._enabled = False
        self._generation: int | None = None
        self._failed_generation: int | None = None
        self._revision = 0
        self._error = ""
        self._thread: threading.Thread | None = None

    def enable(self, enabled: bool) -> None:
        """Из GUI только переключатель и создание ленивого sender thread."""
        with self._lock:
            if enabled == self._enabled:
                return
            self._enabled = enabled
            self._revision += 1
            self._restore_locked()
            if enabled and self._thread is None and not self._closed.is_set():
                self._thread = threading.Thread(
                    target=self._run, name="ayris-aec-reference", daemon=True
                )
                self._thread.start()
        self._wake.set()

    def worker_ready(self, generation: int) -> None:
        """Новая подтверждённая инкарнация audio разрешает новые shared blocks.

        Повторное enable или повторный WorkerReady той же инкарнации не
        снимает блокировку после timeout: старый PCM ещё может читать worker.
        """
        with self._lock:
            if generation == self._generation:
                return
            self._generation = generation
            self._revision += 1
            self._restore_locked()
            self._error = ""
        self._wake.set()

    def status(self) -> dict[str, Any]:
        """Состояние транспорта без содержимого PCM."""
        with self._lock:
            return {
                "enabled": self._enabled,
                "generation": self._generation,
                "error": self._error,
                "queued_bytes": self._bytes,
                "blocked": self._generation is not None
                and self._failed_generation == self._generation,
            }

    def _restore_locked(self, *, lost: bool = False) -> None:
        # Snapshot инвалидирует прежний reference даже без потери PCM:
        # включение и первый WorkerReady не являются переполнением очереди.
        if lost or self._bytes:
            self._overflow += 1
        self._queue.clear()
        self._queue.extend(self._latest.values())
        self._bytes = 0
        self._resync = True

    def submit(self, packet: RenderPacket) -> None:
        """Bounded producer, без IO, преобразований PCM и ожидания RPC."""
        with self._lock:
            if packet.source not in {"tts", "ym"}:
                return
            previous = self._latest.get(packet.source)
            if previous is not None and (packet.epoch, packet.sequence) <= (
                previous.epoch,
                previous.sequence,
            ):
                return
            self._latest[packet.source] = state_packet(packet)
            if (
                self._closed.is_set()
                or not self._enabled
                or self._generation is None
                or self._failed_generation == self._generation
            ):
                return
            if len(packet.pcm) > self.BATCH_BYTES:
                self._restore_locked(lost=True)
                self._wake.set()
                return
            if (
                self._bytes + len(packet.pcm) > self.MAX_BYTES
                or len(self._queue) >= self.MAX_PACKETS
            ):
                self._restore_locked(lost=True)
                self._wake.set()
                return
            self._queue.append(packet)
            self._bytes += len(packet.pcm)
        self._wake.set()

    def close(self) -> None:
        """GUI не ждёт worker. Текущий PCM остаётся у manager до ответа."""
        self._closed.set()
        self._wake.set()
        with self._lock:
            self._queue.clear()
            self._bytes = 0

    def _batch(self) -> tuple[list[dict[str, Any]], bytes, int, bool, int | None, int]:
        items: list[dict[str, Any]] = []
        pcm = bytearray()
        with self._lock:
            if (
                not self._enabled
                or self._generation is None
                or self._failed_generation == self._generation
            ):
                return [], b"", 0, False, None, self._revision
            overflow, self._overflow = self._overflow, 0
            resync, self._resync = self._resync, False
            while self._queue and len(items) < 16:
                packet = self._queue[0]
                if len(pcm) + len(packet.pcm) > self.BATCH_BYTES:
                    break
                self._queue.popleft()
                self._bytes -= len(packet.pcm)
                data = asdict(packet)
                data.pop("pcm")
                data.update(offset=len(pcm), size=len(packet.pcm))
                items.append(data)
                pcm.extend(packet.pcm)
            generation, revision = self._generation, self._revision
        return items, bytes(pcm), overflow, resync, generation, revision

    def _run(self) -> None:
        future: Future[Any] | None = None
        sent_generation: int | None = None
        sent_overflow = 0
        while not self._closed.is_set():
            if future is not None:
                # Никаких cancel/retry с новыми блоками до завершения старого.
                if not future.done():
                    self._closed.wait(0.01)
                    continue
                try:
                    future.result()
                except Exception as exc:
                    with self._lock:
                        self._failed_generation = sent_generation
                        if sent_generation == self._generation:
                            self._error = f"{type(exc).__name__}: {exc}"
                            self._overflow += sent_overflow
                            self._restore_locked(lost=True)
                future = None
            self._wake.wait(0.01)
            self._wake.clear()
            items, pcm, overflow, resync, generation, revision = self._batch()
            if not items and not overflow and not resync:
                continue
            try:
                with self._lock:
                    if revision != self._revision or not self._enabled:
                        # Batch уже вынут из очереди: смена настройки не должна
                        # потерять ни его PCM, ни ещё не доставленный счётчик.
                        self._overflow += overflow + bool(pcm)
                        self._resync |= resync
                        continue
                sent_generation = generation
                sent_overflow = overflow
                future = self._manager.call(
                    "audio",
                    "render_reference",
                    {"items": items, "overflow": overflow, "resync": resync},
                    audio=pcm or None,
                    sample_format="int16",
                    autostart=False,
                    # Таймаут освободил бы future раньше native worker: после
                    # таймаута больше не шлём до новой инкарнации worker.
                    timeout=2.0,
                    worker_generation=generation,
                )
            except Exception as exc:
                with self._lock:
                    self._failed_generation = generation
                    if generation == self._generation:
                        self._error = f"{type(exc).__name__}: {exc}"
                        self._overflow += overflow
                        self._restore_locked(lost=True)
