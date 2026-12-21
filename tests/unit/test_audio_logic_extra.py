"""Чистая логика аудио-слоя без единого реального устройства.

Три подсистемы здесь проверяются на голом коде, без PortAudio, без нативных
библиотек синтеза и без весов моделей:

* :mod:`ayris.audio.tts.quota` — учёт символов и предупреждение о лимите
  облачного синтеза. Живёт на in-memory SQLite и на несвязанной шине событий,
  так что запись, порог сброса, предупреждение «один раз за период» и уровни
  уведомлений наблюдаемы напрямую.
* :mod:`ayris.audio.devices` — обёртки над ``sounddevice``. Реальный модуль
  подменяется фейком в ``sys.modules``, а классы потоков конструируются поверх
  фейкового сырого потока, поэтому ветки старта/остановки/закрытия/записи и
  перечисления устройств проходятся, ни разу не тронув звуковую карту.
* :mod:`ayris.audio.tts.player` — добор веток микширования, отмены по
  идентификатору и подмены устройства через фейковый :class:`PlaybackBackend`.

Всё, что осталось за кадром, требует настоящего PortAudio (например, что
``abort`` действительно роняет буфер драйвера) и вынесено в тесты с маркером
``hardware``.
"""

from __future__ import annotations

import sys
import threading
import types
from array import array
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import pytest

from ayris.audio.devices import (
    AudioDevice,
    DeviceDirection,
    PlaybackRequest,
    RawDevice,
    SoundDeviceBackend,
    StreamRequest,
    _SoundDeviceOutput,
    _SoundDeviceStream,
)
from ayris.audio.tts.base import AudioChunk
from ayris.audio.tts.player import (
    PlaybackReason,
    SpeechRequest,
    TtsPlayer,
    _MixVoice,
    _Stream,
)
from ayris.audio.tts.quota import (
    FLUSH_AFTER_CHARS,
    FLUSH_AFTER_SEC,
    QuotaTracker,
    UsageRow,
    current_period,
)
from ayris.core.database import Database
from ayris.core.errors import AudioError
from ayris.core.events import EventBus, NotificationRequested
from ayris.core.models import utc_now

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

pytestmark = pytest.mark.unit


# ======================================================================
# ayris.audio.tts.quota — учёт символов и предупреждение о лимите
# ======================================================================


@pytest.fixture
def database() -> Iterator[Database]:
    """In-memory SQLite со схемой; закрывается после теста, без файла профиля."""
    db = Database.open(":memory:")
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def bus() -> EventBus:
    """Несвязанная шина: обработчики выполняются на месте, синхронно."""
    return EventBus(thread_id=None)


def _collect(bus: EventBus) -> list[NotificationRequested]:
    """Подписать сильный приёмник и вернуть растущий список уведомлений."""
    received: list[NotificationRequested] = []
    bus.subscribe(NotificationRequested, received.append, weak=False)
    return received


def _stored(database: Database, provider: str) -> int | None:
    """Символы провайдера прямо из таблицы, минуя буфер трекера."""
    row = database.query_one("SELECT characters FROM tts_usage WHERE provider = ?", (provider,))
    return None if row is None else int(row["characters"])


class TestCurrentPeriod:
    """Месяц выставления счёта как ``YYYY-MM`` — всегда в UTC."""

    def test_a_naive_datetime_is_read_as_utc(self) -> None:
        assert current_period(datetime(2024, 3, 15, 12, 0)) == "2024-03"

    def test_an_aware_datetime_is_converted_to_utc(self) -> None:
        # +10 в первую минуту апреля — это ещё март по UTC.
        moment = datetime(2024, 4, 1, 5, 0, tzinfo=timezone(timedelta(hours=10)))
        assert current_period(moment) == "2024-03"

    def test_a_utc_datetime_keeps_its_month(self) -> None:
        assert current_period(datetime(2024, 7, 9, tzinfo=UTC)) == "2024-07"

    def test_the_default_is_the_current_utc_month(self) -> None:
        assert current_period() == datetime.now(UTC).strftime("%Y-%m")


class TestUsageRow:
    """Доля израсходованного от лимита."""

    def test_share_of_a_positive_limit(self) -> None:
        assert UsageRow("cloud", "2024-01", characters=800).share_of(1000) == 0.8

    def test_share_of_no_limit_is_zero(self) -> None:
        row = UsageRow("cloud", "2024-01", characters=800)
        assert row.share_of(0) == 0.0
        assert row.share_of(-5) == 0.0


class TestQuotaRecording:
    """Буферизация в памяти и сброс в SQLite: пороги, накопление, ошибки."""

    def test_a_small_record_waits_for_an_explicit_flush(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("cloud", 5)
        assert _stored(database, "cloud") is None
        tracker.flush()
        assert tracker.usage("cloud").characters == 5

    def test_the_character_threshold_forces_a_flush(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("cloud", FLUSH_AFTER_CHARS)
        assert _stored(database, "cloud") == FLUSH_AFTER_CHARS

    def test_an_old_buffer_flushes_on_time(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker._since = utc_now() - timedelta(seconds=FLUSH_AFTER_SEC + 5)
        tracker.record("cloud", 10)
        assert _stored(database, "cloud") == 10

    def test_blank_provider_and_nonpositive_counts_are_ignored(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("", 100)
        tracker.record("cloud", 0)
        tracker.record("cloud", -5)
        tracker.flush()
        assert tracker.all_usage() == ()

    def test_flushes_accumulate_across_records(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("cloud", 30)
        tracker.flush()
        tracker.record("cloud", 12)
        tracker.flush()
        row = tracker.usage("cloud")
        assert row.characters == 42
        assert row.requests == 2

    def test_flush_with_nothing_pending_is_safe(self, database: Database) -> None:
        QuotaTracker(database).flush()
        row = database.query_one("SELECT COUNT(*) AS n FROM tts_usage")
        assert row is not None
        assert row["n"] == 0

    def test_close_flushes_and_is_idempotent(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("cloud", 7)
        tracker.close()
        tracker.close()
        assert _stored(database, "cloud") == 7

    def test_a_database_error_drops_the_counts_without_raising(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tracker = QuotaTracker(database)
        tracker.record("cloud", 500)

        def boom(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("диск заполнен")

        monkeypatch.setattr(database, "executemany", boom)
        tracker.flush()  # ошибка проглочена, буфер очищен
        assert tracker.usage("cloud").characters == 0


class TestQuotaReading:
    """Чтение расхода: неизвестный провайдер, явный период, порядок, остаток."""

    def test_usage_is_zero_for_an_unseen_provider(self, database: Database) -> None:
        row = QuotaTracker(database).usage("nobody")
        assert row == UsageRow("nobody", current_period())

    def test_usage_counts_a_pending_record(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("cloud", 42)
        row = tracker.usage("cloud")
        assert row.characters == 42
        assert row.requests == 1

    def test_usage_reads_an_explicit_period(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("cloud", 10)
        tracker.flush()
        assert tracker.usage("cloud", current_period()).characters == 10
        assert tracker.usage("cloud", "1970-01").characters == 0

    def test_all_usage_is_sorted_by_spend(self, database: Database) -> None:
        tracker = QuotaTracker(database)
        tracker.record("a", 100)
        tracker.record("b", 300)
        tracker.record("c", 200)
        tracker.flush()
        rows = tracker.all_usage()
        assert [row.provider for row in rows] == ["b", "c", "a"]
        assert [row.characters for row in rows] == [300, 200, 100]

    def test_remaining_is_negative_without_a_limit(self, database: Database) -> None:
        assert QuotaTracker(database).remaining("cloud") == -1

    def test_remaining_counts_down_from_the_limit(self, database: Database) -> None:
        tracker = QuotaTracker(database, limits={"cloud": 1000})
        tracker.record("cloud", 300)
        assert tracker.remaining("cloud") == 700

    def test_remaining_never_reports_below_zero(self, database: Database) -> None:
        tracker = QuotaTracker(database, limits={"cloud": 1000})
        tracker.record("cloud", 1500)
        assert tracker.remaining("cloud") == 0


class TestQuotaWarnings:
    """Предупреждение о лимите: один раз за период, уровень, форматирование."""

    def test_a_warning_fires_when_the_ratio_is_crossed(
        self, database: Database, bus: EventBus
    ) -> None:
        received = _collect(bus)
        tracker = QuotaTracker(database, bus=bus, limits={"cloud": 1000})
        tracker.record("cloud", 800)
        tracker.flush()
        assert len(received) == 1
        note = received[0]
        assert note.level == "warning"
        assert note.title == "Лимит синтеза речи: cloud"
        assert "(80%)" in note.message
        assert "Осталось немного." in note.message

    def test_thousands_are_grouped_with_spaces(self, database: Database, bus: EventBus) -> None:
        received = _collect(bus)
        tracker = QuotaTracker(database, bus=bus, limits={"cloud": 10000})
        tracker.record("cloud", 8000)  # >= FLUSH_AFTER_CHARS: сброс сам собой
        assert len(received) == 1
        assert "8 000" in received[0].message
        assert "10 000" in received[0].message

    def test_an_exhausted_quota_is_reported_as_an_error(
        self, database: Database, bus: EventBus
    ) -> None:
        received = _collect(bus)
        tracker = QuotaTracker(database, bus=bus, limits={"cloud": 1000})
        tracker.record("cloud", 1000)
        tracker.flush()
        assert len(received) == 1
        assert received[0].level == "error"
        assert "Синтез переключится на локальный голос." in received[0].message

    def test_the_warning_fires_once_until_the_limits_change(
        self, database: Database, bus: EventBus
    ) -> None:
        received = _collect(bus)
        tracker = QuotaTracker(database, bus=bus, limits={"cloud": 1000})
        tracker.record("cloud", 800)
        tracker.flush()
        assert len(received) == 1
        tracker.record("cloud", 50)
        tracker.flush()
        assert len(received) == 1  # тот же период — молчок
        tracker.set_limits({"cloud": 1000})  # сбрасывает отметку «уже предупредили»
        tracker.record("cloud", 50)
        tracker.flush()
        assert len(received) == 2

    def test_a_tracker_without_a_bus_still_records(self, database: Database) -> None:
        tracker = QuotaTracker(database, limits={"cloud": 1000})
        tracker.record("cloud", 900)
        assert tracker.usage("cloud").characters == 900

    def test_a_limit_without_a_usage_row_warns_nobody(
        self, database: Database, bus: EventBus
    ) -> None:
        received = _collect(bus)
        tracker = QuotaTracker(database, bus=bus, limits={"ghost": 500})
        tracker._check_limit_locked("ghost", "1999-01")
        assert received == []


# ======================================================================
# ayris.audio.devices — обёртки над sounddevice без единого устройства
# ======================================================================


class _FakeRawStream:
    """Замена ``sounddevice.RawInputStream``/``RawOutputStream``.

    Каждый метод отмечает, что его вызвали, и по требованию бросает
    исключение — так проходятся и успешные, и провальные ветки обёрток без
    единого обращения к PortAudio.
    """

    def __init__(
        self,
        *,
        active: bool = True,
        fail: frozenset[str] = frozenset(),
    ) -> None:
        self._active = active
        self._fail = fail
        self.on_write: Callable[[], None] | None = None
        self.on_stop: Callable[[], None] | None = None
        self.started = 0
        self.stopped = 0
        self.aborted = 0
        self.closed = 0
        self.close_ignore_errors: bool | None = None
        self.abort_ignore_errors: bool | None = None
        self.stop_ignore_errors: bool | None = None
        self.writes: list[bytes] = []

    @property
    def active(self) -> bool:
        if "active" in self._fail:
            raise RuntimeError("устройство отвалилось")
        return self._active

    def start(self) -> None:
        self.started += 1
        if "start" in self._fail:
            raise RuntimeError("не запускается")

    def stop(self, *, ignore_errors: bool = False) -> None:
        self.stopped += 1
        self.stop_ignore_errors = ignore_errors
        if self.on_stop is not None:
            self.on_stop()
        if "stop" in self._fail:
            raise RuntimeError("не останавливается")

    def abort(self, *, ignore_errors: bool = False) -> None:
        self.aborted += 1
        self.abort_ignore_errors = ignore_errors
        if "abort" in self._fail:
            raise RuntimeError("не прерывается")

    def write(self, pcm: bytes) -> None:
        if self.on_write is not None:
            self.on_write()
        if "write" in self._fail:
            raise RuntimeError("запись не удалась")
        self.writes.append(bytes(pcm))

    def close(self, *, ignore_errors: bool = False) -> None:
        self.closed += 1
        self.close_ignore_errors = ignore_errors
        if "close" in self._fail:
            raise RuntimeError("не закрывается")


def _ignore_callback(_pcm: bytes, _overflow: bool) -> None:
    """Приёмник захвата, который выбрасывает всё, что ему дали."""


class TestDeviceMetadata:
    """Направление устройства и подпись в комбобоксе."""

    def test_output_names_its_role_and_hint(self) -> None:
        assert DeviceDirection.OUTPUT.role == "воспроизведения"
        assert "наушники" in DeviceDirection.OUTPUT.missing_hint.lower()

    def test_input_names_its_role_and_hint(self) -> None:
        assert DeviceDirection.INPUT.role == "записи"
        assert "микрофон" in DeviceDirection.INPUT.missing_hint.lower()

    def test_a_label_without_a_host_api_is_just_the_name(self) -> None:
        device = AudioDevice(id="x", name="Наушники", direction=DeviceDirection.OUTPUT, index=0)
        assert device.label == "Наушники"

    def test_a_label_with_a_host_api_is_annotated(self) -> None:
        device = AudioDevice(
            id="x",
            name="Наушники",
            direction=DeviceDirection.OUTPUT,
            index=0,
            host_api="WASAPI",
        )
        assert device.label == "Наушники (WASAPI)"


class TestSoundDeviceStream:
    """Обёртка захвата: формат, живость, старт/стоп/закрытие и их ошибки."""

    def test_it_exposes_the_negotiated_format(self) -> None:
        stream = _SoundDeviceStream(_FakeRawStream(), 16000, 1)
        assert stream.sample_rate == 16000
        assert stream.channels == 1

    def test_active_reflects_the_raw_stream(self) -> None:
        assert _SoundDeviceStream(_FakeRawStream(active=True), 16000, 1).active is True

    def test_active_is_false_once_closed(self) -> None:
        stream = _SoundDeviceStream(_FakeRawStream(active=True), 16000, 1)
        stream.close()
        assert stream.active is False

    def test_active_swallows_a_dead_device(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"active"}))
        assert _SoundDeviceStream(raw, 16000, 1).active is False

    def test_start_runs_the_device(self) -> None:
        raw = _FakeRawStream()
        _SoundDeviceStream(raw, 16000, 1).start()
        assert raw.started == 1

    def test_start_wraps_a_failure_as_audio_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"start"}))
        with pytest.raises(AudioError, match="cannot start audio stream"):
            _SoundDeviceStream(raw, 16000, 1).start()

    def test_stop_keeps_the_device_open(self) -> None:
        raw = _FakeRawStream()
        _SoundDeviceStream(raw, 16000, 1).stop()
        assert raw.stopped == 1

    def test_stop_is_a_noop_after_close(self) -> None:
        raw = _FakeRawStream()
        stream = _SoundDeviceStream(raw, 16000, 1)
        stream.close()
        stream.stop()
        assert raw.stopped == 0

    def test_stop_swallows_a_device_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"stop"}))
        _SoundDeviceStream(raw, 16000, 1).stop()
        assert raw.stopped == 1

    def test_close_is_idempotent_and_ignores_errors(self) -> None:
        raw = _FakeRawStream()
        stream = _SoundDeviceStream(raw, 16000, 1)
        stream.close()
        stream.close()
        assert raw.closed == 1
        assert raw.close_ignore_errors is True

    def test_close_swallows_a_device_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"close"}))
        _SoundDeviceStream(raw, 16000, 1).close()
        assert raw.closed == 1


class TestSoundDeviceOutput:
    """Обёртка воспроизведения: запись, drain, пропуск закрытого потока, abort."""

    def test_it_exposes_the_negotiated_format(self) -> None:
        out = _SoundDeviceOutput(_FakeRawStream(), 48000, 2)
        assert out.sample_rate == 48000
        assert out.channels == 2

    def test_active_reflects_the_raw_stream(self) -> None:
        assert _SoundDeviceOutput(_FakeRawStream(active=True), 48000, 2).active is True

    def test_active_is_false_once_closed(self) -> None:
        out = _SoundDeviceOutput(_FakeRawStream(active=True), 48000, 2)
        out.close()
        assert out.active is False

    def test_active_swallows_a_dead_device(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"active"}))
        assert _SoundDeviceOutput(raw, 48000, 2).active is False

    def test_start_runs_the_device(self) -> None:
        raw = _FakeRawStream()
        _SoundDeviceOutput(raw, 48000, 2).start()
        assert raw.started == 1

    def test_start_wraps_a_failure_as_audio_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"start"}))
        with pytest.raises(AudioError, match="cannot start output stream"):
            _SoundDeviceOutput(raw, 48000, 2).start()

    def test_writing_nothing_is_skipped(self) -> None:
        raw = _FakeRawStream()
        _SoundDeviceOutput(raw, 48000, 2).write(b"")
        assert raw.writes == []

    def test_writing_to_a_closed_stream_is_skipped(self) -> None:
        raw = _FakeRawStream()
        out = _SoundDeviceOutput(raw, 48000, 2)
        out.close()
        out.write(b"\x01\x00")
        assert raw.writes == []

    def test_a_write_reaches_the_device(self) -> None:
        raw = _FakeRawStream()
        _SoundDeviceOutput(raw, 48000, 2).write(b"\x01\x00")
        assert raw.writes == [b"\x01\x00"]

    def test_a_lost_device_becomes_an_audio_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"write"}))
        with pytest.raises(AudioError, match="cannot write to output stream"):
            _SoundDeviceOutput(raw, 48000, 2).write(b"\x01\x00")

    def test_a_write_racing_a_close_is_swallowed(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"write"}))
        out = _SoundDeviceOutput(raw, 48000, 2)
        raw.on_write = out.close  # закрытие успевает до броска исключения
        out.write(b"\x01\x00")  # ошибки нет: поток уже помечен закрытым

    def test_stop_aborts_the_buffer(self) -> None:
        raw = _FakeRawStream()
        assert _SoundDeviceOutput(raw, 48000, 2).stop() is True
        assert raw.aborted == 1
        assert raw.abort_ignore_errors is False

    def test_stop_is_a_noop_after_close(self) -> None:
        raw = _FakeRawStream()
        out = _SoundDeviceOutput(raw, 48000, 2)
        out.close()
        out.stop()
        assert raw.aborted == 0

    def test_stop_swallows_a_device_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"abort"}))
        assert _SoundDeviceOutput(raw, 48000, 2).stop() is False
        assert raw.aborted == 1

    def test_drain_plays_out_the_buffer_without_aborting_it(self) -> None:
        raw = _FakeRawStream()
        assert _SoundDeviceOutput(raw, 48000, 2).drain() is True
        assert raw.stopped == 1
        assert raw.stop_ignore_errors is False
        assert raw.aborted == 0

    def test_drain_reports_a_device_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"stop"}))
        assert _SoundDeviceOutput(raw, 48000, 2).drain() is False
        assert raw.stopped == 1
        assert raw.aborted == 0

    def test_drain_cannot_confirm_a_closed_stream(self) -> None:
        raw = _FakeRawStream()
        out = _SoundDeviceOutput(raw, 48000, 2)
        out.close()
        assert out.drain() is False
        assert raw.stopped == 0

    def test_close_during_drain_cannot_confirm_the_buffer(self) -> None:
        raw = _FakeRawStream()
        out = _SoundDeviceOutput(raw, 48000, 2)
        raw.on_stop = out.close
        assert out.drain() is False
        assert raw.stopped == 1
        assert raw.closed == 1

    @pytest.mark.parametrize("abort_fails", [False, True])
    def test_abort_during_drain_cannot_confirm_the_buffer(self, abort_fails: bool) -> None:
        raw = _FakeRawStream(fail=frozenset({"abort"}) if abort_fails else frozenset())
        out = _SoundDeviceOutput(raw, 48000, 2)
        raw.on_stop = out.stop
        assert out.drain() is False
        assert raw.stopped == 1
        assert raw.aborted == 1

    def test_abort_from_another_thread_releases_drain(self, monkeypatch) -> None:
        raw = _FakeRawStream()
        out = _SoundDeviceOutput(raw, 48000, 2)
        entered, released = threading.Event(), threading.Event()
        results: list[bool] = []

        def wait_for_abort() -> None:
            entered.set()
            assert released.wait(3), "abort заблокирован незавершённым drain"

        def abort(*, ignore_errors: bool) -> None:
            assert not ignore_errors
            released.set()

        raw.on_stop = wait_for_abort
        monkeypatch.setattr(raw, "abort", abort)
        writer = threading.Thread(target=lambda: results.append(out.drain()))
        writer.start()
        try:
            assert entered.wait(3)
            assert out.stop() is True
        finally:
            released.set()
            writer.join(3)
        assert not writer.is_alive()
        assert results == [False]

    def test_abort_before_drain_requires_a_successful_restart(self) -> None:
        raw = _FakeRawStream()
        out = _SoundDeviceOutput(raw, 48000, 2)
        assert out.stop() is True
        assert out.drain() is False
        assert raw.stopped == 0
        out.start()
        assert out.drain() is True
        assert raw.stopped == 1

    def test_close_is_idempotent_and_reports_success(self) -> None:
        raw = _FakeRawStream()
        out = _SoundDeviceOutput(raw, 48000, 2)
        assert out.close() is True
        assert out.close() is True
        assert raw.closed == 1
        assert raw.close_ignore_errors is False

    def test_close_swallows_a_device_error(self) -> None:
        raw = _FakeRawStream(fail=frozenset({"close"}))
        out = _SoundDeviceOutput(raw, 48000, 2)
        assert out.close() is False
        assert out.close() is False
        assert out.stop() is False
        assert raw.closed == 1


class _FakeSd:
    """Замена модуля ``sounddevice`` в ``sys.modules``.

    Отдаёт заранее заданные списки устройств и хост-API, считает пересканы и
    открытия потоков и по требованию роняет любой из вызовов PortAudio.
    """

    def __init__(
        self,
        *,
        devices: list[dict[str, Any]] | None = None,
        host_apis: list[dict[str, Any]] | None = None,
        default_device: tuple[Any, Any] = (0, 1),
        fail: frozenset[str] = frozenset(),
    ) -> None:
        self._devices = devices if devices is not None else []
        self._host_apis = host_apis if host_apis is not None else []
        self.default = types.SimpleNamespace(device=default_device)
        self._fail = fail
        self.rescans = 0
        self.reinits = 0
        self.last_input_callback: Callable[..., None] | None = None
        self.last_output: _FakeRawStream | None = None
        self.checked: list[dict[str, Any]] = []

    def query_devices(self) -> list[dict[str, Any]]:
        if "query" in self._fail:
            raise RuntimeError("PortAudio упал")
        return self._devices

    def query_hostapis(self) -> list[dict[str, Any]]:
        return self._host_apis

    def _terminate(self) -> None:
        if "rescan" in self._fail:
            raise RuntimeError("terminate упал")
        self.rescans += 1

    def _initialize(self) -> None:
        self.reinits += 1

    def RawInputStream(self, **kwargs: Any) -> _FakeRawStream:  # noqa: N802 - зеркалит sounddevice
        if "open_input" in self._fail:
            raise RuntimeError("устройство занято")
        self.last_input_callback = kwargs.get("callback")
        return _FakeRawStream()

    def check_input_settings(self, **kwargs: Any) -> None:
        self.checked.append(kwargs)
        if "unsupported" in self._fail:
            raise ValueError("формат не поддерживается")

    def RawOutputStream(self, **kwargs: Any) -> _FakeRawStream:  # noqa: N802 - зеркалит sounddevice
        if "open_output" in self._fail:
            raise RuntimeError("устройство занято")
        stream = _FakeRawStream()
        self.last_output = stream
        return stream


def _backend_with(monkeypatch: pytest.MonkeyPatch, sd: _FakeSd) -> SoundDeviceBackend:
    """Подсунуть фейковый модуль в ``sys.modules`` и вернуть свежий бэкенд."""
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    return SoundDeviceBackend()


class TestSoundDeviceBackend:
    """Бэкенд PortAudio через подменённый ``sounddevice``."""

    def test_a_missing_library_is_an_audio_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "sounddevice", None)
        with pytest.raises(AudioError, match="unavailable"):
            SoundDeviceBackend().raw_devices()

    def test_devices_are_mapped_from_the_library(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd(
            devices=[
                {
                    "name": "Микрофон",
                    "hostapi": 0,
                    "max_input_channels": 2,
                    "max_output_channels": 0,
                    "default_samplerate": 44100.0,
                },
                {
                    "name": "Динамики",
                    "hostapi": 0,
                    "max_input_channels": 0,
                    "max_output_channels": 2,
                    "default_samplerate": 48000.0,
                },
            ],
            host_apis=[{"name": "MME"}],
            default_device=(0, 1),
        )
        devices = _backend_with(monkeypatch, sd).raw_devices()
        assert len(devices) == 2
        assert devices[0].name == "Микрофон"
        assert devices[0].host_api == "MME"
        assert devices[0].max_input_channels == 2
        assert devices[0].default_input is True
        assert devices[1].default_output is True
        assert devices[1].default_sample_rate == 48000.0

    def test_wdm_ks_variants_are_dropped_keeping_real_indices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # PortAudio lists the same microphone under every host API; the WDM-KS
        # copy cannot be opened the way Ayris captures, so it must not reach the
        # device list — while the survivors keep their original PortAudio index,
        # which is what a stream is opened by.
        sd = _FakeSd(
            devices=[
                {"name": "Микрофон", "hostapi": 0, "max_input_channels": 1},
                {"name": "Микрофон", "hostapi": 1, "max_input_channels": 2},
                {"name": "Микрофон", "hostapi": 2, "max_input_channels": 2},
            ],
            host_apis=[{"name": "MME"}, {"name": "Windows WDM-KS"}, {"name": "Windows WASAPI"}],
            default_device=(0, -1),
        )
        devices = _backend_with(monkeypatch, sd).raw_devices()
        assert [d.host_api for d in devices] == ["MME", "Windows WASAPI"]
        assert [d.index for d in devices] == [0, 2]

    def test_a_missing_name_and_host_api_get_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sd = _FakeSd(
            devices=[{"max_input_channels": 1}, {"name": "X", "hostapi": 9}],
            host_apis=[{"name": "MME"}],
            default_device=(-1, -1),
        )
        devices = _backend_with(monkeypatch, sd).raw_devices()
        assert devices[0].name == "device 0"
        assert devices[0].host_api == ""  # индекс -1: нет хост-API
        assert devices[1].host_api == ""  # индекс 9 вне диапазона
        assert all(not d.default_input and not d.default_output for d in devices)

    def test_bad_defaults_fall_back_to_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd(
            devices=[{"name": "A", "hostapi": 0, "max_output_channels": 2}],
            host_apis=[{"name": "MME"}],
            default_device=("x", "y"),
        )
        devices = _backend_with(monkeypatch, sd).raw_devices()
        assert devices[0].default_output is False

    def test_an_enumeration_failure_is_an_audio_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sd = _FakeSd(fail=frozenset({"query"}))
        with pytest.raises(AudioError, match="cannot enumerate audio devices"):
            _backend_with(monkeypatch, sd).raw_devices()

    def test_the_module_is_imported_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd(devices=[], host_apis=[])
        backend = _backend_with(monkeypatch, sd)
        backend.raw_devices()
        backend.raw_devices()
        assert backend._module is sd  # второй вызов берёт закэшированный модуль

    def test_refresh_reinitialises_portaudio(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd()
        _backend_with(monkeypatch, sd).refresh()
        assert sd.rescans == 1
        assert sd.reinits == 1

    def test_refresh_swallows_a_rescan_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd(fail=frozenset({"rescan"}))
        _backend_with(monkeypatch, sd).refresh()  # без исключения
        assert sd.reinits == 0

    def test_opening_an_input_stream_shims_the_callback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sd = _FakeSd()
        backend = _backend_with(monkeypatch, sd)
        received: list[tuple[bytes, bool]] = []

        def sink(pcm: bytes, overflow: bool) -> None:
            received.append((pcm, overflow))

        request = StreamRequest(device_index=0, sample_rate=16000, channels=1, block_frames=320)
        stream = backend.open_input_stream(request, sink)
        assert stream.sample_rate == 16000
        assert stream.channels == 1
        assert sd.last_input_callback is not None
        sd.last_input_callback(b"abcd", 2, None, 7)
        assert received == [(b"abcd", True)]

    def test_opening_an_input_stream_wraps_a_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd(fail=frozenset({"open_input"}))
        backend = _backend_with(monkeypatch, sd)
        request = StreamRequest(device_index=3, sample_rate=16000, channels=1, block_frames=320)
        with pytest.raises(AudioError, match="cannot open device 3"):
            backend.open_input_stream(request, _ignore_callback)

    @pytest.mark.parametrize(
        "host,version,description,platform,expected",
        [
            (
                "Windows WASAPI",
                0x130700,
                "PortAudio V19.7.0-devel, revision unknown",
                "win32",
                True,
            ),
            ("MME", 0x130700, "PortAudio V19.7.0-devel, revision unknown", "win32", False),
            ("Windows WASAPI", 0x130800, "PortAudio V19.8.0", "win32", False),
            ("Windows WASAPI", 0x130700, "custom patched build", "win32", False),
            (
                "Windows WASAPI",
                0x130700,
                "PortAudio V19.7.0-devel, revision unknown",
                "linux",
                False,
            ),
        ],
    )
    def test_legacy_clock_requires_exact_host_and_runtime(
        self, monkeypatch, host, version, description, platform, expected
    ) -> None:
        fake = types.SimpleNamespace(
            get_portaudio_version=lambda: (version, description),
            query_devices=lambda _index: {"hostapi": 2},
            query_hostapis=lambda _index: {"name": host},
        )
        monkeypatch.setattr("ayris.audio.devices.sys.platform", platform)
        assert SoundDeviceBackend._legacy_wasapi_timing(fake, 0) is expected

    @pytest.mark.parametrize("timed", [True, False])
    def test_only_legacy_timed_capture_uses_native_blocks(self, monkeypatch, timed) -> None:
        sd = _FakeSd()
        opened = []
        raw = _FakeRawStream()
        raw.time = 50.0

        def open_stream(**kwargs: Any) -> _FakeRawStream:
            opened.append(kwargs)
            return raw

        sd.RawInputStream = open_stream
        monkeypatch.setattr(SoundDeviceBackend, "_legacy_wasapi_timing", lambda *_args: True)
        monkeypatch.setattr("ayris.audio.clock.perf_counter", lambda: 100.0)
        frames = []
        sink = (
            types.SimpleNamespace(timed=lambda *args: frames.append(args))
            if timed
            else _ignore_callback
        )
        request = StreamRequest(device_index=0, sample_rate=48000, channels=2, block_frames=960)
        _backend_with(monkeypatch, sd).open_input_stream(request, sink)
        assert opened[0]["blocksize"] == (0 if timed else 960)
        opened[0]["callback"](
            bytes(480 * 2 * 2),
            480,
            types.SimpleNamespace(inputBufferAdcTime=50.01, currentTime=50.0),
            False,
        )
        if timed:
            assert frames[0][2] == pytest.approx(99.99)

    def test_unknown_legacy_runtime_preserves_normal_clock_policy(self) -> None:
        assert SoundDeviceBackend._legacy_wasapi_timing(types.SimpleNamespace(), 0) is False

    def test_supports_rate_is_true_when_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd()
        backend = _backend_with(monkeypatch, sd)
        request = StreamRequest(device_index=0, sample_rate=16000, channels=1, block_frames=320)
        assert backend.supports_rate(request) is True
        assert sd.checked

    def test_supports_rate_is_false_when_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd(fail=frozenset({"unsupported"}))
        backend = _backend_with(monkeypatch, sd)
        request = StreamRequest(device_index=0, sample_rate=16000, channels=1, block_frames=320)
        assert backend.supports_rate(request) is False

    def test_opening_an_output_stream_starts_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sd = _FakeSd()
        backend = _backend_with(monkeypatch, sd)
        request = PlaybackRequest(device_index=1, sample_rate=48000, channels=2, block_frames=960)
        stream = backend.open_output_stream(request)
        assert stream.sample_rate == 48000
        assert stream.channels == 2
        assert sd.last_output is not None

    def test_opening_an_output_stream_wraps_a_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sd = _FakeSd(fail=frozenset({"open_output"}))
        backend = _backend_with(monkeypatch, sd)
        request = PlaybackRequest(device_index=2, sample_rate=48000, channels=2, block_frames=960)
        with pytest.raises(AudioError, match="cannot open output device 2"):
            backend.open_output_stream(request)


class TestLiveBluetoothDevices:
    """Живое перечисление Bluetooth-выходов без рестарта PortAudio и безопасный рескан."""

    def test_merge_adds_hotplugged_bluetooth_and_drops_disconnected_wasapi(self) -> None:
        from ayris.audio.devices import (
            UNSCANNED_DEVICE_INDEX,
            DeviceDirection,
            RawDevice,
            _build_device_list,
            merge_live_wasapi_devices,
        )

        cached = (
            RawDevice(
                index=4,
                name="Динамики (6- USB Audio Device)",
                host_api="MME",
                max_output_channels=2,
                default_output=True,
            ),
            RawDevice(
                index=14,
                name="Динамики (6- USB Audio Device)",
                host_api="Windows WASAPI",
                max_output_channels=2,
                default_sample_rate=48000.0,
                host_default_output=True,
            ),
            RawDevice(
                index=15,
                name="Наушники (Old BT)",
                host_api="Windows WASAPI",
                max_output_channels=2,
                default_sample_rate=48000.0,
            ),
        )
        live = (
            RawDevice(
                index=UNSCANNED_DEVICE_INDEX,
                name="Динамики (6- USB Audio Device)",
                host_api="Windows WASAPI",
                max_output_channels=2,
                default_sample_rate=48000.0,
                host_default_output=False,
            ),
            RawDevice(
                index=UNSCANNED_DEVICE_INDEX,
                name="Наушники (BTSP4)",
                host_api="Windows WASAPI",
                max_output_channels=2,
                default_sample_rate=48000.0,
                default_output=True,
                host_default_output=True,
            ),
            RawDevice(
                index=UNSCANNED_DEVICE_INDEX,
                name="Головной телефон (REDMI Buds 8 Lite Hands-Free)",
                host_api="Windows WASAPI",
                max_output_channels=1,
                default_sample_rate=16000.0,
            ),
        )
        merged = merge_live_wasapi_devices(cached, live)
        wasapi_outputs = _build_device_list(merged, DeviceDirection.OUTPUT, raw=True)
        assert [dev.name for dev in wasapi_outputs] == [
            "Динамики (USB Audio Device)",
            "Наушники (BTSP4)",
            "Головной телефон (REDMI Buds 8 Lite Hands-Free)",
        ]
        # Existing PortAudio device keeps its real index; new Bluetooth gets sentinel -1.
        assert wasapi_outputs[0].index == 14
        assert wasapi_outputs[1].index == UNSCANNED_DEVICE_INDEX
        assert wasapi_outputs[1].is_default is True
        assert wasapi_outputs[0].is_default is False
        # Disconnected "Old BT" is no longer returned.
        assert all("Old BT" not in dev.name for dev in wasapi_outputs)

        # In non-RAW mode, new Bluetooth default wins over stale MME default.
        all_outputs = _build_device_list(merged, DeviceDirection.OUTPUT, raw=False)
        bt_dev = next(dev for dev in all_outputs if dev.name == "Наушники (BTSP4)")
        mme_dev = next(dev for dev in all_outputs if dev.host_api == "MME")
        assert bt_dev.is_default is True
        assert mme_dev.is_default is False

    def test_resolve_playback_device_rescans_portaudio_for_hotplugged_bluetooth(self) -> None:
        from contextlib import contextmanager

        from ayris.audio.devices import (
            RawDevice,
            register_portaudio_owner,
            resolve_playback_device,
        )

        events: list[str] = []

        class _HotplugBackend:
            def __init__(self) -> None:
                self.refreshed = 0
                self._items = [
                    RawDevice(
                        index=1,
                        name="Динамики (USB Audio Device)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        default_sample_rate=48000.0,
                        host_default_output=True,
                    )
                ]

            def raw_devices(self) -> tuple[RawDevice, ...]:
                return tuple(self._items)

            def refresh(self) -> None:
                events.append("refresh")
                self.refreshed += 1
                self._items.append(
                    RawDevice(
                        index=5,
                        name="Наушники (BTSP4)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        default_sample_rate=48000.0,
                    )
                )

        class _Owner:
            @contextmanager
            def suspend(self) -> Iterator[bool]:
                events.append("suspend_enter")
                try:
                    yield True
                finally:
                    events.append("suspend_exit")

        other = _Owner()
        caller = _Owner()
        unreg_other = register_portaudio_owner(other, other.suspend)
        unreg_caller = register_portaudio_owner(caller, caller.suspend)
        try:
            backend = _HotplugBackend()
            dev, eff_raw = resolve_playback_device(
                backend,
                "output:windows wasapi:наушники (btsp4)",
                fallback=False,
                raw=True,
                owner=caller,
            )
            assert dev.index == 5
            assert dev.name == "Наушники (BTSP4)"
            assert eff_raw is True
            assert backend.refreshed == 1
            # Other owner was suspended around refresh; caller was excluded.
            assert events == ["suspend_enter", "refresh", "suspend_exit"]
        finally:
            unreg_other()
            unreg_caller()

    def test_rescan_portaudio_is_skipped_if_owner_is_busy(self) -> None:
        from contextlib import contextmanager

        from ayris.audio.devices import register_portaudio_owner, rescan_portaudio

        class _BusyOwner:
            @contextmanager
            def suspend(self) -> Iterator[bool]:
                yield False

        class _Backend:
            def __init__(self) -> None:
                self.refreshed = 0

            def raw_devices(self) -> tuple[Any, ...]:
                return ()

            def refresh(self) -> None:
                self.refreshed += 1

        busy = _BusyOwner()
        unreg = register_portaudio_owner(busy, busy.suspend)
        try:
            backend = _Backend()
            assert rescan_portaudio(backend) is False
            assert backend.refreshed == 0
        finally:
            unreg()

    def test_resolve_playback_device_falls_back_to_directsound_or_mme_if_wasapi_skips_bt(
        self,
    ) -> None:
        from ayris.audio.devices import RawDevice, resolve_playback_device

        class _WasapiSkipsBtBackend:
            def raw_devices(self) -> tuple[RawDevice, ...]:
                return (
                    RawDevice(
                        index=1,
                        name="Динамики (USB Audio Device)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        host_default_output=True,
                    ),
                    RawDevice(
                        index=8,
                        name="Головной телефон (REDMI Buds 8 ",
                        host_api="MME",
                        max_output_channels=1,
                        default_sample_rate=16000.0,
                    ),
                )

            def refresh(self) -> None:
                pass

        dev, eff_raw = resolve_playback_device(
            _WasapiSkipsBtBackend(),
            "output:windows wasapi:головной телефон (redmi buds 8 lite hands-free)",
            fallback=False,
            raw=True,
        )
        assert dev.index == 8
        assert dev.host_api == "MME"
        assert eff_raw is False

    def test_resolve_playback_device_rescans_when_live_default_moves_to_bluetooth(self) -> None:
        from ayris.audio.devices import (
            UNSCANNED_DEVICE_INDEX,
            RawDevice,
            resolve_playback_device,
        )

        class _DefaultMovedBackend:
            def __init__(self) -> None:
                self.refreshed = 0
                self._cached = [
                    RawDevice(
                        index=1,
                        name="Динамики (USB Audio Device)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        host_default_output=True,
                    )
                ]

            def raw_devices(self) -> tuple[RawDevice, ...]:
                return tuple(self._cached)

            def live_raw_devices(self) -> tuple[RawDevice, ...]:
                return (
                    RawDevice(
                        index=1,
                        name="Динамики (USB Audio Device)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        host_default_output=False,
                    ),
                    RawDevice(
                        index=UNSCANNED_DEVICE_INDEX if not self.refreshed else 6,
                        name="Наушники (SRB53)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        host_default_output=True,
                    ),
                )

            def refresh(self) -> None:
                self.refreshed += 1
                self._cached = [
                    RawDevice(
                        index=1,
                        name="Динамики (USB Audio Device)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        host_default_output=False,
                    ),
                    RawDevice(
                        index=6,
                        name="Наушники (SRB53)",
                        host_api="Windows WASAPI",
                        max_output_channels=2,
                        host_default_output=True,
                    ),
                ]

        backend = _DefaultMovedBackend()
        dev, eff_raw = resolve_playback_device(backend, "", fallback=False, raw=True)
        assert backend.refreshed == 1
        assert dev.index == 6
        assert dev.name == "Наушники (SRB53)"
        assert eff_raw is True

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Core Audio only")
    def test_live_windows_wasapi_query_runs_cleanly_without_warnings(self) -> None:
        import warnings

        from ayris.audio.devices import _query_windows_wasapi_endpoints

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = _query_windows_wasapi_endpoints()
            second = _query_windows_wasapi_endpoints()
        assert first is not None
        assert second is not None
        assert not caught


# ======================================================================
# ayris.audio.tts.player — детерминированные ветки без потока-писателя
# ======================================================================


def _tone(ms: int, sample_rate: int, *, level: int = 6000) -> bytes:
    """Ненулевой ``int16``-PCM нужной длины (постоянный отсчёт — этого хватает)."""
    frames = max(1, sample_rate * ms // 1000)
    return array("h", [level] * frames).tobytes()


class _FakeOutStream:
    """Минимальный :class:`OutputStream`: пишет в список, по флагу роняет запись."""

    def __init__(self, sample_rate: int, channels: int, *, fail_write: bool = False) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._fail_write = fail_write
        self.writes: list[bytes] = []
        self.started = 0
        self.stopped = 0
        self.closed = 0
        #: Побочный эффект перед записью — тест ставит отмену прямо в момент write.
        self.on_write: Callable[[], None] | None = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def active(self) -> bool:
        return True

    def start(self) -> None:
        self.started += 1

    def write(self, pcm: bytes) -> None:
        if self.on_write is not None:
            self.on_write()
        if self._fail_write:
            raise AudioError("устройство потеряно")
        self.writes.append(bytes(pcm))

    def stop(self) -> None:
        self.stopped += 1

    def close(self) -> None:
        self.closed += 1


class _FakeOutBackend:
    """Бэкенд с одним выходным устройством; поток нужен лишь для конструктора."""

    def __init__(self, *, channels: int = 1) -> None:
        self._channels = channels
        self.opened: list[PlaybackRequest] = []

    def raw_devices(self) -> tuple[RawDevice, ...]:
        return (
            RawDevice(
                index=0,
                name="Динамики",
                host_api="MME",
                max_output_channels=self._channels,
                default_output=True,
            ),
        )

    def refresh(self) -> None:
        pass

    def open_output_stream(self, request: PlaybackRequest) -> _FakeOutStream:
        self.opened.append(request)
        return _FakeOutStream(request.sample_rate, request.channels)


class TestPlayerConstruction:
    """Конструктор, наблюдатели и смена устройства без запуска потока."""

    def test_a_player_without_a_backend_builds_the_default(self) -> None:
        # _default_backend() строит SoundDeviceBackend, но PortAudio при этом
        # не трогается — модуль импортируется лениво, только при открытии потока.
        player = TtsPlayer(volume=0.5)
        assert player.volume == 0.5
        assert player.running is False

    def test_the_volume_is_clamped(self) -> None:
        assert TtsPlayer(_FakeOutBackend(), volume=5.0).volume == 1.0
        assert TtsPlayer(_FakeOutBackend(), volume=-1.0).volume == 0.0

    def test_set_observers_replaces_only_what_is_given(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        calls: list[str] = []

        def on_started(_request: SpeechRequest, _ms: int) -> None:
            calls.append("started")

        def on_finished(_request: SpeechRequest, _reason: str) -> None:
            calls.append("finished")

        player.set_observers(on_started=on_started, on_finished=on_finished)
        player.set_observers()  # оба None — ничего не меняет
        player._on_started(SpeechRequest(), 0)
        player._on_finished(SpeechRequest(), PlaybackReason.COMPLETED)
        assert calls == ["started", "finished"]

    def test_set_device_ignores_an_unchanged_spec(self) -> None:
        player = TtsPlayer(_FakeOutBackend(), device="")
        player.set_device("")  # то же значение — ранний выход
        assert player._device_spec == ""

    def test_set_device_logs_when_a_stream_is_open(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        player._stream = _Stream(
            stream=_FakeOutStream(48000, 2),
            device_id="d",
            sample_rate=48000,
            channels=2,
        )
        player.set_device("наушники")
        assert player._device_spec == "наушники"


class TestPlayerConverterCache:
    """Кэш ресемплера в :class:`_Stream` живёт между кусками одной фразы."""

    def test_the_resampler_is_reused_across_chunks(self) -> None:
        stream = _Stream(
            stream=_FakeOutStream(48000, 1), device_id="d", sample_rate=48000, channels=1
        )
        pcm = _tone(40, 22050)
        boundary = len(pcm) // 2
        first = stream.convert(AudioChunk(pcm[:boundary], sample_rate=22050))
        converters = stream.converters
        second = stream.convert(AudioChunk(pcm[boundary:], sample_rate=22050))
        assert stream.converters is converters
        uninterrupted = _Stream(
            stream=_FakeOutStream(48000, 1), device_id="d", sample_rate=48000, channels=1
        )
        assert first + second == uninterrupted.convert(AudioChunk(pcm, sample_rate=22050))
        native = _tone(20, 48000)
        assert stream.convert(AudioChunk(native, sample_rate=48000)) == native
        assert stream.converters == ()


class TestPlayerFinishAndDrop:
    """Завершение и снятие с очереди: приватный колбэк, микс, публичный наблюдатель."""

    def test_a_missing_private_callback_is_a_noop(self) -> None:
        TtsPlayer._notify_private_finish(SpeechRequest(), PlaybackReason.COMPLETED)

    def test_a_raising_private_callback_is_swallowed(self) -> None:
        def boom(_reason: str) -> None:
            raise RuntimeError("нет")

        request = SpeechRequest(request_id="m", on_finished=boom)
        TtsPlayer._notify_private_finish(request, PlaybackReason.CANCELLED)  # без исключения

    def test_finishing_a_mix_request_skips_the_public_observer(self) -> None:
        public: list[str] = []
        private: list[str] = []

        def on_finished(_request: SpeechRequest, reason: str) -> None:
            public.append(reason)

        def note(reason: str) -> None:
            private.append(reason)

        player = TtsPlayer(_FakeOutBackend(), on_finished=on_finished)
        request = SpeechRequest(request_id="m", mix=True, on_finished=note)
        player._current = request
        player._finish(request, PlaybackReason.COMPLETED)
        assert private == [PlaybackReason.COMPLETED]
        assert public == []  # микс не идёт публичному наблюдателю
        assert player._current is None

    def test_cancel_by_id_aborts_the_current_mix(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        player._current = SpeechRequest(request_id="m1", mix=True)
        assert player.cancel("m1") is True
        assert player._cancel.is_set()

    def test_cancel_by_id_drops_matching_queued_phrases(self) -> None:
        dropped: list[str] = []

        def on_finished(request: SpeechRequest, _reason: str) -> None:
            dropped.append(request.request_id)

        player = TtsPlayer(_FakeOutBackend(), on_finished=on_finished)
        player._normal.append(SpeechRequest(request_id="keep"))
        player._normal.append(SpeechRequest(request_id="drop"))
        player._urgent.append(SpeechRequest(request_id="drop"))
        assert player.cancel("drop") is True
        assert sorted(dropped) == ["drop", "drop"]
        assert [item.request_id for item in player._normal] == ["keep"]

    def test_cancel_by_id_marks_a_running_mix_voice(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        player._mix_voices.append(_MixVoice(SpeechRequest(request_id="v1", mix=True), b""))
        assert player.cancel("v1") is True
        assert "v1" in player._cancelled_mix

    def test_reporting_a_dropped_mix_skips_the_public_observer(self) -> None:
        public: list[str] = []
        private: list[str] = []

        def on_finished(_request: SpeechRequest, reason: str) -> None:
            public.append(reason)

        def note(reason: str) -> None:
            private.append(reason)

        player = TtsPlayer(_FakeOutBackend(), on_finished=on_finished)
        player._report_dropped(SpeechRequest(request_id="m", mix=True, on_finished=note))
        assert private == [PlaybackReason.CANCELLED]
        assert public == []

    def test_reporting_a_dropped_phrase_swallows_a_raising_observer(self) -> None:
        def on_finished(_request: SpeechRequest, _reason: str) -> None:
            raise RuntimeError("нет")

        player = TtsPlayer(_FakeOutBackend(), on_finished=on_finished)
        player._report_dropped(SpeechRequest(request_id="n"))  # без исключения


class TestPlayerMixing:
    """Микширование макро-звуков в выходной поток, без потока-писателя."""

    def _stream(self, out: _FakeOutStream) -> _Stream:
        return _Stream(stream=out, device_id="d", sample_rate=48000, channels=1)

    def test_an_empty_mix_request_completes_immediately(self) -> None:
        reasons: list[str] = []

        def note(reason: str) -> None:
            reasons.append(reason)

        player = TtsPlayer(_FakeOutBackend())
        stream = self._stream(_FakeOutStream(48000, 1))
        request = SpeechRequest(
            request_id="e", mix=True, chunks=(AudioChunk(b""),), on_finished=note
        )
        player._mixed.append(request)
        player._activate_mix_voices(stream, allow_deferred=True)
        assert reasons == [PlaybackReason.COMPLETED]
        assert player._mix_voices == []

    def test_a_stereo_mix_request_is_downmixed_to_mono(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        stream = self._stream(_FakeOutStream(48000, 1))
        stereo = AudioChunk(
            array("h", [1000, 3000, -3000, 1000]).tobytes(), sample_rate=48000, channels=2
        )
        player._mixed.append(SpeechRequest(request_id="c", mix=True, chunks=(stereo,)))
        player._activate_mix_voices(stream, allow_deferred=True)
        assert len(player._mix_voices) == 1
        assert player._mix_voices[0].pcm == array("h", [2000, -1000]).tobytes()

    def test_an_unsupported_channel_count_fails_the_mix_request(self) -> None:
        reasons: list[str] = []

        def note(reason: str) -> None:
            reasons.append(reason)

        player = TtsPlayer(_FakeOutBackend())
        stream = self._stream(_FakeOutStream(48000, 1))
        surround = AudioChunk(bytes(6), sample_rate=48000, channels=3)
        request = SpeechRequest(request_id="c", mix=True, chunks=(surround,), on_finished=note)
        player._mixed.append(request)
        player._activate_mix_voices(stream, allow_deferred=True)
        assert reasons == [PlaybackReason.ERROR]
        assert player._mix_voices == []

    def test_a_mix_request_is_resampled_to_the_stream(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        stream = self._stream(_FakeOutStream(48000, 1))
        chunk = AudioChunk(_tone(40, 22050), sample_rate=22050)
        player._mixed.append(SpeechRequest(request_id="r", mix=True, chunks=(chunk,)))
        player._activate_mix_voices(stream, allow_deferred=True)
        assert len(player._mix_voices) == 1
        assert player._mix_voices[0].pcm  # ресемпл дал ненулевой звук

    def test_a_deferred_mix_request_waits_while_speaking(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        stream = self._stream(_FakeOutStream(48000, 1))
        chunk = AudioChunk(_tone(20, 48000), sample_rate=48000)
        player._mixed.append(
            SpeechRequest(request_id="d", mix=True, chunks=(chunk,), defer_while_speaking=True)
        )
        player._activate_mix_voices(stream, allow_deferred=False)
        assert player._mix_voices == []  # отложенный звук пока не звучит
        assert len(player._mixed) == 1

    def test_active_mix_voices_drain_in_silence(self) -> None:
        reasons: list[str] = []

        def note(reason: str) -> None:
            reasons.append(reason)

        player = TtsPlayer(_FakeOutBackend())
        player._running = True
        out = _FakeOutStream(48000, 1)
        player._stream = _Stream(stream=out, device_id="d", sample_rate=48000, channels=1)
        short = _tone(5, 48000)  # короче одного блока в 20 мс
        player._mix_voices.append(
            _MixVoice(SpeechRequest(request_id="v", mix=True, on_finished=note), short)
        )
        player._drain_mix_voices()
        assert reasons == [PlaybackReason.COMPLETED]
        assert player._mix_voices == []
        assert out.writes  # тишина с примешанным хвостом записана

    def test_a_lost_device_fails_the_draining_voices(self) -> None:
        reasons: list[str] = []

        def note(reason: str) -> None:
            reasons.append(reason)

        player = TtsPlayer(_FakeOutBackend())
        player._running = True
        out = _FakeOutStream(48000, 1, fail_write=True)
        player._stream = _Stream(stream=out, device_id="d", sample_rate=48000, channels=1)
        player._mix_voices.append(
            _MixVoice(SpeechRequest(request_id="v", mix=True, on_finished=note), _tone(40, 48000))
        )
        player._drain_mix_voices()
        assert reasons == [PlaybackReason.ERROR]
        assert player._mix_voices == []

    def test_a_cancelled_mix_voice_is_dropped_mid_block(self) -> None:
        reasons: list[str] = []

        def note(reason: str) -> None:
            reasons.append(reason)

        player = TtsPlayer(_FakeOutBackend())
        stream = self._stream(_FakeOutStream(48000, 1))
        voice = _MixVoice(
            SpeechRequest(request_id="v", mix=True, on_finished=note), _tone(40, 48000)
        )
        player._mix_voices.append(voice)
        player._cancelled_mix.add("v")
        silence = bytes(len(_tone(20, 48000)))
        player._mix_piece(silence, stream, speech=False)
        assert reasons == [PlaybackReason.CANCELLED]
        assert player._mix_voices == []

    def test_draining_yields_to_queued_speech(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        player._running = True
        out = _FakeOutStream(48000, 1)
        player._stream = _Stream(stream=out, device_id="d", sample_rate=48000, channels=1)
        player._mix_voices.append(
            _MixVoice(SpeechRequest(request_id="v", mix=True), _tone(40, 48000))
        )
        player._normal.append(SpeechRequest(request_id="speak"))
        player._drain_mix_voices()
        assert out.writes == []  # уступили место речи, ничего не домешивали
        assert len(player._mix_voices) == 1

    def test_draining_stops_when_the_stream_is_gone(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        player._running = True
        player._stream = None
        player._mix_voices.append(
            _MixVoice(SpeechRequest(request_id="v", mix=True), _tone(40, 48000))
        )
        player._drain_mix_voices()  # выходит без потока, не падая
        assert len(player._mix_voices) == 1


class TestPlayerOutputGate:
    """Закрытие микрофона подтверждается до звука, включая хвост микса."""

    def test_output_gate_covers_first_write_and_the_entire_mixed_tail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[object] = []
        out = _FakeOutStream(48000, 1)
        player = TtsPlayer(_FakeOutBackend())
        player._stream = _Stream(stream=out, device_id="d", sample_rate=48000, channels=1)
        player._running = True
        player.set_output_observer(lambda active: events.append(("output", active)))
        events.clear()  # Регистрация сначала сообщает исходное состояние.

        def write() -> None:
            assert player._output_active
            events.append("write")

        out.on_write = write
        player._mixed.append(
            SpeechRequest(
                request_id="tail",
                mix=True,
                defer_while_speaking=False,
                chunks=(AudioChunk(_tone(90, 48000), sample_rate=48000),),
            )
        )
        request = SpeechRequest(chunks=(AudioChunk(_tone(20, 48000), sample_rate=48000),))
        requests = iter((request, None))
        monkeypatch.setattr(TtsPlayer, "_next_request", lambda _self: next(requests))
        player._run()
        assert events[0] == ("output", True)
        assert events[-1] == ("output", False)
        assert events[1:-1] == ["write"] * 5
        assert len(out.writes) == 5
        assert not player._mix_voices

    def test_failed_output_ack_produces_no_audio_and_releases_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[bool] = []
        results: list[str] = []
        out = _FakeOutStream(48000, 1)
        player = TtsPlayer(_FakeOutBackend())
        player._stream = _Stream(stream=out, device_id="d", sample_rate=48000, channels=1)

        def gate(active: bool) -> None:
            events.append(active)
            if active:
                raise AudioError("нет подтверждения аудиопроцесса")

        player.set_output_observer(gate)
        events.clear()
        request = SpeechRequest(
            chunks=(AudioChunk(_tone(20, 48000), sample_rate=48000),),
            on_finished=results.append,
        )
        requests = iter((request, None))
        monkeypatch.setattr(TtsPlayer, "_next_request", lambda _self: next(requests))
        player._run()
        assert out.writes == []
        assert events == [True, False]
        assert results == [PlaybackReason.ERROR]
        assert not player._output_active


class TestPlayerSerialPlayback:
    """Последовательное воспроизведение фразы: отмена до, во время и после цикла."""

    def test_cancel_before_the_first_chunk_returns_cancelled(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        player._cancel.set()
        chunk = AudioChunk(_tone(20, 48000), sample_rate=48000)
        result = player._play(SpeechRequest(request_id="p", chunks=(chunk,)))
        assert result == PlaybackReason.CANCELLED

    def test_cancel_after_the_last_chunk_returns_cancelled(self) -> None:
        player = TtsPlayer(_FakeOutBackend())

        def chunks() -> Iterator[AudioChunk]:
            yield AudioChunk(b"")  # пустой: цикл пропускает, отмена ещё не стоит
            player._cancel.set()  # отмена приходит после последнего звука

        result = player._play(SpeechRequest(request_id="p", chunks=chunks()))
        assert result == PlaybackReason.CANCELLED

    def test_a_cancelled_write_error_is_treated_as_a_stop(self) -> None:
        player = TtsPlayer(_FakeOutBackend())
        out = _FakeOutStream(48000, 1, fail_write=True)
        out.on_write = player._cancel.set  # запись роняет устройство ровно в момент отмены
        player._stream = _Stream(stream=out, device_id="d", sample_rate=48000, channels=1)
        chunk = AudioChunk(_tone(20, 48000), sample_rate=48000)
        assert player._write_chunk(chunk, SpeechRequest(request_id="w")) is False
