"""«Аудио вход»: device with hot-plug, gain, level meter, VAD, RNNoise, calibrate."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QSignalBlocker, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ayris.audio.barge_in import runtime_status as barge_in_status
from ayris.audio.devices import DeviceDirection, list_live_devices, resolve_live_device
from ayris.audio.endpoint_runtime import ENDPOINT_PATHS, endpoint_status, endpoint_values
from ayris.audio.endpointing import endpoint_rules
from ayris.audio.worker_source import worker_calibration_source
from ayris.core.config import AudioInputConfig, RestartScope
from ayris.core.errors import AudioError
from ayris.core.events import AudioLevelChanged
from ayris.gui.tabs.voice import AsyncRunner, combo_options
from ayris.gui.widgets import (
    LevelMeter,
    SliderField,
    ThemedComboBox,
    active_worker_control,
)
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from ayris.audio.calibration import AudioSource, CalibrationReport, Recommendation
    from ayris.audio.devices import AudioDevice, DeviceEnumerator
    from ayris.gui.tabs.voice import VoiceTab

__all__ = ["AudioInputSection"]

_log = get_logger(__name__)

_GAIN_FACTOR = 100
_VAD_FACTOR = 100
_DENOISE = {
    "off": "Выключено",
    "rnnoise": "RNNoise (лучшее качество, +~10 мс)",
    "spectral": "Спектральное (лёгкое)",
}
_ENDPOINT_PROFILES = {
    "command": "Короткая команда",
    "normal": "Обычная речь",
    "dictation": "Диктовка",
    "custom": "Свой",
}
#: The identifier the config stores for «system default».
_DEFAULT_DEVICE = ""


class _AudioSignals(QObject):
    """Marshals the microphone level from the worker thread onto the GUI thread."""

    level = Signal(float)


class AudioInputSection:
    """Builds the microphone part of the «Голос» tab."""

    def __init__(self, tab: VoiceTab) -> None:
        self._tab = tab
        self._enumerator_cache: DeviceEnumerator | None = tab.services.devices
        self._enumerator_tried = tab.services.devices is not None
        self._runner = AsyncRunner(tab)
        self._runner.finished.connect(self._on_calibrated)
        self._runner.failed.connect(self._on_calibration_failed)
        self._endpoint_runner = AsyncRunner(tab)
        self._endpoint_runner.finished.connect(self._on_endpoint_status)
        self._endpoint_runner.failed.connect(self._on_endpoint_error)
        self._barge_runner = AsyncRunner(tab)
        self._barge_runner.finished.connect(self._on_barge_status)
        self._barge_runner.failed.connect(self._on_barge_error)
        self._barge_busy = False
        self._endpoint_busy = False
        self._endpoint_disposed = False
        self._endpoint_save_error = ""
        self._endpoint_timer = QTimer(tab)
        self._endpoint_timer.setInterval(1000)
        self._endpoint_timer.timeout.connect(self._poll_endpoint)
        self._endpoint_timer.timeout.connect(self._poll_barge)
        self._endpoint_timer.start()
        tab.add_teardown(self._dispose_endpoint)
        tab.save_failed.connect(self._on_endpoint_save_failed)
        #: Values calibration overwrote on the last run, so «Вернуть прежние
        #: значения» can undo an auto-applied recommendation the user disliked.
        self._previous: dict[str, object] | None = None

        self._signals = _AudioSignals(tab)
        self._signals.level.connect(self._on_level)

        self._build()
        tab.register_refresh(self.refresh)
        self._subscribe()

    def _build(self) -> None:
        tab = self._tab
        tab.add_header("Аудио")

        self._device_combo = ThemedComboBox()
        tab.tame_combo(self._device_combo)
        self._device_notice = QLabel("")
        self._device_notice.setProperty("role", "muted")
        self._device_notice.setWordWrap(True)
        tab.bind_combo(self._device_combo, "voice.audio_input.device", "Устройство записи")
        device_body = tab.panel()
        device_layout = QHBoxLayout(device_body)
        device_layout.setContentsMargins(0, 0, 0, 0)
        device_layout.setSpacing(tab.theme.metric("spacing_sm"))
        device_layout.addWidget(self._device_combo, 1)
        refresh_button = QPushButton("Обновить")
        refresh_button.setToolTip("Обновить список микрофонов, динамиков и наушников")
        refresh_button.clicked.connect(self._rescan_devices)
        device_layout.addWidget(refresh_button)
        # A block (stacked), not a card (side-by-side): the body is a combo + a
        # button in a row, which side by side with the text column doubles the
        # card's minimum width and forces a horizontal scrollbar on a narrow page.
        tab.add_block(
            "Устройство записи",
            "Микрофон для распознавания. «Обновить» перечитывает оба списка устройств.",
            device_body,
        )
        tab.add_widget(self._device_notice)

        self._output_combo = ThemedComboBox()
        tab.tame_combo(self._output_combo)
        self._output_notice = QLabel()
        self._output_notice.setProperty("role", "muted")
        self._output_notice.setWordWrap(True)
        tab.bind_combo(self._output_combo, "voice.tts.output_device", "Устройство вывода")
        tab.add_block(
            "Устройство вывода",
            "Динамики или наушники для звука Ayris.",
            self._output_combo,
        )
        tab.add_widget(self._output_notice)
        self._populate_devices()

        self._gain = SliderField(
            tab.theme, minimum=10, maximum=1000, value=100, unit="%", label="Усиление"
        )
        tab.bind_scaled_slider(
            self._gain, "voice.audio_input.gain", "Усиление сигнала", factor=_GAIN_FACTOR
        )
        tab.add_card(
            "Усиление", "Программное усиление входного сигнала. 100 % — без изменения.", self._gain
        )

        self._meter = LevelMeter(tab.theme)
        self._meter.setProperty("transparent", True)
        tab.add_block(
            "Уровень сигнала",
            "Полоса — текущий уровень, вертикальная черта — порог речи. "
            "Обновляется, только пока вкладка открыта.",
            self._meter,
        )

        self._vad = SliderField(
            tab.theme, minimum=0, maximum=100, value=50, unit="%", label="Порог речи"
        )
        self._vad.value_changed.connect(self._on_vad_changed)
        tab.bind_scaled_slider(
            self._vad, "voice.audio_input.vad_threshold", "Порог VAD", factor=_VAD_FACTOR
        )
        tab.add_card(
            "Порог речи (VAD)",
            "Ниже порога сигнал считается тишиной. Черта на шкале выше показывает порог.",
            self._vad,
        )

        self._denoise_combo = ThemedComboBox()
        for value, label in combo_options(AudioInputConfig, "denoise", _DENOISE):
            self._denoise_combo.addItem(label, value)
        tab.bind_combo(self._denoise_combo, "voice.audio_input.denoise", "Шумоподавление")
        tab.add_card(
            "Шумоподавление",
            "RNNoise добавляет небольшую задержку, но заметно чище в шумной комнате.",
            self._denoise_combo,
        )

        self._build_endpoint_card()
        self._barge_status = QLabel("Проверяем доступность…")
        self._barge_status.setProperty("role", "secondary")
        self._barge_status.setWordWrap(True)
        self._barge_status.setAccessibleName("Доступность голосового перебивания")
        tab.add_block(
            "Голосовое перебивание",
            "Во время ответа скажите «Айрис, стоп» или обратитесь по имени с новой командой.",
            self._barge_status,
        )
        self._build_calibrate_card()
        tab.add_restart_bar(RestartScope.AUDIO)

    def _build_endpoint_card(self) -> None:
        tab = self._tab
        body = tab.panel()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tab.theme.metric("spacing_sm"))
        self._endpoint_combo = ThemedComboBox()
        tab.tame_combo(self._endpoint_combo)
        for value, label in combo_options(AudioInputConfig, "endpoint_profile", _ENDPOINT_PROFILES):
            self._endpoint_combo.addItem(label, value)
        tab.bind_combo(
            self._endpoint_combo, "voice.audio_input.endpoint_profile", "Окончание реплики"
        )
        layout.addWidget(self._endpoint_combo)
        self._endpoint_summary = QLabel()
        self._endpoint_summary.setProperty("role", "secondary")
        self._endpoint_summary.setWordWrap(True)
        layout.addWidget(self._endpoint_summary)
        self._endpoint_status = QLabel("Применение пока не подтверждено.")
        self._endpoint_status.setProperty("role", "muted")
        self._endpoint_status.setWordWrap(True)
        layout.addWidget(self._endpoint_status)
        self._endpoint_retry = QPushButton("Повторить применение")
        self._endpoint_retry.clicked.connect(lambda: self._poll_endpoint(retry=True))
        self._endpoint_retry.hide()
        layout.addWidget(self._endpoint_retry)
        tab.add_block(
            "Окончание реплики",
            "Короткая команда — быстрый ответ; диктовка — больше времени на паузы. "
            "Изменение действует со следующей реплики, без перезапуска микрофона.",
            body,
        )
        self._endpoint_silence = SliderField(
            tab.theme, minimum=200, maximum=5000, value=800, unit="мс", label="Пауза"
        )
        tab.bind_int_slider(
            self._endpoint_silence, "voice.audio_input.silence_ms", "Пауза конца реплики"
        )
        self._endpoint_silence_card = tab.add_card(
            "Пауза конца реплики",
            "Непрерывная тишина, после которой начинается распознавание.",
            self._endpoint_silence,
        )
        self._endpoint_max = SliderField(
            tab.theme, minimum=2, maximum=120, value=30, unit="с", label="Длина записи"
        )
        tab.bind_scaled_slider(
            self._endpoint_max,
            "voice.audio_input.max_utterance_sec",
            "Длина записи",
            factor=1,
        )
        self._endpoint_max_card = tab.add_card(
            "Длина записи",
            "При достижении предела незаконченная реплика отменяется.",
            self._endpoint_max,
        )
        self._endpoint_combo.currentIndexChanged.connect(self._on_endpoint_edit)
        self._endpoint_silence.value_changed.connect(self._on_endpoint_edit)
        self._endpoint_max.value_changed.connect(self._on_endpoint_edit)

    def _on_endpoint_edit(self) -> None:
        self._endpoint_save_error = ""
        self._refresh_endpoint()

    def _endpoint_edited(self) -> bool:
        return {
            "endpoint_profile": self._endpoint_combo.currentData(),
            "silence_ms": self._endpoint_silence.value(),
            "max_utterance_sec": self._endpoint_max.value(),
        } != endpoint_values(self._tab.manager.settings.voice.audio_input)

    def _on_endpoint_save_failed(self, paths: object, message: str) -> None:
        if isinstance(paths, tuple) and ENDPOINT_PATHS.intersection(paths):
            self._endpoint_save_error = message
            self._endpoint_status.setText(message)

    def _dispose_endpoint(self) -> None:
        self._endpoint_disposed = True
        self._endpoint_timer.stop()

    def _refresh_endpoint(self) -> None:
        profile = str(self._endpoint_combo.currentData() or "normal")
        rules = endpoint_rules(
            profile,
            silence_ms=self._endpoint_silence.value(),
            max_utterance_sec=self._endpoint_max.value(),
        )
        self._endpoint_summary.setText(
            f"Пауза {rules.silence_ms} мс · речь от {rules.min_speech_ms} мс · "
            f"запись до {rules.max_utterance_ms / 1000:g} с"
        )
        self._endpoint_silence_card.setVisible(profile == "custom")
        self._endpoint_max_card.setVisible(profile == "custom")
        self._endpoint_status.setText(
            self._endpoint_save_error
            or ("Сохранение…" if self._endpoint_edited() else "Сохранено. Проверяем применение…")
        )
        self._endpoint_retry.hide()

    def _poll_endpoint(self, *, retry: bool = False) -> None:
        if (
            self._endpoint_disposed
            or self._endpoint_busy
            or (not retry and not self._tab.isVisible())
        ):
            return
        if retry:
            self._tab.flush_pending()
        config = self._tab.manager.settings.voice.audio_input
        control = active_worker_control()
        self._endpoint_busy = True
        self._endpoint_retry.setEnabled(False)
        self._endpoint_runner.run(lambda: endpoint_status(config, control, retry=retry))

    def _on_endpoint_status(self, result: object) -> None:
        self._endpoint_busy = False
        if self._endpoint_disposed:
            return
        self._endpoint_retry.setEnabled(True)
        if not isinstance(result, dict):
            return
        if self._endpoint_edited() or result.get("saved") != endpoint_values(
            self._tab.manager.settings.voice.audio_input
        ):
            return
        self._endpoint_status.setText(self._endpoint_save_error or str(result.get("message", "")))
        self._endpoint_retry.setVisible(bool(result.get("can_retry")))

    def _on_endpoint_error(self, message: str) -> None:
        self._endpoint_busy = False
        if self._endpoint_disposed:
            return
        self._endpoint_status.setText(self._endpoint_save_error or message)
        self._endpoint_retry.setEnabled(True)
        self._endpoint_retry.show()

    def _poll_barge(self) -> None:
        if self._endpoint_disposed or self._barge_busy or not self._tab.isVisible():
            return
        self._barge_busy = True
        control = active_worker_control()
        self._barge_runner.run(lambda: barge_in_status(control))

    def _on_barge_status(self, result: object) -> None:
        self._barge_busy = False
        if self._endpoint_disposed:
            return
        if isinstance(result, dict) and isinstance(result.get("message"), str):
            self._barge_status.setText(result["message"].removesuffix(" Используйте PTT."))
        else:
            self._on_barge_error("")

    def _on_barge_error(self, _message: str) -> None:
        self._barge_busy = False
        if not self._endpoint_disposed:
            self._barge_status.setText("Не удалось проверить голосовое перебивание.")

    def _build_calibrate_card(self) -> None:
        tab = self._tab
        body = tab.panel()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(tab.theme.metric("spacing_sm"))
        self._calibrate_button = QPushButton("Калибровать")
        self._calibrate_button.setProperty("kind", "primary")
        self._calibrate_button.clicked.connect(self._calibrate)
        layout.addWidget(self._calibrate_button)
        self._calibrate_status = QLabel("")
        self._calibrate_status.setProperty("role", "muted")
        self._calibrate_status.setWordWrap(True)
        layout.addWidget(self._calibrate_status)
        self._undo_button = QPushButton("Вернуть прежние значения")
        self._undo_button.setToolTip("Отменить только что применённую калибровку")
        self._undo_button.clicked.connect(self._revert_recommendation)
        self._undo_button.hide()
        layout.addWidget(self._undo_button)
        tab.add_block(
            "Калибровка микрофона",
            "Измерит шум комнаты и вашу речь и сразу применит усиление, порог и "
            "шумоподавление — их можно поправить ползунками выше.",
            body,
        )

    # -- devices ------------------------------------------------------------

    def _enumerator(self) -> DeviceEnumerator | None:
        """The device source, built from PortAudio on first use if none was given."""
        if self._enumerator_cache is not None or self._enumerator_tried:
            return self._enumerator_cache
        self._enumerator_tried = True
        try:
            from ayris.audio.devices import SoundDeviceBackend

            self._enumerator_cache = SoundDeviceBackend()
        except Exception:
            _log.exception("не удалось создать источник аудиоустройств")
            self._enumerator_cache = None
        self._tab.services.devices = self._enumerator_cache
        return self._enumerator_cache

    def _populate_devices(self) -> None:
        voice = self._tab.manager.settings.voice
        enumerator = self._enumerator()
        raw = voice.audio_input.aec == "webrtc"
        for combo, notice, direction, spec in (
            (
                self._device_combo,
                self._device_notice,
                DeviceDirection.INPUT,
                voice.audio_input.device,
            ),
            (
                self._output_combo,
                self._output_notice,
                DeviceDirection.OUTPUT,
                voice.tts.output_device,
            ),
        ):
            selected = spec
            devices: tuple[AudioDevice, ...] = ()
            if enumerator is not None:
                try:
                    devices = list_live_devices(enumerator, direction, raw=raw)
                except AudioError:
                    _log.warning("не удалось перечислить устройства %s", direction.role)
                if spec:
                    with suppress(AudioError):
                        selected = resolve_live_device(
                            enumerator, spec, direction=direction, raw=raw
                        ).id
            with QSignalBlocker(combo):
                combo.clear()
                combo.addItem("Системное по умолчанию", _DEFAULT_DEVICE)
                for device in devices:
                    combo.addItem(device.label, device.id)
                missing = combo.findData(selected) == -1
                if missing:
                    combo.addItem(f"{selected} (недоступно)", selected)
                combo.setCurrentIndex(combo.findData(selected))
            notice.setText(
                "Выбранное устройство сейчас недоступно. Подключите его или выберите другое."
                if missing
                else ""
            )

    def _rescan_devices(self) -> None:
        self._tab.flush_pending()
        # Reinitialising PortAudio here would invalidate the player's open stream.
        self._populate_devices()

    # -- level meter --------------------------------------------------------

    def _subscribe(self) -> None:
        bus = self._tab.event_bus
        if bus is None:
            return
        unsubscribe = bus.subscribe(AudioLevelChanged, self._relay_level)
        self._tab.add_teardown(unsubscribe)

    def _relay_level(self, event: AudioLevelChanged) -> None:
        # Worker thread → GUI thread via a queued signal.
        self._signals.level.emit(event.rms)

    def _on_level(self, rms: float) -> None:
        if not self._tab.isVisible():
            return  # a hidden tab does not need to redraw the meter
        self._meter.set_level(rms)

    def _on_vad_changed(self, value: int) -> None:
        self._meter.set_threshold(value / _VAD_FACTOR)

    # -- calibration --------------------------------------------------------

    def _calibration_factory(self) -> Callable[[], AudioSource] | None:
        """The source «Калибровать» records from, or ``None`` if none is live yet.

        Prefers a source injected through :class:`~ayris.gui.tabs.voice.VoiceServices`
        (tests do this), otherwise falls back to the running audio worker's ring
        buffer. In the app nobody injects it — the tab is built by the plain
        ``register_tab`` factory — so calibration goes through the worker that
        already owns the microphone instead of opening the device a second time.
        """
        injected = self._tab.services.audio_source
        if injected is not None:
            return injected
        return worker_calibration_source(active_worker_control())

    def _calibrate(self) -> None:
        factory = self._calibration_factory()
        if factory is None:
            return
        self._calibrate_button.setEnabled(False)
        self._calibrate_status.setText(
            "Помолчите 3 секунды, затем произнесите: «айрис открой браузер»…"
        )

        def work() -> CalibrationReport:
            from ayris.audio.calibration import run_calibration

            settings = self._tab.manager.settings.voice.audio_input
            return run_calibration(factory(), base_gain=settings.gain)

        self._runner.run(work)

    def _on_calibrated(self, result: object) -> None:
        self._calibrate_button.setEnabled(self._calibration_factory() is not None)
        from ayris.audio.calibration import CalibrationReport

        if not isinstance(result, CalibrationReport):
            return
        # Auto-apply: the measured values go straight into the fields, and the
        # bound sliders above update to show them, so the user fine-tunes from a
        # measured starting point instead of first confirming a dialog. «Вернуть
        # прежние значения» keeps the change reversible.
        self._previous = self._current_values()
        self.apply_recommendation(result.recommended)
        self._meter.set_threshold(result.recommended.vad_threshold)
        self._calibrate_status.setText(
            result.summary + " Значения применены — поправьте ползунками выше при необходимости."
        )
        self._undo_button.show()

    def _on_calibration_failed(self, message: str) -> None:
        self._calibrate_button.setEnabled(self._calibration_factory() is not None)
        self._calibrate_status.setText(f"Калибровка не удалась: {message}")

    def _current_values(self) -> dict[str, object]:
        """Snapshot the audio-input fields calibration is about to overwrite."""
        audio = self._tab.manager.settings.voice.audio_input
        return {
            "voice.audio_input.gain": audio.gain,
            "voice.audio_input.vad_threshold": audio.vad_threshold,
            "voice.audio_input.noise_floor_db": audio.noise_floor_db,
            "voice.audio_input.silence_ms": audio.silence_ms,
            "voice.audio_input.denoise": audio.denoise,
        }

    def _revert_recommendation(self) -> None:
        """Restore the values calibration replaced, for a user who preferred them."""
        if self._previous is None:
            return
        previous = self._previous
        self._previous = None
        self._tab.manager.apply(previous)
        self._meter.set_threshold(self._tab.manager.settings.voice.audio_input.vad_threshold)
        self._undo_button.hide()
        self._calibrate_status.setText("Возвращены прежние значения.")

    def apply_recommendation(self, recommendation: Recommendation) -> None:
        """Write calibration results into the audio-input fields."""
        changes: dict[str, object] = {
            "voice.audio_input.gain": recommendation.gain,
            "voice.audio_input.vad_threshold": recommendation.vad_threshold,
            "voice.audio_input.noise_floor_db": recommendation.noise_floor_db,
            "voice.audio_input.denoise": recommendation.denoise.value,
        }
        if self._tab.manager.settings.voice.audio_input.endpoint_profile == "custom":
            changes["voice.audio_input.silence_ms"] = recommendation.silence_ms
        self._tab.manager.apply(changes)

    # -- refresh ------------------------------------------------------------

    def refresh(self) -> None:
        self._populate_devices()
        self._refresh_endpoint()
        self._meter.set_threshold(self._tab.manager.settings.voice.audio_input.vad_threshold)
        can_calibrate = self._calibration_factory() is not None
        self._calibrate_button.setEnabled(can_calibrate)
        self._calibrate_button.setToolTip(
            "" if can_calibrate else "Калибровка станет доступна после запуска захвата звука"
        )
