"""The single dashboard window, offscreen.

One window replaced the settings window and the floating overlay, so these tests
assert the assembled behaviour: the sphere and status line follow the assistant
state, the dialogue log fills from bus events, the command field routes text,
the microphone button asks the state owner to toggle, the profile selector
switches profiles, and the settings layer opens and closes over the dashboard
rather than as a second window.

The WebGL sphere needs Qt WebEngine and must never be spun up in CI (it hangs),
so ``make_sphere`` is patched to the lightweight QPainter sphere for every test.
Windows are closed in ``finally`` so one test never leaks into the next.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFrame, QWidget

from ayris.core.config import ConfigManager
from ayris.core.events import (
    ActionFailed,
    AgentStepStarted,
    AgentTurnFinished,
    AssistantReplied,
    ConfigChanged,
    EventBus,
    MicToggleRequested,
    ModeChanged,
    OnlineStatusChanged,
    OverlayVisibilityRequested,
    TranscriptReady,
    TtsStarted,
)
from ayris.core.models import Profile
from ayris.core.profile import ProfileSwitched
from ayris.core.request_scope import RequestScope
from ayris.core.state import AssistantState, MicMode
from ayris.gui.dashboard import showcase as showcase_module
from ayris.gui.main_window import MainWindow
from ayris.gui.overlay.dialog_log import DialogKind
from ayris.gui.theme import ThemeManager
from ayris.gui.widgets.sphere.sphere_widget import SphereWidget as PainterSphere

pytestmark = pytest.mark.unit


@pytest.fixture
def app() -> Iterator[QApplication]:
    existing = QApplication.instance()
    application = existing if isinstance(existing, QApplication) else QApplication([])
    yield application
    for widget in application.topLevelWidgets():
        widget.close()
    application.processEvents()


@pytest.fixture
def theme(app: QApplication) -> ThemeManager:
    return ThemeManager(app)


@pytest.fixture(autouse=True)
def _painter_sphere(monkeypatch: pytest.MonkeyPatch, theme: ThemeManager) -> None:
    def factory(theme_: ThemeManager, parent: QWidget | None = None) -> QWidget:
        return PainterSphere(theme_, parent=parent)

    monkeypatch.setattr(showcase_module, "make_sphere", factory)


@pytest.fixture
def manager(tmp_path: Path) -> ConfigManager:
    return ConfigManager(tmp_path / "config.toml")


def _window(
    theme: ThemeManager,
    manager: ConfigManager,
    *,
    bus: EventBus | None = None,
    **kwargs: object,
) -> MainWindow:
    return MainWindow(theme=theme, manager=manager, bus=bus, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# One window, two columns
# --------------------------------------------------------------------------- #


def test_external_endpoint_change_syncs_only_endpoint_fields(manager: ConfigManager) -> None:
    scripts = []
    view = SimpleNamespace(run_js=scripts.append)
    window = SimpleNamespace(_obsidian_view=view)
    change = manager.apply({"voice.audio_input.endpoint_profile": "dictation"})
    MainWindow._on_config_changed(window, ConfigChanged(diff=change))
    assert len(scripts) == 1
    values = json.loads(
        scripts[0].removeprefix("window.syncEndpointFromConfig?.(").removesuffix(");")
    )
    assert values == {"endpoint_profile": "dictation", "silence_ms": 800, "max_utterance_sec": 30.0}
    scripts.clear()
    change = manager.apply({"voice.audio_input.gain": 1.5})
    MainWindow._on_config_changed(window, ConfigChanged(diff=change))
    assert scripts == []


def test_state_drives_sphere_status_and_voice(theme: ThemeManager, manager: ConfigManager) -> None:
    window = _window(theme, manager)
    try:
        window.set_state(AssistantState.LISTENING)
        assert window._showcase.sphere.state.value == "listening"
        assert window._dialog.input_bar._voice_active is True
        window.set_state(AssistantState.IDLE)
        assert window._dialog.status_label.text() == "Привет, чем помочь?"
        assert window._dialog.input_bar._voice_active is False
    finally:
        window.exit()


def test_add_message_switches_from_status_to_log(
    theme: ThemeManager, manager: ConfigManager
) -> None:
    window = _window(theme, manager)
    try:
        assert window._dialog._center.currentWidget() is window._dialog._empty_page
        window.add_message("assistant", "готово")
        assert window._dialog._center.currentWidget() is window._dialog.log
        kinds = [(e.kind, e.text) for e in window._dialog.log.entries]
        assert (DialogKind.ANSWER, "готово") in kinds
    finally:
        window.exit()


def test_settings_layer_opens_and_closes_in_window(
    theme: ThemeManager, manager: ConfigManager
) -> None:
    window = _window(theme, manager)
    try:
        window.show()
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        assert window.settings_open is False
        window.open_settings()
        assert window.settings_open is True
        # No second top-level window appears — settings live inside this one.
        extra = [
            w
            for w in QApplication.topLevelWidgets()
            if w is not window and w.isWindow() and w.isVisible()
        ]
        assert extra == []
        window.close_settings()
        assert window.settings_open is False
        assert window.created_sections  # sections still registered
    finally:
        window.exit()


def test_settings_header_drags_the_window(theme: ThemeManager, manager: ConfigManager) -> None:
    # The layer covers the draggable dashboard panels, so its title bar has to
    # take over moving the frameless window while settings are open.
    window = _window(theme, manager)
    try:
        window.show()
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        window.open_settings()

        header = window._settings_layer.findChild(QFrame, "settingsHeader")
        assert header is not None

        moved: list[bool] = []
        window._settings_layer.drag_started.connect(lambda: moved.append(True))
        QTest.mousePress(header, Qt.MouseButton.LeftButton, pos=header.rect().center())
        assert moved == [True]
    finally:
        window.exit()


def test_fullscreen_toggles_chrome_and_persists(
    theme: ThemeManager, manager: ConfigManager
) -> None:
    window = _window(theme, manager)
    try:
        window.show()
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        assert window.fullscreen is False

        # The corner button drives the toggle.
        window._showcase.fullscreen_button.click()
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        assert window.fullscreen is True
        assert window.isFullScreen() is True
        assert window._showcase._flat is True
        assert window._dialog._flat is True
        assert manager.settings.window.fullscreen is True

        window.toggle_fullscreen()
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        assert window.fullscreen is False
        assert window._showcase._flat is False
        assert window._dialog._flat is False
        assert manager.settings.window.fullscreen is False
    finally:
        window.exit()


def test_saved_fullscreen_restores_on_show(theme: ThemeManager, manager: ConfigManager) -> None:
    manager.apply({"window.fullscreen": True})
    window = _window(theme, manager)
    try:
        assert window.fullscreen is False  # deferred until the window is shown
        window.show()
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        assert window.fullscreen is True
        assert window.isFullScreen() is True
    finally:
        window.exit()


# --------------------------------------------------------------------------- #
# Event bus in, dashboard out
# --------------------------------------------------------------------------- #


def test_bus_events_reflect_on_the_window(theme: ThemeManager, manager: ConfigManager) -> None:
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    try:
        bus.publish(
            ModeChanged(
                state=AssistantState.LISTENING,
                previous=AssistantState.IDLE,
                mic_mode=MicMode.PTT,
            )
        )
        assert window._showcase.sphere.state.value == "listening"
        bus.publish(OnlineStatusChanged(online=False, detail="нет сети"))
        assert window._dialog.offline_hint.isHidden() is False
        bus.publish(TranscriptReady(text="привет", is_final=True))
        bus.publish(TtsStarted(text="здравствуйте"))
        bus.publish(ActionFailed(action="open", error="boom", user_message="не вышло"))
        kinds = [(e.kind, e.text) for e in window._dialog.log.entries]
        assert (DialogKind.HEARD, "привет") in kinds
        assert (DialogKind.ANSWER, "здравствуйте") in kinds
        assert (DialogKind.ERROR, "не вышло") in kinds
    finally:
        window.exit()


def test_reply_prints_without_a_voice(theme: ThemeManager, manager: ConfigManager) -> None:
    """Ответ пайплайна печатается из ``AssistantReplied``, не дожидаясь озвучки."""
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    try:
        bus.publish(AssistantReplied(text="сделала", failed=False, spoken=False))
        kinds = [(e.kind, e.text) for e in window._dialog.log.entries]
        assert (DialogKind.ANSWER, "сделала") in kinds
    finally:
        window.exit()


def test_failure_reply_prints_as_an_error(theme: ThemeManager, manager: ConfigManager) -> None:
    """Ошибка пайплайна теперь доходит до чата, а не только до динамиков."""
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    try:
        bus.publish(AssistantReplied(text="модель не настроена", failed=True, spoken=False))
        kinds = [(e.kind, e.text) for e in window._dialog.log.entries]
        assert (DialogKind.ERROR, "модель не настроена") in kinds
    finally:
        window.exit()


def test_agent_action_failure_is_shown_only_in_the_final_reply(
    theme: ThemeManager, manager: ConfigManager
) -> None:
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    scope = RequestScope("agent-request", 1)
    try:
        bus.publish(AgentStepStarted(step=1, tool="UiClick", scope=scope))
        bus.publish(ActionFailed(action="UiClick", error="timeout", scope=scope))
        bus.publish(AgentTurnFinished(steps=1, scope=scope))
        bus.publish(AssistantReplied(text="Не удалось открыть раздел.", failed=True, scope=scope))
        errors = [
            entry.text for entry in window._dialog.log.entries if entry.kind is DialogKind.ERROR
        ]
        assert errors == ["Не удалось открыть раздел."]
    finally:
        window.exit()


def test_music_error_from_worker_is_shown_once_on_ui_thread(
    theme: ThemeManager,
    manager: ConfigManager,
    app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(theme, manager)
    delivered = []
    original_add = window.add_message
    error = "Не удалось восстановить поток Яндекс Музыки."

    def record_message(role: DialogKind | str, text: str) -> None:
        delivered.append((threading.get_ident(), role, text))
        original_add(role, text)

    monkeypatch.setattr(window, "add_message", record_message)

    def notify() -> None:
        window._on_ym_status_update({"error": error})
        window._on_ym_status_update({"error": error})

    try:
        worker = threading.Thread(target=notify)
        worker.start()
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert not delivered
        app.processEvents()
        assert delivered == [(threading.get_ident(), DialogKind.ERROR, error)]
        window._on_ym_status_update({"error": ""})
        window._on_ym_status_update({"error": error})
        app.processEvents()
        assert len(delivered) == 2
    finally:
        window.exit()


def test_a_spoken_reply_is_not_doubled_by_its_tts_echo(
    theme: ThemeManager, manager: ConfigManager
) -> None:
    """Одна фраза — одна строка: ``TtsStarted`` того же ответа не дублирует её."""
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    try:
        bus.publish(AssistantReplied(text="готово", failed=False, spoken=True))
        bus.publish(TtsStarted(text="готово"))
        answers = [e for e in window._dialog.log.entries if e.text == "готово"]
        assert len(answers) == 1
    finally:
        window.exit()


def test_speech_without_a_reply_still_logs(theme: ThemeManager, manager: ConfigManager) -> None:
    """Озвучка вне сессии (действие «скажи», проба голоса) печатается как ответ."""
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    try:
        bus.publish(TtsStarted(text="тестовая фраза"))
        kinds = [(e.kind, e.text) for e in window._dialog.log.entries]
        assert (DialogKind.ANSWER, "тестовая фраза") in kinds
    finally:
        window.exit()


def test_typed_command_logs_and_routes(theme: ThemeManager, manager: ConfigManager) -> None:
    seen: list[str] = []
    window = _window(theme, manager, submit_text=seen.append)
    try:
        window._dialog.input_bar.command.setText("выключи музыку")
        window._dialog.input_bar.command.returnPressed.emit()
        assert seen == ["выключи музыку"]
        kinds = [(e.kind, e.text) for e in window._dialog.log.entries]
        assert (DialogKind.HEARD, "выключи музыку") in kinds
    finally:
        window.exit()


def test_microphone_button_asks_to_toggle(theme: ThemeManager, manager: ConfigManager) -> None:
    bus = EventBus(thread_id=None)
    requests: list[MicToggleRequested] = []
    bus.subscribe(MicToggleRequested, requests.append)
    window = _window(theme, manager, bus=bus)
    try:
        window._dialog.input_bar.mic_button.click()
        assert len(requests) == 1
    finally:
        window.exit()


def test_profile_selector_switches(theme: ThemeManager, manager: ConfigManager) -> None:
    chosen: list[Profile] = []
    profiles = [Profile("Базовый", id=1), Profile("Тихий", id=2)]
    window = _window(
        theme,
        manager,
        profiles=lambda: profiles,
        switch_profile=chosen.append,
    )
    try:
        window._dialog.profile_selected.emit(profiles[1])
        assert chosen == [profiles[1]]
    finally:
        window.exit()


def test_visibility_request_shows_and_hides(theme: ThemeManager, manager: ConfigManager) -> None:
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    try:
        bus.publish(OverlayVisibilityRequested(visible=True))
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        assert window.isVisible() is True
        bus.publish(OverlayVisibilityRequested(visible=False))
        QApplication.instance().processEvents()  # type: ignore[union-attr]
        assert window.isVisible() is False
    finally:
        window.exit()


def test_exit_unsubscribes_from_the_bus(theme: ThemeManager, manager: ConfigManager) -> None:
    bus = EventBus(thread_id=None)
    window = _window(theme, manager, bus=bus)
    window.exit()
    # After exit, further events must not reach a torn-down window.
    bus.publish(ProfileSwitched(profile=Profile("Игры", id=3)))
    assert window._dialog.profile_button.text().startswith("По умолчанию")
