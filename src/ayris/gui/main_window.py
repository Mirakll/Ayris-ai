"""The single Ayris window: a frameless dashboard with slide-down settings.

One window does everything. The left column is the showcase (logo, state sphere,
caption); the right column is the dialogue (top bar, conversation or status line,
active timers, command input). Settings are not a second window — the hamburger
slides them down as a full-window layer over the dashboard.

The window reflects the assistant's real state off the event bus and exposes
:meth:`set_state`, :meth:`set_status` and :meth:`add_message` for callers that
drive it directly. Closing only hides it; :meth:`exit` is the real shutdown.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from PySide6.QtCore import (
    QAbstractNativeEventFilter,
    QByteArray,
    QEvent,
    QObject,
    QPoint,
    QRect,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QCloseEvent,
    QGuiApplication,
    QHideEvent,
    QKeyEvent,
    QMouseEvent,
    QMoveEvent,
    QRegion,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QStackedWidget,
    QWidget,
)

from ayris import __app_name__
from ayris.core.config import ConfigManager, OverlayConfig, WindowConfig
from ayris.core.events import (
    ActionFailed,
    AgentStepFinished,
    AgentStepStarted,
    AgentTurnFinished,
    AssistantReplied,
    AudioLevelChanged,
    CancelRequested,
    ConfigChanged,
    Event,
    EventBus,
    MacroFailed,
    MicToggled,
    MicToggleRequested,
    ModeChanged,
    OnlineStatusChanged,
    OpenCommandRequested,
    OverlayToggleRequested,
    OverlayVisibilityRequested,
    PipelineStateChanged,
    TranscriptReady,
    TtsFinished,
    TtsStarted,
    WakeWordDetected,
)
from ayris.core.models import JsonObject, Profile
from ayris.core.pipeline import mode_from_config
from ayris.core.profile import ProfileSwitched
from ayris.core.state import AssistantState, MicMode, StatusSnapshot
from ayris.gui.dashboard import DialogView, SettingsLayer, ShowcasePanel
from ayris.gui.dashboard.sphere_host import apply_overlay_appearance
from ayris.gui.nav_sidebar import NavSidebar
from ayris.gui.overlay.dialog_log import DialogKind
from ayris.gui.overlay.timers_panel import TimerProvider
from ayris.gui.settings_search import SettingsSearch, SettingsSearchIndex, highlight_widget
from ayris.gui.tabs import SECTIONS, PlaceholderTab, SearchEntry, SettingsTab, tab_spec
from ayris.gui.theme import ThemeManager
from ayris.gui.widgets import SearchField
from ayris.gui.widgets.sphere.states import SphereState
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from ayris.core.pipeline import Pipeline
    from ayris.core.profile import ProfileManager
    from ayris.gui.obsidian.view import ObsidianView
    from ayris.gui.qml.view import QmlView  # type: ignore[import-not-found]

__all__ = ["MainWindow", "ShowWindowNativeEventFilter", "restored_geometry"]

_log = get_logger(__name__)

_STATE_DEBOUNCE_MS = 500
_WINDOWS_EVENT_TYPE: Final = b"windows_generic_MSG"
_RESIZE_BORDER = 8
_RESIZE_CORNER = 16
_RESIZE_CURSORS: Final = {
    Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.TopEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.TopEdge | Qt.Edge.LeftEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.BottomEdge | Qt.Edge.RightEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.TopEdge | Qt.Edge.RightEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.BottomEdge | Qt.Edge.LeftEdge: Qt.CursorShape.SizeBDiagCursor,
}

#: Status line shown for each assistant state; SPEAKING keeps the spoken line.
_STATE_STATUS: Final[dict[AssistantState, str]] = {
    AssistantState.IDLE: "Привет, чем помочь?",
    AssistantState.LISTENING: "Слушаю…",
    AssistantState.THINKING: "Думаю…",
    AssistantState.ERROR: "Что-то пошло не так",
}

_ROLE_KIND: Final[dict[str, DialogKind]] = {
    "user": DialogKind.HEARD,
    "heard": DialogKind.HEARD,
    "assistant": DialogKind.ANSWER,
    "answer": DialogKind.ANSWER,
    "error": DialogKind.ERROR,
}

_SILENT_AGENT_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "UiInspect",
        "WindowInspect",
        "ListWindows",
        "GetWindowList",
        "WindowState",
        "FocusWindow",
        "OcrScreen",
        "ScreenshotWindow",
        "FindFiles",
        "ListDir",
        "ReadTextFile",
        "NowPlaying",
    }
)


class _NativeMessage(ctypes.Structure):
    """Prefix of WinAPI ``MSG``; only the message identifier is inspected."""

    _fields_ = (
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
    )


class _NativeMessagePointer(Protocol):
    def __int__(self) -> int: ...


class ShowWindowNativeEventFilter(QAbstractNativeEventFilter):
    """Restore the window when another Ayris instance is launched."""

    def __init__(self, window: MainWindow, message_id: int) -> None:
        super().__init__()
        self._window = window
        self._message_id = message_id

    def nativeEventFilter(  # noqa: N802
        self,
        event_type: QByteArray | bytes | bytearray | memoryview[int],
        message: int | object,
    ) -> tuple[bool, int]:
        event_name = event_type.data() if isinstance(event_type, QByteArray) else bytes(event_type)
        if not self._message_id or event_name != _WINDOWS_EVENT_TYPE or not message:
            return False, 0
        address = int(cast(_NativeMessagePointer, message))
        native_message = ctypes.cast(address, ctypes.POINTER(_NativeMessage)).contents
        if native_message.message == self._message_id:
            self.show_window()
        return False, 0

    def show_window(self) -> None:
        """Restore, raise and focus the existing window on the Qt UI thread."""
        self._window.showNormal()
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()


def restored_geometry(state: WindowConfig, screens: Iterable[QRect], primary: QRect) -> QRect:
    """Return visible saved geometry, or centre it on the primary screen."""
    size = QSize(state.width, state.height)
    if state.x >= 0 and state.y >= 0:
        saved = QRect(QPoint(state.x, state.y), size)
        if any(saved.intersects(screen) for screen in screens):
            return saved
    fallback = QRect(QPoint(), size)
    fallback.moveCenter(primary.center())
    return fallback


class _WindowResizeFrame(QWidget):
    """Give the frameless window resize borders above the dashboard and WebEngine."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._window = window
        self._drag_edges = Qt.Edge(0)
        self._drag_origin = QPoint()
        self._drag_geometry = QRect()
        self.setMouseTracking(True)
        self.setStyleSheet("background: transparent; border: none;")
        self.setGeometry(window.rect())

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        border = _RESIZE_BORDER
        outside = self.rect()
        inside = outside.adjusted(border, border, -border, -border)
        self.setMask(QRegion(outside).subtracted(QRegion(inside)))

    def _edges_at(self, point: QPoint) -> Qt.Edge:
        # Only the masked border receives mouse events. Extend corner targets along it.
        edges = Qt.Edge(0)
        if point.x() < _RESIZE_CORNER:
            edges |= Qt.Edge.LeftEdge
        elif point.x() >= self.width() - _RESIZE_CORNER:
            edges |= Qt.Edge.RightEdge
        if point.y() < _RESIZE_CORNER:
            edges |= Qt.Edge.TopEdge
        elif point.y() >= self.height() - _RESIZE_CORNER:
            edges |= Qt.Edge.BottomEdge
        return edges

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        edges = self._edges_at(event.position().toPoint())
        if event.button() != Qt.MouseButton.LeftButton or not edges:
            super().mousePressEvent(event)
            return
        self._drag_edges = edges
        self._drag_origin = event.globalPosition().toPoint()
        self._drag_geometry = self._window.geometry()
        self.setCursor(_RESIZE_CURSORS[edges])
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._drag_edges or not event.buttons() & Qt.MouseButton.LeftButton:
            self._drag_edges = Qt.Edge(0)
            edges = self._edges_at(event.position().toPoint())
            self.setCursor(_RESIZE_CURSORS.get(edges, Qt.CursorShape.ArrowCursor))
            return

        # Resize in Qt coordinates so the custom frame works without a Windows title bar.
        delta = event.globalPosition().toPoint() - self._drag_origin
        original = self._drag_geometry
        edges = self._drag_edges
        width, height = original.width(), original.height()
        if edges & Qt.Edge.LeftEdge:
            width -= delta.x()
        elif edges & Qt.Edge.RightEdge:
            width += delta.x()
        if edges & Qt.Edge.TopEdge:
            height -= delta.y()
        elif edges & Qt.Edge.BottomEdge:
            height += delta.y()

        size = QSize(width, height).expandedTo(self._window.minimumSize())
        size = size.boundedTo(self._window.maximumSize())
        geometry = QRect(original.topLeft(), size)
        if edges & Qt.Edge.LeftEdge:
            geometry.moveRight(original.right())
        if edges & Qt.Edge.TopEdge:
            geometry.moveBottom(original.bottom())
        self._window.setGeometry(geometry)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_edges:
            self._drag_edges = Qt.Edge(0)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    """Frameless dashboard window; closing hides it, :meth:`exit` shuts down."""

    _ym_status_updated = Signal(dict)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        theme: ThemeManager | None = None,
        manager: ConfigManager | None = None,
        bus: EventBus | None = None,
        timer_provider: TimerProvider | None = None,
        submit_text: Callable[[str], None] | None = None,
        submit_chat_text: Callable[[str, str], None] | None = None,
        profiles: Callable[[], list[Profile]] | None = None,
        switch_profile: Callable[[Profile], object] | None = None,
        profile_manager: ProfileManager | None = None,
        snapshot: StatusSnapshot | None = None,
    ) -> None:
        super().__init__(parent)
        application = QApplication.instance()
        if theme is None:
            if not isinstance(application, QApplication):
                raise RuntimeError("MainWindow требует QApplication")
            theme = ThemeManager(application, parent=self)
            theme.apply()
        self._theme = theme
        self._manager = manager or ConfigManager()
        self._bus = bus
        self._submit_text = submit_text
        self._submit_chat_text = submit_chat_text
        self._profiles = profiles
        self._switch_profile = switch_profile
        self._profile_manager = profile_manager
        self._pages: dict[str, SettingsTab] = {}
        self._current_section = "general"
        self._allow_close = False
        self._fullscreen = False
        self._pending_fullscreen = False
        self._windowed_geometry = QRect()
        self._restoring = True
        self._search_index = SettingsSearchIndex()
        self._unsubscribers: list[Callable[[], None]] = []
        # Last phrase printed from ``AssistantReplied``, so the ``TtsStarted``
        # that follows the same answer does not double the chat line.
        self._last_reply = ("", "")
        self._last_media_error = ""
        self._ym_status_updated.connect(self._apply_ym_status, Qt.ConnectionType.QueuedConnection)
        self._last_step_bubble: str | None = None
        self._agent_request_id = ""
        self._obsidian_view: ObsidianView | QmlView | None = None
        self._pipeline: Pipeline | None = None
        self._current_state = "idle"
        self._current_mode_name = mode_from_config(self._manager.settings).value
        self._current_profile_name = "По умолчанию"
        self._wake_detections = 0
        self._wake_false_positives = 0
        self._last_wake_phrase = ""
        self._last_wake_confidence = 0.0
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(2000)
        self._telemetry_timer.timeout.connect(self._update_telemetry)
        self._ym_listener_attached = False

        self.setWindowTitle(__app_name__)
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)

        backend = os.environ.get("AYRIS_GUI_BACKEND", "obsidian").lower()
        self._use_modern = (
            backend != "classic"
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and not os.environ.get("AYRIS_TEST_OFFSCREEN")
            and QGuiApplication.platformName() != "offscreen"
        )
        if not self._use_modern:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.setMinimumSize(theme.metric("window_min_width"), theme.metric("window_min_height"))
        self.setCentralWidget(self._build_central_widget(timer_provider))
        self._resize_frame = _WindowResizeFrame(self)

        self._state_timer = QTimer(self)
        self._state_timer.setSingleShot(True)
        self._state_timer.setInterval(_STATE_DEBOUNCE_MS)
        self._state_timer.timeout.connect(self._save_window_state)

        self._subscribe_to_bus()
        self._reload_profiles()
        # Reflect the saved overlay appearance at once; only force the system
        # theme when the user asked to follow it, so the «Общие» choice stands.
        self._apply_overlay(self._manager.settings.overlay)
        if self._manager.settings.overlay.follow_system_theme:
            self._theme.set_mode("system")
        if snapshot is not None:
            self.sync(snapshot)

        self._restore_window_state()
        self._restoring = False

    # -- properties kept for compatibility ----------------------------------

    @property
    def created_sections(self) -> tuple[str, ...]:
        return tuple(self._pages)

    @property
    def current_section(self) -> str:
        return self._current_section

    @property
    def search_index(self) -> SettingsSearchIndex:
        return self._search_index

    @property
    def settings_open(self) -> bool:
        return self._settings_layer.is_open

    # -- public dashboard API -----------------------------------------------

    def set_state(self, state: SphereState | AssistantState | str) -> None:
        """Drive the sphere, the microphone highlight and the status line."""
        value = state.value if isinstance(state, SphereState | AssistantState) else str(state)
        self._current_state = value
        self._showcase.set_state(value)
        self._dialog.set_voice_active(value == SphereState.LISTENING.value)
        default = _STATE_STATUS.get(AssistantState(value))
        if default is not None:
            self._dialog.set_status(default)
        if self._obsidian_view is not None:
            self._obsidian_view.set_state(value)
            if default is not None:
                self._obsidian_view.set_status(default)

    def set_status(self, text: str) -> None:
        self._dialog.set_status(text)
        if self._obsidian_view is not None:
            self._obsidian_view.set_status(text)

    def add_message(self, role: DialogKind | str, text: str, request_id: str = "") -> None:
        if isinstance(role, DialogKind):
            kind = role
        else:
            kind = _ROLE_KIND.get(str(role), DialogKind.ANSWER)
        self._dialog.add_message(kind, text)
        if self._obsidian_view is not None:
            self._obsidian_view.add_message(kind.value, text, request_id)

    def set_level(
        self,
        level: float,
        *,
        gate_db: float | None = None,
        is_speech: bool = False,
        vad_db: float | None = None,
    ) -> None:
        if not self.isVisible() or self.isMinimized():
            return
        rms = max(0.0, min(1.0, level))
        self._showcase.set_level(rms)
        if self._obsidian_view is not None:
            self._obsidian_view.set_level(rms, gate_db=gate_db, is_speech=is_speech, vad_db=vad_db)

    def set_mic(self, *, enabled: bool, mode: MicMode) -> None:
        self._mic_enabled = enabled
        self._dialog.set_mic(enabled=enabled, mode=mode)
        if self._obsidian_view is not None:
            mode_str = mode.value if hasattr(mode, "value") else str(mode)
            self._obsidian_view.set_mic(enabled, mode_str)

    def set_online(self, *, online: bool, detail: str = "") -> None:
        self._dialog.set_online(online=online, detail=detail)

    def set_profile(self, name: str) -> None:
        self._current_profile_name = name
        self._dialog.set_profile(name)
        if self._obsidian_view is not None:
            self._obsidian_view.set_profile(name)

    def sync(self, snapshot: StatusSnapshot) -> None:
        self.set_state(snapshot.state.value)
        self.set_mic(enabled=snapshot.mic_enabled, mode=snapshot.mic_mode)
        self.set_online(online=snapshot.online, detail=snapshot.detail)

    # -- settings sections --------------------------------------------------

    def open_section(self, key: str) -> SettingsTab:
        # Create a section page only on its first visit.
        spec = tab_spec(key)
        page = self._pages.get(key)
        if page is None:
            page = (
                spec.factory(self._manager, self._theme, self._bus)
                if spec.factory is not None
                else PlaceholderTab(spec, self._manager, self._theme, self._bus)
            )
            self._pages[key] = page
            self._stack.addWidget(page)
            page.search_entries_changed.connect(lambda page=page: self._index_page(page))
            self._index_page(page)
            # The «Команды» editor asks for the whole layer while a command is open;
            # collapse the section nav + search then, restore it on the way back.
            immersive = getattr(page, "immersive_changed", None)
            if immersive is not None:
                immersive.connect(self._set_settings_immersive)
        self._current_section = key
        self._stack.setCurrentWidget(page)
        self._sidebar.select_section(key)
        self._schedule_state_save()
        if self._obsidian_view is not None:
            import json

            self._obsidian_view.run_js(f"if(typeof openSP==='function')openSP({json.dumps(key)});")
        return page

    def _set_settings_immersive(self, immersive: bool) -> None:
        """Hide the section nav + search while a full-layer editor (node canvas) is open.

        The «Команды» tab fires this when its editor screen opens: the node canvas then
        spans the whole layer instead of sharing it with the settings block, and the
        editor's own «← К списку команд» brings the nav back.
        """
        self._sidebar.setVisible(not immersive)
        self._search_field.setVisible(not immersive)

    def open_settings(self) -> None:
        # Drop the WebGL sphere's native surface so the layer can cover the panel.
        self._showcase.set_sphere_visible(False)
        self._settings_layer.setGeometry(self._root.rect())
        self._settings_layer.open_layer()
        if self._obsidian_view is not None:
            self._obsidian_view.run_js(
                "const s=document.getElementById('settings');if(s)s.classList.add('show');"
            )

    def close_settings(self) -> None:
        self._settings_layer.close_layer()
        if self._obsidian_view is not None:
            self._obsidian_view.run_js(
                "const s=document.getElementById('settings');if(s)s.classList.remove('show');"
            )

    def toggle_settings(self) -> None:
        if self._settings_layer.is_open:
            self.close_settings()
        else:
            self.open_settings()

    def _on_settings_closed(self) -> None:
        for page in self._pages.values():
            page.flush_pending()
        # Restore the sphere hidden in open_settings, then return focus to input.
        self._showcase.set_sphere_visible(True)
        self._dialog.focus_command()

    # -- full screen --------------------------------------------------------

    @property
    def fullscreen(self) -> bool:
        return self._fullscreen

    def toggle_fullscreen(self) -> None:
        self.set_fullscreen(not self.isFullScreen())

    def set_fullscreen(self, active: bool) -> None:
        """Enter or leave full screen, flattening the frameless card's corners.

        The window is frameless with a translucent, rounded background, so a
        plain ``showFullScreen`` would leave the desktop showing through the
        rounded corners. The panels and the root card drop their radius and
        border while full-screen, then restore them on the way back.
        """
        if active == self.isFullScreen():
            return
        if active:
            self._windowed_geometry = self.normalGeometry()
        self._apply_fullscreen_chrome(active)
        if active:
            self.showFullScreen()
        else:
            self.showNormal()
            if self._windowed_geometry.isValid():
                self.setGeometry(self._windowed_geometry)
        # A deliberate toggle is worth persisting at once, not on the debounce.
        self._save_window_state()

    def _apply_fullscreen_chrome(self, active: bool) -> None:
        # Flatten (or restore) the frameless card's corners and the panels; the
        # actual show/normal transition is the caller's job.
        self._fullscreen = active
        self._showcase.set_fullscreen(active)
        self._dialog.set_flat(active)
        self._refresh_theme()
        if self._obsidian_view is not None:
            self._obsidian_view.run_js(f"window.ayrisAPI?.setFullscreen?.({json.dumps(active)});")
        if self._use_modern:
            self._apply_dwm_corners()

    def _apply_dwm_corners(self) -> None:
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import byref, c_int

            # 33 = DWMWA_WINDOW_CORNER_PREFERENCE: 1 = DWMWCP_DONOTROUND, 2 = DWMWCP_ROUND
            val = c_int(1 if self._fullscreen else 2)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                int(self.winId()), 33, byref(val), ctypes.sizeof(val)
            )
        except Exception:
            pass

    # -- lifecycle ----------------------------------------------------------

    def exit(self) -> None:
        # Closing is accepted only during explicit application shutdown.
        if self._allow_close:
            return
        self._allow_close = True
        self._state_timer.stop()
        if hasattr(self, "_telemetry_timer"):
            self._telemetry_timer.stop()
        obsidian_shutdown = getattr(self._obsidian_view, "shutdown", None)
        if callable(obsidian_shutdown):
            obsidian_shutdown()
        for page in self._pages.values():
            page.flush_pending()
        self._save_window_state()
        for unsubscribe in self._unsubscribers:
            unsubscribe()
        self._unsubscribers.clear()
        for page in self._pages.values():
            page.dispose()
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        for page in self._pages.values():
            page.flush_pending()
        self._save_window_state()
        if self._allow_close:
            event.accept()
            return
        self.hide()
        event.ignore()

    def moveEvent(self, event: QMoveEvent) -> None:  # noqa: N802
        super().moveEvent(event)
        self._schedule_state_save()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._settings_layer.setGeometry(self._root.rect())
        self._resize_frame.setGeometry(self.rect())
        self._schedule_state_save()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        if self._pending_fullscreen and not self._fullscreen:
            self._pending_fullscreen = False
            self.set_fullscreen(True)
        if self._use_modern:
            self._apply_dwm_corners()
        if self._obsidian_view is not None and not self.isMinimized():
            self._obsidian_view.set_window_paused(False)
            if not self._telemetry_timer.isActive():
                self._telemetry_timer.start()
            self._update_telemetry()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        if self._obsidian_view is not None:
            self._obsidian_view.set_window_paused(True)
        if hasattr(self, "_telemetry_timer") and self._telemetry_timer.isActive():
            self._telemetry_timer.stop()
        super().hideEvent(event)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        # Keep the chrome in sync when something outside set_fullscreen changes
        # the window state — e.g. a tray restore calling showNormal(). Minimising
        # keeps the full-screen intent so restoring from the taskbar returns to it.
        if event.type() == QEvent.Type.WindowStateChange:
            state = self.windowState()
            non_windowed = (
                Qt.WindowState.WindowMinimized
                | Qt.WindowState.WindowMaximized
                | Qt.WindowState.WindowFullScreen
            )
            self._resize_frame.setVisible(not (state & non_windowed))
            if state & Qt.WindowState.WindowMinimized:
                if self._obsidian_view is not None:
                    self._obsidian_view.set_window_paused(True)
                if hasattr(self, "_telemetry_timer") and self._telemetry_timer.isActive():
                    self._telemetry_timer.stop()
                return
            if self._obsidian_view is not None and self.isVisible():
                self._obsidian_view.set_window_paused(False)
                if not self._telemetry_timer.isActive():
                    self._telemetry_timer.start()
            is_fullscreen = bool(state & Qt.WindowState.WindowFullScreen)
            if is_fullscreen != self._fullscreen:
                self._apply_fullscreen_chrome(is_fullscreen)
                self._schedule_state_save()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._settings_layer.is_open:
            self.close_settings()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._fullscreen:
            self.set_fullscreen(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._search_field and event.type() == QEvent.Type.KeyPress:
            key_event = event if isinstance(event, QKeyEvent) else None
            if key_event is not None and self._search_popup.isVisible():
                if key_event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                    step = 1 if key_event.key() == Qt.Key.Key_Down else -1
                    row = (self._search_popup.currentRow() + step) % self._search_popup.count()
                    self._search_popup.setCurrentRow(row)
                    return True
                if key_event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    item = self._search_popup.currentItem()
                    if item is not None:
                        self._search_popup.activate_current()
                    return True
                if key_event.key() == Qt.Key.Key_Escape:
                    self._search_popup.hide()
                    return True
        return super().eventFilter(watched, event)

    # -- construction -------------------------------------------------------

    def _build_central_widget(self, timer_provider: TimerProvider | None) -> QWidget:
        self._root = QFrame(self)
        self._root.setObjectName("windowRoot")
        outer = QHBoxLayout(self._root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._showcase = ShowcasePanel(self._theme, self._root)
        self._showcase.drag_started.connect(self._start_system_move)
        self._showcase.fullscreen_toggle_requested.connect(self.toggle_fullscreen)

        separator = QFrame(self._root)
        separator.setObjectName("columnSeam")
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFixedWidth(1)

        self._dialog = DialogView(self._theme, timer_provider=timer_provider, parent=self._root)
        self._dialog.settings_requested.connect(self.toggle_settings)
        self._dialog.minimize_requested.connect(self.showMinimized)
        self._dialog.close_requested.connect(self.close)
        self._dialog.command_submitted.connect(self._on_command)
        self._dialog.voice_requested.connect(self._on_voice)
        self._dialog.code_requested.connect(self._dialog.focus_command)
        self._dialog.profile_selected.connect(self._on_profile_chosen)
        self._dialog.drag_started.connect(self._start_system_move)

        outer.addWidget(self._showcase, 56)
        outer.addWidget(separator)
        outer.addWidget(self._dialog, 44)

        self._build_settings_layer()
        self._theme.theme_changed.connect(self._refresh_theme)
        self._refresh_theme()

        self._container = QStackedWidget(self)
        self._container.setStyleSheet("background: transparent; border: none;")
        self._container.addWidget(self._root)

        if self._use_modern:
            try:
                from ayris.gui.obsidian.server import ensure_obsidian_server
                from ayris.gui.obsidian.view import ObsidianView

                server = ensure_obsidian_server(window=self)
                self._obsidian_view = ObsidianView(
                    window=self, server=server, parent=self._container
                )
                self._container.addWidget(self._obsidian_view)
                self._container.setCurrentWidget(self._obsidian_view)
                if self.isVisible() and not self.isMinimized():
                    self._telemetry_timer.start()
                    self._update_telemetry()
            except Exception:
                _log.exception(
                    "Не удалось запустить ObsidianView, используется классический интерфейс"
                )
                self._obsidian_view = None
                self._container.setCurrentWidget(self._root)
        else:
            self._container.setCurrentWidget(self._root)

        return self._container

    def _build_settings_layer(self) -> None:
        self._settings_layer = SettingsLayer(self._theme, self._root)
        self._settings_layer.closed.connect(self._on_settings_closed)
        self._settings_layer.drag_started.connect(self._start_system_move)

        self._search_field = SearchField(
            self._settings_layer, placeholder="Найти настройку", theme=self._theme
        )
        self._search_field.installEventFilter(self)
        self._settings_layer.body_layout.addWidget(self._search_field)

        content = QHBoxLayout()
        content.setSpacing(self._theme.metric("spacing_lg"))
        self._sidebar = NavSidebar(SECTIONS, self._theme, self._settings_layer)
        self._stack = QStackedWidget(self._settings_layer)
        content.addWidget(self._sidebar)
        content.addWidget(self._stack, 1)
        self._settings_layer.body_layout.addLayout(content, 1)

        self._search_popup = SettingsSearch(self._search_index, self._theme, self)
        self._search_field.search_changed.connect(
            lambda query: self._search_popup.update_query(query, self._search_field)
        )
        self._search_popup.chosen.connect(self._open_search_result)
        self._sidebar.section_selected.connect(self.open_section)

    # -- event bus ----------------------------------------------------------

    def _subscribe_to_bus(self) -> None:
        bus = self._bus
        if bus is None:
            return
        self._unsubscribers = [
            bus.subscribe(ModeChanged, self._on_mode),
            bus.subscribe(PipelineStateChanged, self._on_pipeline_stage),
            bus.subscribe(AudioLevelChanged, self._on_level),
            bus.subscribe(MicToggled, self._on_mic),
            bus.subscribe(OnlineStatusChanged, self._on_online),
            bus.subscribe(ProfileSwitched, self._on_profile_switched),
            bus.subscribe(TranscriptReady, self._on_transcript),
            bus.subscribe(AssistantReplied, self._on_reply),
            bus.subscribe(AgentStepStarted, self._on_agent_step_started),
            bus.subscribe(AgentStepFinished, self._on_agent_step_finished),
            bus.subscribe(AgentTurnFinished, self._on_agent_turn_finished),
            bus.subscribe(TtsStarted, self._on_answer),
            bus.subscribe(TtsFinished, self._on_tts_finished),
            bus.subscribe(ActionFailed, self._on_action_failed),
            bus.subscribe(MacroFailed, self._on_macro_failed),
            bus.subscribe(OverlayToggleRequested, self._on_toggle_visibility),
            bus.subscribe(OverlayVisibilityRequested, self._on_visibility),
            bus.subscribe(OpenCommandRequested, self._on_open_command),
            bus.subscribe(ConfigChanged, self._on_config_changed),
            bus.subscribe(WakeWordDetected, self._on_wake_detected),
            bus.subscribe(CancelRequested, self._on_cancel_requested),
        ]

    def _on_config_changed(self, event: ConfigChanged) -> None:
        """Reflect a live «Панель / Сфера» edit in the running window."""
        from ayris.audio.endpoint_runtime import ENDPOINT_PATHS, endpoint_values

        if event.touches("ai"):
            self._current_mode_name = mode_from_config(event.settings).value
            if self._obsidian_view is not None:
                self._obsidian_view.set_mode(self._current_mode_name)
        if self._obsidian_view is not None and ENDPOINT_PATHS.intersection(event.diff.paths):
            values = endpoint_values(event.settings.voice.audio_input)
            self._obsidian_view.run_js(f"window.syncEndpointFromConfig?.({json.dumps(values)});")
        if not event.touches("overlay"):
            return
        overlay = event.settings.overlay
        self._apply_overlay(overlay)
        if "overlay.follow_system_theme" in event.diff.paths:
            self._apply_theme_follow(overlay.follow_system_theme)

    def _on_mode(self, event: ModeChanged) -> None:
        if not self._accept_conversation_event(event):
            return
        self._set_conversation_state(event.state)
        self.set_mic(enabled=self._current_mic_enabled(), mode=event.mic_mode)
        if event.state is AssistantState.ERROR and event.detail:
            self.set_status(event.detail)

    def _on_level(self, event: AudioLevelChanged) -> None:
        self.set_level(
            event.rms, gate_db=event.gate_db, is_speech=event.is_speech, vad_db=event.vad_db
        )

    def _on_pipeline_stage(self, event: PipelineStateChanged) -> None:
        if (
            self._obsidian_view is not None
            and self._accept_conversation_event(event)
            and event.state.value in {"listening", "understanding"}
        ):
            self._obsidian_view.bind_voice_request(event.session_id)

    def _on_mic(self, event: MicToggled) -> None:
        mode = event.mic_mode if event.mic_mode is not None else MicMode.HYBRID
        self._mic_enabled = event.enabled
        self.set_mic(enabled=event.enabled, mode=mode)

    def _on_online(self, event: OnlineStatusChanged) -> None:
        self.set_online(online=event.online, detail=event.detail)

    def _on_profile_switched(self, event: ProfileSwitched) -> None:
        self.set_profile(event.profile.name)
        self._reload_profiles()

    def _on_transcript(self, event: TranscriptReady) -> None:
        if not self._accept_conversation_event(event):
            return
        if event.is_final and self._show_transcript():
            self.add_message(DialogKind.HEARD, event.text, event.scope.session_id)

    def _on_reply(self, event: AssistantReplied) -> None:
        """Print what Ayris has to say, whether or not it will be spoken.

        The pipeline publishes this before synthesis is even attempted, so the
        chat no longer depends on a working voice — and failures reach the window
        at all, which they never did while the only channel was the speakers.
        """
        if not self._accept_conversation_event(event):
            return
        request_id = event.scope.session_id
        self._last_reply = (request_id, event.text)
        if event.failed:
            if self._show_errors():
                self.add_message(DialogKind.ERROR, event.text, request_id)
        elif self._show_answers():
            self.add_message(DialogKind.ANSWER, event.text, request_id)
        self.set_status(event.text)
        if not event.spoken:
            self._set_conversation_state("idle")

    def _on_agent_step_started(self, event: AgentStepStarted) -> None:
        """Update live status line as agent reaches for a tool without spamming chat bubbles."""
        if not self._accept_conversation_event(event):
            return
        self._agent_request_id = event.scope.session_id
        self.set_status(f"Выполняю: {event.tool}...")

    def _on_agent_step_finished(self, event: AgentStepFinished) -> None:
        if not self._accept_conversation_event(event):
            return
        if not self._show_answers():
            return
        if event.tool in _SILENT_AGENT_TOOLS:
            # Internal inspection/reading tool: don't clutter the user chat
            return
        if not event.ok:
            # Итог запроса придёт через AssistantReplied.
            return
        msg = self._format_clean_step(event.tool, event.ok, event.result_preview)
        if msg == self._last_step_bubble:
            return
        self._last_step_bubble = msg
        self.add_message(DialogKind.STEP, msg, event.scope.session_id)

    def _on_agent_turn_finished(self, event: AgentTurnFinished) -> None:
        if not self._accept_conversation_event(event):
            return
        self._last_step_bubble = None
        self._agent_request_id = ""
        # The final answer is printed by :class:`AssistantReplied`; printing
        # ``answer`` here too would double it. Only a quiet note on a cut-off run.
        if event.stop_reason == "max_steps":
            self.set_status("Остановилась: достигнут предел шагов агента.")

    @staticmethod
    def _format_clean_step(tool: str, ok: bool, result_preview: str) -> str:
        """Produce a clean, user-friendly single-line description of an agent action."""
        mark = "✓" if ok else "✗"
        if not result_preview:
            return f"{mark} {tool}"
        first_line = result_preview.split("\n")[0].strip()
        clean = re.sub(r"\.\s*\d+\s*$", "", first_line)
        clean = re.sub(r"\.\s*(?:True|False|None)\b", "", clean)
        clean = re.sub(r"\s*\{.*?$", "", clean)
        clean = re.sub(r"\s*\[.*?$", "", clean)
        clean = clean.strip().rstrip(".")
        if not clean:
            clean = tool
        return f"{mark} {clean}"

    @staticmethod
    def _fmt_args(args: JsonObject) -> str:
        """Compact one-line view of a step's (already masked) arguments."""
        if not args:
            return ""
        joined = ", ".join(f"{key}={value}" for key, value in args.items())
        if len(joined) > 80:
            joined = joined[:80] + "…"
        return f" ({joined})"

    def _on_answer(self, event: TtsStarted) -> None:
        if not self._accept_conversation_event(event):
            return
        self._set_conversation_state("speaking")
        # Anything the pipeline answers is already on screen from
        # :class:`AssistantReplied`; printing it again on the echo would double
        # every line. What is left here is speech that belongs to no session —
        # the «скажи» action, a voice sample — which still deserves a line.
        request_id = event.scope.session_id
        if event.text and (request_id, event.text) == self._last_reply:
            self.set_status(event.text)
            return
        if self._show_answers():
            self.add_message(DialogKind.ANSWER, event.text, request_id)
        self.set_status(event.text)

    def _accept_conversation_event(self, event: Event) -> bool:
        """Поздняя реплика не меняет текущий диалог; глобальные события совместимы."""
        return (
            self._pipeline is None
            or not event.scope.active
            or event.scope == self._pipeline.latest_scope
        )

    def _set_conversation_state(self, fallback: AssistantState | str) -> None:
        self.set_state(self._pipeline.visual_state if self._pipeline is not None else fallback)

    def _on_tts_finished(self, event: TtsFinished) -> None:
        if self._accept_conversation_event(event):
            self._set_conversation_state("idle")

    def _on_cancel_requested(self, event: CancelRequested) -> None:
        if self._accept_conversation_event(event):
            self._set_conversation_state("idle")

    def _on_action_failed(self, event: ActionFailed) -> None:
        if not self._accept_conversation_event(event):
            return
        if event.scope.active and event.scope.session_id == self._agent_request_id:
            return
        if self._show_errors():
            self.add_message(
                DialogKind.ERROR, event.user_message or event.error, event.scope.session_id
            )
        self._set_conversation_state("idle")

    def _on_macro_failed(self, event: MacroFailed) -> None:
        if not self._accept_conversation_event(event):
            return
        if self._show_errors():
            self.add_message(
                DialogKind.ERROR, event.user_message or event.error, event.scope.session_id
            )
        self._set_conversation_state("idle")

    def _on_toggle_visibility(self, _event: OverlayToggleRequested) -> None:
        if self.isVisible():
            self.hide()
        else:
            self._raise_and_focus()

    def _on_visibility(self, event: OverlayVisibilityRequested) -> None:
        if event.visible:
            self._raise_and_focus()
        else:
            self.hide()

    def _on_open_command(self, event: OpenCommandRequested) -> None:
        # The «Открыть команду» link in the «Горячие клавиши» tab (task 55): make
        # sure the settings layer is up, switch to «Команды», and select the command.
        if not self._settings_layer.is_open:
            self.open_settings()
        page = self.open_section("commands")
        reveal = getattr(page, "reveal_command", None)
        if callable(reveal):
            reveal(event.command_id)

    # -- interaction --------------------------------------------------------

    def _on_command(self, text: str, request_id: str = "") -> None:
        _log.info("Получена текстовая команда: %s", text)
        self._set_conversation_state("thinking")
        self._dialog.add_message(DialogKind.HEARD, text)
        if request_id and self._submit_chat_text is not None:
            self._submit_chat_text(text, request_id)
        elif self._submit_text is not None:
            self._submit_text(text)

    def cancel_current_action(self) -> None:
        """Cancel current session, speech, macros, and reset UI state."""
        _log.info("Отмена текущего действия по запросу пользователя")
        if self._bus is not None:
            self._bus.publish(CancelRequested(reason="user"))
        if self._pipeline is not None:
            with contextlib.suppress(Exception):
                self._pipeline.cancel(reason="user")
        self._set_conversation_state("idle")

    def _on_voice(self) -> None:
        if self._bus is not None:
            self._bus.publish(MicToggleRequested())

    def _on_trigger_voice(self) -> None:
        if self._bus is None:
            return
        if self._current_state in ("listening", "recording"):
            self._bus.publish(CancelRequested(reason="user"))
        else:
            self._bus.publish(WakeWordDetected(phrase="<ptt>"))

    def _on_wake_detected(self, event: WakeWordDetected) -> None:
        if event.phrase != "<ptt>":
            self._wake_detections += 1
            self._last_wake_phrase = event.phrase
            self._last_wake_confidence = event.confidence
            if self._obsidian_view is not None:
                self._obsidian_view.on_wake_detected(
                    event.phrase,
                    event.confidence,
                    self._wake_detections,
                    self._wake_false_positives,
                )

    def _on_wake_reset(self) -> None:
        self._wake_detections = 0
        self._wake_false_positives = 0
        self._last_wake_phrase = ""
        self._last_wake_confidence = 0.0
        if self._obsidian_view is not None:
            self._obsidian_view.on_wake_detected("", 0.0, 0, 0)

    def _on_wake_mark_false(self) -> None:
        self._wake_false_positives += 1
        if self._obsidian_view is not None:
            self._obsidian_view.on_wake_detected(
                self._last_wake_phrase,
                self._last_wake_confidence,
                self._wake_detections,
                self._wake_false_positives,
            )

    def _on_pick_model(self) -> None:
        import shutil
        from pathlib import Path

        from PySide6.QtWidgets import QFileDialog

        from ayris.core.paths import get_paths

        engine = str(self._manager.settings.voice.tts.engine)
        ext = ".onnx" if engine == "piper" else (".pth" if engine == "xtts" else ".onnx")
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите файл модели голоса",
            "",
            f"Модель голоса (*{ext})",
        )
        if not chosen:
            return
        source = Path(chosen)
        try:
            target_dir = get_paths().tts_models_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / source.name
            if source.resolve() != dest.resolve():
                shutil.copy2(source, dest)
            self._manager.apply({"voice.tts.voice": source.name})
        except Exception:
            _log.exception("Не удалось скопировать модель голоса")

    def _on_pick_color(self) -> None:
        import json

        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog

        current = self._manager.settings.overlay.sphere_accent or "#a855f7"
        chosen = QColorDialog.getColor(QColor(current), self, "Выберите акцентный цвет сферы")
        if chosen.isValid():
            hex_str = chosen.name()
            self._manager.apply({"overlay.sphere_accent": hex_str})
            if self._obsidian_view is not None:
                js = (
                    "if(window.ayrisAPI && window.ayrisAPI.onAccentChanged) "
                    f"window.ayrisAPI.onAccentChanged({json.dumps(hex_str)});"
                )
                self._obsidian_view.run_js(js)

    def _on_pick_gguf(self) -> None:
        from pathlib import Path

        from PySide6.QtWidgets import QFileDialog

        from ayris.core.paths import get_paths

        models_dir = str(get_paths().llm_models_dir)
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите GGUF файл модели",
            models_dir,
            "GGUF Models (*.gguf);;All Files (*)",
        )
        if chosen:
            p = Path(chosen)
            self._manager.apply({"ai.model_path": str(p), "ai.model": p.name})

    def _on_pick_folder(self, target: str) -> None:
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        if target in ("root", "models"):
            pm = getattr(self, "_profile_manager", None)
            if pm is None:
                return
            from ayris.core.paths import APP_DIR_NAME, native_path, native_path_problem

            current = pm.paths.root
            dlg_title = (
                "Выберите папку для данных и моделей Ayris"
                if target == "models"
                else "Выберите папку для данных Ayris"
            )
            chosen = QFileDialog.getExistingDirectory(self, dlg_title, str(current.parent))
            if not chosen:
                return
            dest = (Path(chosen).expanduser() / APP_DIR_NAME).resolve()
            if dest == current:
                if self._obsidian_view is not None:
                    self._obsidian_view.run_js("window.say?.('Это уже текущая папка данных');")
                return
            if native_path(dest) is None:
                QMessageBox.warning(
                    self,
                    "Недопустимый путь",
                    native_path_problem(dest, what="модели и данные"),
                    QMessageBox.StandardButton.Ok,
                    QMessageBox.StandardButton.NoButton,
                )
                return
            reply = QMessageBox.question(
                self,
                "Перенести папку данных и моделей?",
                f"Данные и модели Ayris будут скопированы в:\n{dest}\n\n"
                "После копирования перезапустите Ayris; старая папка останется резервной.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            import threading

            if self._obsidian_view is not None:
                self._obsidian_view.run_js("window.say?.('Копирование данных и моделей…');")

            def _copy_root() -> None:
                try:
                    pm.stage_root_change(dest)
                    if self._obsidian_view is not None:
                        self._obsidian_view.run_js(
                            "window.say?.('Данные скопированы. Перезапустите Ayris.');"
                            "window.loadProfilesData?.();"
                        )
                except Exception as exc:
                    if self._obsidian_view is not None:
                        msg = json.dumps(f"Ошибка переноса данных: {exc}")
                        self._obsidian_view.run_js(f"window.say?.({msg}, 'warn');")

            threading.Thread(target=_copy_root, name="ayris-stage-root", daemon=True).start()
            return

        chosen = QFileDialog.getExistingDirectory(self, "Выберите папку")
        if chosen and target == "actions.files.allowed_dirs":
            dirs = list(self._manager.settings.actions.files.allowed_dirs)
            if chosen not in dirs:
                dirs.append(chosen)
                self._manager.apply({"actions.files.allowed_dirs": dirs})

    def _on_import_profile(self) -> None:
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        pm = getattr(self, "_profile_manager", None)
        if pm is None:
            return
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Импортировать профиль из архива",
            str(pm.backups_dir),
            "Архивы профиля (*.zip);;Все файлы (*)",
        )
        if not chosen:
            return
        try:
            from ayris.core.portable_profile import ConflictPolicy

            pm.import_bundle(
                Path(chosen), policy=ConflictPolicy.RENAME, backup=True, apply_config=False
            )
            self._reload_profiles()
            if self._obsidian_view is not None:
                self._obsidian_view.run_js(
                    "window.say?.('Профиль успешно импортирован');" "window.loadProfilesData?.();"
                )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Ошибка импорта профиля",
                str(exc),
                QMessageBox.StandardButton.Ok,
                QMessageBox.StandardButton.NoButton,
            )

    def _on_export_profile(self) -> None:
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        pm = getattr(self, "_profile_manager", None)
        if pm is None or pm.active is None:
            return
        default_name = f"{pm.active.name}.zip"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Экспортировать профиль",
            str(pm.backups_dir / default_name),
            "Архивы профиля (*.zip);;Все файлы (*)",
        )
        if not chosen:
            return
        try:
            from ayris.core.portable_profile import export_bundle

            dest = Path(chosen)
            if dest.suffix.lower() != ".zip":
                dest = dest.with_suffix(".zip")
            export_bundle(
                pm.repositories,
                dest,
                profile=pm.active,
                settings=self._manager.settings,
                paths=pm.paths,
            )
            if self._obsidian_view is not None:
                self._obsidian_view.run_js(
                    f"window.say?.({json.dumps(f'Профиль экспортирован: {dest.name}')});"
                )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Ошибка экспорта профиля",
                str(exc),
                QMessageBox.StandardButton.Ok,
                QMessageBox.StandardButton.NoButton,
            )

    def _on_profile_chosen(self, profile: object) -> None:
        if isinstance(profile, Profile) and self._switch_profile is not None:
            self._switch_profile(profile)

    def _reload_profiles(self) -> None:
        if self._profiles is not None:
            profs = tuple(self._profiles())
            self._dialog.set_profiles(profs)
            if self._obsidian_view is not None:
                self._obsidian_view.set_profiles([p.name for p in profs])

    def _on_ym_status_update(self, st: dict[str, Any]) -> None:
        """Deliver worker notifications to the Qt UI thread."""
        self._ym_status_updated.emit(dict(st))

    # The pinned PySide6 stub accepts only unary callables, including self.
    @Slot(dict)  # type: ignore[arg-type]
    def _apply_ym_status(self, st: dict[str, Any]) -> None:
        error = str(st.get("error", ""))
        if error and error != self._last_media_error:
            self.add_message(DialogKind.ERROR, error)
        self._last_media_error = error
        if self._obsidian_view is not None:
            self._obsidian_view.set_media(
                title=str(st.get("title", "")),
                artist=str(st.get("artist", "")),
                pos_s=float(st.get("position_s", 0.0)),
                dur_s=float(st.get("duration_s", 0.0)),
                playing=bool(st.get("playing", False)),
                has_media=bool(st.get("has_media", False)),
                cover_url=str(st.get("cover_url", "")),
            )

    def _update_telemetry(self) -> None:
        if self._obsidian_view is None or not self.isVisible() or self.isMinimized():
            return
        try:
            from ayris.utils.telemetry import collect_telemetry

            snap = collect_telemetry()
            self._obsidian_view.set_telemetry(
                snap.app_cpu,
                snap.app_ram_mb,
                snap.gpu,
                snap.sys_cpu,
                snap.sys_ram,
                snap.sys_ram_used_gb,
                snap.sys_ram_total_gb,
            )

            try:
                ym_mod = sys.modules.get("ayris.actions.media.ym_player")
                if ym_mod is not None:
                    ym = ym_mod.peek_ym_player()
                    if ym is not None:
                        if not self._ym_listener_attached:
                            ym.add_listener(self._on_ym_status_update)
                            self._ym_listener_attached = True
                        if ym.has_current_track:
                            st = ym.get_status()
                            self._last_media_empty = False
                            self._obsidian_view.set_media(
                                title=st["title"],
                                artist=st["artist"],
                                pos_s=float(st["position_s"]),
                                dur_s=float(st["duration_s"]),
                                playing=bool(st["playing"]),
                                has_media=bool(st["has_media"]),
                                cover_url=str(st.get("cover_url", "")),
                            )
                            return
            except Exception:
                pass

            # In this app session, the widget only reflects music started via Ayris (YMPlayer).
            # External OS sounds / other applications are not captured here.
            if not getattr(self, "_last_media_empty", False):
                self._last_media_empty = True
                self._obsidian_view.set_media(
                    title="",
                    artist="",
                    pos_s=0.0,
                    dur_s=0.0,
                    playing=False,
                    has_media=False,
                )
        except Exception:
            _log.debug("Telemetry/media update failed", exc_info=True)

    def _start_system_move(self) -> None:
        handle = self.windowHandle()
        if handle is not None:
            handle.startSystemMove()

    def _raise_and_focus(self) -> None:
        self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    # -- helpers ------------------------------------------------------------

    def _current_mic_enabled(self) -> bool:
        return getattr(self, "_mic_enabled", True)

    def _show_transcript(self) -> bool:
        return self._overlay_flag("show_transcript")

    def _show_answers(self) -> bool:
        return self._overlay_flag("show_answers")

    def _show_errors(self) -> bool:
        return self._overlay_flag("show_errors")

    def _overlay_flag(self, name: str) -> bool:
        try:
            return bool(getattr(self._manager.settings.overlay, name))
        except Exception:  # pragma: no cover - defensive: settings shape drift
            return True

    def _apply_overlay(self, overlay: OverlayConfig) -> None:
        """Push the whole «Панель / Сфера» appearance into the running window."""
        apply_overlay_appearance(self._showcase.sphere, overlay)
        self._dialog.apply_overlay(overlay)

    def _apply_theme_follow(self, follow: bool) -> None:
        """React to the «следовать системной теме» toggle from the overlay tab.

        On — hand the theme to the OS; off — restore the explicit choice from the
        «Общие» tab. Ownership of the current mode is shared with that tab on a
        last-write-wins basis; the paths differ, so a single edit never fights.
        """
        if follow:
            self._theme.set_mode("system")
        elif self._manager.settings.general.theme == "light":
            self._theme.set_mode("light")
        elif self._manager.settings.general.theme == "system":
            self._theme.set_mode("system")
        else:
            self._theme.set_mode("dark")

    def _index_page(self, page: SettingsTab) -> None:
        for entry in page.search_entries:
            self._search_index.add(entry)

    def _open_search_result(self, entry: object) -> None:
        if not isinstance(entry, SearchEntry):
            return
        self.open_section(entry.section_key)
        if entry.scroll_area is not None:
            entry.scroll_area.ensureWidgetVisible(entry.widget)
        highlight_widget(entry.widget, self._theme)
        self._search_field.clear()

    def _refresh_theme(self, _theme: object | None = None) -> None:
        color = self._theme.theme.color
        radius = 0 if self._fullscreen else self._theme.metric("radius_lg")
        border = "none" if self._fullscreen else f"1px solid {color('border')}"
        self._root.setStyleSheet(
            f"#windowRoot {{ background: {color('surface')};"
            f" border: {border}; border-radius: {radius}px; }}"
            f"#columnSeam {{ color: {color('border')}; background: {color('border')};"
            " border: none; }"
        )
        if self._obsidian_view is not None and hasattr(self._obsidian_view, "set_theme"):
            try:
                mode = getattr(self._theme, "mode", None)
                theme_setting = (
                    mode
                    if mode in ("dark_purple", "dark", "light", "system")
                    else self._manager.settings.general.theme
                )
                self._obsidian_view.set_theme(str(theme_setting))
            except Exception:
                _log.debug("Не удалось синхронизировать тему в ObsidianView", exc_info=True)

    # -- window state -------------------------------------------------------

    def _restore_window_state(self) -> None:
        state = self._manager.settings.window
        screens = tuple(screen.availableGeometry() for screen in QGuiApplication.screens())
        primary_screen = QGuiApplication.primaryScreen()
        if primary_screen is not None:
            primary = primary_screen.availableGeometry()
            self.setGeometry(restored_geometry(state, screens, primary))
        else:  # pragma: no cover - Qt stubs claim this headless branch is impossible
            self.resize(state.width, state.height)  # type: ignore[unreachable]
        key = state.section if any(spec.key == state.section for spec in SECTIONS) else "general"
        self.open_section(key)
        # Defer full screen to the first show: applying it here would force the
        # window visible before the caller (and start-minimized) had their say.
        self._pending_fullscreen = state.fullscreen

    def _schedule_state_save(self) -> None:
        if not self._restoring and hasattr(self, "_state_timer"):
            self._state_timer.start()

    def _save_window_state(self) -> None:
        values: dict[str, object] = {
            "window.section": self._current_section,
            "window.fullscreen": self._fullscreen,
        }
        geometry = self._windowed_geometry if self._fullscreen else self.normalGeometry()
        if geometry.isValid():
            values.update(
                {
                    "window.x": geometry.x(),
                    "window.y": geometry.y(),
                    "window.width": geometry.width(),
                    "window.height": geometry.height(),
                }
            )
        current = self._manager.settings.window
        if all(
            getattr(current, path.removeprefix("window.")) == value
            for path, value in values.items()
        ):
            return
        self._manager.apply(values)
