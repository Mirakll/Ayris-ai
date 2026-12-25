"""QWebEngineView wrapper for the Obsidian 2c interface."""

from __future__ import annotations

import contextlib
import json
import logging
import threading
from typing import TYPE_CHECKING

from PySide6.QtCore import QCoreApplication, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMenu, QVBoxLayout, QWidget

from ayris.gui.obsidian.server import OBSIDIAN_PAGE, ObsidianServer

if TYPE_CHECKING:
    from pathlib import Path

    from ayris.gui.main_window import MainWindow

_log = logging.getLogger(__name__)

_SMOKE_SCRIPT = """
(() => {
  if (!window.ayrisAPI || !window.setHomeHero) return 'waiting for Obsidian';
  if (typeof window._icosaAPI?.setMode !== 'function') {
    const icosa = document.querySelector('#hero-icosa iframe');
    if (typeof icosa?.contentWindow?.setMode !== 'function') return 'waiting for icosahedron';
  }
  window.setHomeHero('sphere');
  const sphere = document.querySelector('#hero-sphere iframe');
  if (typeof sphere?.contentWindow?.setMode !== 'function') return 'waiting for sphere';
  return 'ok';
})()
"""


def run_obsidian_self_test(report_path: Path) -> bool:
    """Load both WebGL avatars with a temporary WebEngine profile and local assets."""
    app = QApplication([])
    result = {"ok": False, "detail": "waiting for QtWebEngine"}
    with ObsidianServer(("127.0.0.1", 0), static_only=True) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            view = QWebEngineView()
            profile = QWebEngineProfile(view)
            page = QWebEnginePage(profile, profile)
            view.setPage(page)
            poll = QTimer(view)

            def checked(value: object) -> None:
                if isinstance(value, str) and value:
                    result["detail"] = value
                if value == "ok":
                    result["ok"] = True
                    app.quit()

            def loaded(ok: bool) -> None:
                if ok:
                    poll.start(200)
                else:
                    result["detail"] = "failed to load Obsidian page"
                    app.quit()

            poll.timeout.connect(lambda: page.runJavaScript(_SMOKE_SCRIPT, 0, checked))
            view.loadFinished.connect(loaded)

            def renderer_exited(
                status: QWebEnginePage.RenderProcessTerminationStatus, code: int
            ) -> None:
                result["detail"] = f"QtWebEngine renderer exited: {status.name} ({code})"
                app.quit()

            page.renderProcessTerminated.connect(renderer_exited)
            QTimer.singleShot(35000, app.quit)
            view.resize(1000, 720)
            view.show()
            view.load(QUrl(f"http://127.0.0.1:{server.server_port}{OBSIDIAN_PAGE}"))
            app.exec()
            poll.stop()
            view.close()
        finally:
            server.shutdown()
            thread.join()
    report_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result["ok"] is True


class _LoggingPage(QWebEnginePage):
    """Forwards JavaScript console output to logger for debugging."""

    def __init__(
        self,
        profile: QWebEngineProfile | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if profile is not None:
            super().__init__(profile, parent)
        else:
            super().__init__(parent)

    def javaScriptConsoleMessage(  # noqa: N802
        self, level: object, message: str, line: int, source: str
    ) -> None:
        _log.debug("obsidian-ui [%s] %s:%s %s", level, source, line, message)


class _ObsidianWebView(QWebEngineView):
    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        # The page owns its window menu. Keep native editing commands for text fields.
        event.accept()
        request = self.lastContextMenuRequest()
        if request is None or not request.isContentEditable():
            return
        menu = QMenu(self)
        for action, label in (
            (QWebEnginePage.WebAction.Cut, "Вырезать"),
            (QWebEnginePage.WebAction.Copy, "Копировать текст"),
            (QWebEnginePage.WebAction.Paste, "Вставить"),
            (QWebEnginePage.WebAction.SelectAll, "Выделить всё"),
        ):
            item = menu.addAction(label)
            page_action = self.pageAction(action)
            item.setEnabled(page_action.isEnabled())
            item.triggered.connect(page_action.trigger)
        menu.exec(event.globalPos())
        menu.deleteLater()


class ObsidianView(QWidget):
    """Hosts the Obsidian 2c HTML interface inside a QWebEngineView."""

    _eval_js_signal = Signal(str)

    def __init__(
        self,
        window: MainWindow,
        server: ObsidianServer,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._server = server
        self._ready = False
        self._mic_state = (True, "hybrid")

        self._eval_js_signal.connect(self._do_run_js)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        from ayris.core.paths import get_paths

        profile_dir = get_paths().root / "webengine"
        (profile_dir / "storage").mkdir(parents=True, exist_ok=True)
        (profile_dir / "cache").mkdir(parents=True, exist_ok=True)

        self._profile = QWebEngineProfile("ayris_obsidian", self)
        self._profile.setPersistentStoragePath(str(profile_dir / "storage"))
        self._profile.setCachePath(str(profile_dir / "cache"))

        self._view = _ObsidianWebView(self)
        self._page = _LoggingPage(self._profile, self._view)
        self._view.setPage(self._page)

        # Solid dark background prevents transparent GPU tile flicker and DWM bleed-through
        from PySide6.QtGui import QColor

        init_bg = self._bg_color_for_theme(self._current_theme_setting())
        self._page.setBackgroundColor(QColor(init_bg))
        self._view.setStyleSheet(f"background: {init_bg};")

        # Enable local storage and WebGL
        settings = self._page.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)

        layout.addWidget(self._view)

        # Connect bridge signals to window actions on the Qt thread
        signals = self._server.signals
        signals.command_requested.connect(self._on_command_requested)
        signals.cancel_requested.connect(self._window.cancel_current_action)
        signals.voice_toggled.connect(self._window._on_voice)
        signals.voice_triggered.connect(self._window._on_trigger_voice)
        signals.mode_requested.connect(self._on_mode_requested)
        signals.profile_requested.connect(self._on_profile_requested)
        signals.setting_update_requested.connect(self._on_setting_update_requested)
        signals.window_action_requested.connect(self._on_window_action)
        signals.pick_model_requested.connect(self._window._on_pick_model)
        signals.wake_reset_requested.connect(self._window._on_wake_reset)
        signals.wake_mark_false_requested.connect(self._window._on_wake_mark_false)
        signals.pick_color_requested.connect(self._window._on_pick_color)
        signals.pick_gguf_requested.connect(self._window._on_pick_gguf)
        signals.pick_folder_requested.connect(self._window._on_pick_folder)
        signals.import_profile_requested.connect(self._window._on_import_profile)
        signals.export_profile_requested.connect(self._window._on_export_profile)
        signals.clear_chat_requested.connect(self.clear_chat)

        self._view.loadStarted.connect(self._on_load_started)
        self._view.loadFinished.connect(self._on_load_finished)

        # Load the Obsidian 2c page from loopback server
        port = self._server.server_address[1]
        url = QUrl(f"http://127.0.0.1:{port}{OBSIDIAN_PAGE}")
        self._view.setUrl(url)

    def _on_load_started(self) -> None:
        self._ready = False

    def _on_load_finished(self, ok: bool) -> None:
        if not ok:
            _log.warning("Не удалось загрузить Obsidian 2c HTML интерфейс")
            return
        self._ready = True
        self.run_js(
            "window.isAyrisRuntime = true;"
            "document.documentElement.classList.add('runtime-env');"
            "document.body.classList.add('runtime');"
            f"window.ayrisAPI?.setFullscreen?.({json.dumps(self._window.fullscreen)});"
        )
        self.set_theme(self._current_theme_setting())
        # Synchronise current assistant state and profile immediately
        state = getattr(self._window, "_current_state", "idle")
        mode = getattr(self._window, "_current_mode_name", "hybrid")
        profile = getattr(self._window, "_current_profile_name", "По умолчанию")
        self.set_state(state)
        self.set_mode(mode)
        self.set_profile(profile)
        self.set_mic(*self._mic_state)

    def run_js(self, code: str) -> None:
        if not self._ready:
            return
        app = QCoreApplication.instance()
        if app is not None and QThread.currentThread() == app.thread():
            self._do_run_js(code)
        else:
            self._eval_js_signal.emit(code)

    def _do_run_js(self, code: str) -> None:
        if self._ready:
            try:
                self._page.runJavaScript(code)
            except Exception:
                _log.debug("Не удалось выполнить JS в ObsidianView", exc_info=True)

    _run_js = run_js

    def _on_command_requested(self, text: str, request_id: str) -> None:
        self._window._on_command(text, request_id)

    def _on_mode_requested(self, mode: str) -> None:
        from ayris.core.pipeline import NluMode
        from ayris.gui.tabs.ai import _MODE_FLAGS

        mode_map = {
            "commands": NluMode.COMMANDS,
            "hybrid": NluMode.HYBRID,
            "chat": NluMode.AI,
            "ai": NluMode.AI,
            "команды": NluMode.COMMANDS,
            "гибрид": NluMode.HYBRID,
            "чат": NluMode.AI,
            "ии": NluMode.AI,
            "к": NluMode.COMMANDS,
            "г": NluMode.HYBRID,
            "ч": NluMode.AI,
        }
        target = mode_map.get(mode.lower(), NluMode.HYBRID)
        self._window._manager.apply(dict(_MODE_FLAGS[target]))
        self.set_mode(target.value)

    def _on_profile_requested(self, name: str) -> None:
        if self._window._profiles is not None:
            for prof in self._window._profiles():
                if prof.name == name:
                    self._window._on_profile_chosen(prof)
                    break

    @staticmethod
    def _normalize_setting(path: str, value: object) -> tuple[str, object]:
        aliases = {
            "voice.audio.gain": "voice.audio_input.gain",
            "voice.audio.vad_threshold": "voice.audio_input.vad_threshold",
            "voice.audio.input_device": "voice.audio_input.device",
            "voice.audio.device": "voice.audio_input.device",
            "voice.audio.noise_suppression": "voice.audio_input.denoise",
            "voice.audio.denoise": "voice.audio_input.denoise",
            "voice.audio_input.input_device": "voice.audio_input.device",
            "voice.audio_input.noise_suppression": "voice.audio_input.denoise",
            "voice.tts.noise_scale": "voice.tts.expressiveness",
            "voice.tts.pause_between_sentences_ms": "voice.tts.sentence_pause",
            "voice.tts.cloud_base_url": "voice.tts.endpoint",
            "voice.tts.cloud_model": "voice.tts.model",
            "voice.stt.engine": "voice.stt.offline_engine",
            "voice.stt.model": "voice.stt.offline_model",
            "voice.stt.cloud_provider": "voice.stt.online_provider",
            "voice.stt.cloud_base_url": "voice.stt.online_endpoint",
            "voice.stt.cloud_model": "voice.stt.online_model",
            "overlay.sphere_rotation_speed": "overlay.rotation_speed",
            "overlay.sphere_pulse_speed": "overlay.pulse_amplitude",
            "overlay.sphere_wave_intensity": "overlay.wave_intensity",
        }
        target_path = aliases.get(path, path)
        norm_val = value

        if target_path == "voice.audio_input.denoise":
            s_val = str(value).lower()
            if s_val in ("disabled", "none", "false", "off"):
                norm_val = "off"
            elif s_val in ("spectral", "rnnoise"):
                norm_val = s_val
        elif target_path == "voice.stt.mode":
            s_val = str(value).lower()
            if s_val == "cloud":
                norm_val = "online"
        elif target_path in ("voice.tts.speed", "voice.tts.pitch"):
            with contextlib.suppress(ValueError, TypeError):
                num = float(value)  # type: ignore[arg-type]
                if num > 2.0:
                    num /= 100.0
                norm_val = max(0.5, min(2.0, round(num, 3)))
        elif target_path == "voice.tts.expressiveness":
            with contextlib.suppress(ValueError, TypeError):
                num = float(value)  # type: ignore[arg-type]
                if num > 1.0:
                    num /= 100.0
                norm_val = max(0.0, min(1.0, round(num, 3)))
        elif target_path == "voice.tts.sentence_pause":
            with contextlib.suppress(ValueError, TypeError):
                num = float(value)  # type: ignore[arg-type]
                if num > 1.0:
                    num /= 1000.0
                norm_val = max(0.0, min(1.0, round(num, 3)))
        elif target_path == "voice.tts.volume":
            with contextlib.suppress(ValueError, TypeError):
                norm_val = max(0, min(100, int(float(str(value)))))
        elif target_path == "voice.audio_input.gain":
            with contextlib.suppress(ValueError, TypeError):
                num = float(value)  # type: ignore[arg-type]
                if num > 10.0:
                    num /= 100.0
                norm_val = max(0.1, min(10.0, round(num, 2)))
        elif target_path == "voice.audio_input.vad_threshold":
            with contextlib.suppress(ValueError, TypeError):
                num = float(value)  # type: ignore[arg-type]
                if num > 1.0:
                    num /= 100.0
                norm_val = max(0.0, min(1.0, round(num, 3)))
        elif target_path in (
            "overlay.rotation_speed",
            "overlay.pulse_amplitude",
            "overlay.wave_intensity",
        ):
            with contextlib.suppress(ValueError, TypeError):
                num = float(value)  # type: ignore[arg-type]
                if num > 3.0:
                    num /= 100.0
                norm_val = max(0.0, min(3.0, round(num, 2)))

        return target_path, norm_val

    def _on_setting_update_requested(self, path: str, value: object) -> None:
        try:
            canonical_path, norm_val = self._normalize_setting(path, value)
            self._window._manager.apply({canonical_path: norm_val})
        except Exception:
            _log.exception("Ошибка обновления настройки %s", path)

    def _on_window_action(self, action: str) -> None:
        if action == "minimize":
            self._window.showMinimized()
        elif action == "maximize":
            self._window.toggle_fullscreen()
        elif action == "close":
            self._window.close()
        elif action == "exit":
            shutdown = getattr(self, "shutdown", None)
            if callable(shutdown):
                shutdown()
            self._window.exit()
            QCoreApplication.quit()
        elif action == "start-drag" and not self._window.isFullScreen():
            self._window._start_system_move()

    def shutdown(self) -> None:
        """Stop WebEngine renderer/page cleanly before quitting so no orphans remain."""
        if getattr(self, "_shutting_down", False):
            return
        self._shutting_down = True
        self._ready = False
        with contextlib.suppress(Exception):
            self._view.stop()
        with contextlib.suppress(Exception):
            self._view.setUrl(QUrl("about:blank"))
        with contextlib.suppress(Exception):
            self._page.deleteLater()
        with contextlib.suppress(Exception):
            self._view.deleteLater()

    # -- Public API called by MainWindow ------------------------------------

    def _current_theme_setting(self) -> str:
        try:
            return str(self._window._manager.settings.general.theme)
        except Exception:
            return "dark_purple"

    @staticmethod
    def _bg_color_for_theme(theme_name: str) -> str:
        return "#08080A" if theme_name == "dark" else "#0B0912"

    def set_theme(self, theme_name: str) -> None:
        from PySide6.QtGui import QColor

        resolved = theme_name
        if theme_name == "system":
            try:
                mode = self._window._theme.theme.mode
                resolved = "dark" if mode == "dark" else "dark_purple"
            except Exception:
                resolved = "dark"
        bg = self._bg_color_for_theme(resolved)
        self._page.setBackgroundColor(QColor(bg))
        self._view.setStyleSheet(f"background: {bg};")
        self._run_js(
            "if (typeof window.applyTheme === 'function') "
            f"window.applyTheme({json.dumps(theme_name)}, false);"
        )

    def set_state(self, state: str) -> None:
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.setState({json.dumps(state)});")

    def set_status(self, text: str) -> None:
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.setStatus({json.dumps(text)});")

    def bind_voice_request(self, request_id: str) -> None:
        self._run_js(f"window.ayrisAPI?.bindVoiceRequest({json.dumps(request_id)});")

    def clear_chat(self) -> None:
        self._run_js("window.ayrisAPI?.clearChatHistory();")

    def add_message(self, kind: str, text: str, request_id: str = "") -> None:
        payload = f"{json.dumps(kind)}, {json.dumps(text)}, {json.dumps(request_id)}"
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.addMessage({payload});")

    def set_mic(self, enabled: bool, mode: str) -> None:
        self._mic_state = (enabled, mode)
        self._run_js(
            f"window.ayrisAPI && window.ayrisAPI.setMic({json.dumps(enabled)}, {json.dumps(mode)});"
        )

    def set_mode(self, mode: str) -> None:
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.setMode({json.dumps(mode)});")

    def set_profile(self, name: str) -> None:
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.setProfile({json.dumps(name)});")

    def set_profiles(self, profiles: list[str]) -> None:
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.setProfiles({json.dumps(profiles)});")

    def set_telemetry(
        self,
        app_cpu: float,
        app_ram_mb: int,
        gpu: int,
        sys_cpu: int = 0,
        sys_ram: int = 0,
        sys_used_gb: float = 0.0,
        sys_total_gb: float = 0.0,
    ) -> None:
        payload = json.dumps(
            {
                "appCpu": app_cpu,
                "appRamMb": app_ram_mb,
                "gpu": gpu,
                "sysCpu": sys_cpu,
                "sysRam": sys_ram,
                "sysUsedGb": sys_used_gb,
                "sysTotalGb": sys_total_gb,
            }
        )
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.setTelemetry({payload});")

    def set_media(
        self,
        title: str,
        artist: str,
        pos_s: float,
        dur_s: float,
        playing: bool,
        has_media: bool,
        cover_url: str = "",
    ) -> None:
        payload = json.dumps(
            {
                "title": title,
                "artist": artist,
                "pos": pos_s,
                "dur": dur_s,
                "playing": playing,
                "hasMedia": has_media,
                "cover_url": cover_url,
            }
        )
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.setMedia({payload});")

    def set_window_paused(self, paused: bool) -> None:
        flag = "true" if paused else "false"
        self._run_js(
            f"if (typeof window._setWindowPaused === 'function') window._setWindowPaused({flag});"
        )

    def set_level(
        self,
        rms: float,
        *,
        gate_db: float | None = None,
        is_speech: bool = False,
        vad_db: float | None = None,
    ) -> None:
        payload = json.dumps([rms, gate_db, is_speech, vad_db])
        self._run_js(f"window.ayrisAPI?.setLevel(...{payload});")

    def on_wake_detected(
        self, phrase: str, confidence: float, detections: int, false_positives: int
    ) -> None:
        payload = f"{json.dumps(phrase)}, {confidence}, {detections}, {false_positives}"
        self._run_js(f"window.ayrisAPI && window.ayrisAPI.onWakeDetected({payload});")
