"""Entry point: ``python -m ayris`` and the ``ayris`` console script.

Startup order matters and is not negotiable:

1. Parse arguments — a bad ``--profile`` must fail before anything touches disk.
2. Set per-monitor DPI awareness — Qt latches this when ``QApplication`` is
   constructed, so it cannot move any later.
3. Set the high-DPI rounding policy, also read at construction time.
4. Create ``QApplication``.
5. Build :class:`~ayris.core.app.AyrisApp` — paths, logging, config, database,
   migrations, profile, event bus, state machine — and start it. This is where
   the single-instance check happens: a second launch fails before any UI exists
   and the first instance is asked to show its window.
6. Install the Qt bridge: the bus wakes the UI thread through a queued signal,
   the UI thread drains the bus. From here on every event handler runs inside
   the Qt event loop.
7. Run the event loop. Shutdown happens in reverse, as one ``with`` block.

PySide6 is imported lazily inside :func:`_run_application` so that ``--version``
and argument errors do not pay for loading Qt.
"""

from __future__ import annotations

import argparse
import multiprocessing
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import FrameType, TracebackType

from ayris import __app_name__, __version__
from ayris.core.app import (
    AlreadyRunningError,
    AppOptions,
    AyrisApp,
    Component,
    LifecycleStage,
    register_main_window,
    register_show_window_message,
    unregister_main_window,
)
from ayris.core.errors import AyrisError
from ayris.core.paths import AppPaths, executable_dir, init_paths
from ayris.utils.dpi import enable_per_monitor_dpi_awareness
from ayris.utils.logger import LOG_LEVELS, get_logger, setup_logging, shutdown_logging

__all__ = ["CliOptions", "build_parser", "main", "parse_args"]

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_STARTUP_ERROR = 2
EXIT_ALREADY_RUNNING = 3

_SIGNAL_POLL_MS = 200

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CliOptions:
    """Validated command line options."""

    minimized: bool
    profile: Path | None
    log_level: str
    portable: bool
    no_console_log: bool
    log_level_from_cli: bool
    aec_self_test: bool = False
    aec_self_test_report: Path | None = None
    obsidian_self_test: Path | None = None


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser. Exposed separately so tests can exercise it."""
    parser = argparse.ArgumentParser(
        prog="ayris",
        description="Ayris — голосовой помощник для Windows 11.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{__app_name__} {__version__}",
    )
    parser.add_argument(
        "--aec-self-test",
        action="store_true",
        help="тихая проверка AEC DLL без GUI, профиля и аудиоустройств",
    )
    parser.add_argument(
        "--aec-self-test-report",
        type=Path,
        metavar="JSON",
        help="сохранить результат --aec-self-test (также для windowed exe)",
    )
    parser.add_argument(
        "--obsidian-self-test",
        type=Path,
        metavar="JSON",
        help="проверить загрузку Obsidian в QtWebEngine и записать результат",
    )
    parser.add_argument(
        "--minimized",
        action="store_true",
        help="запустить свёрнутым, без показа окна настроек",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        metavar="PATH",
        help="путь к папке профиля вместо %%APPDATA%%\\Ayris",
    )
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default="INFO",
        help="уровень подробности логов (по умолчанию берётся из настроек)",
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="хранить профиль рядом с исполняемым файлом",
    )
    parser.add_argument(
        "--no-console-log",
        action="store_true",
        help="не дублировать логи в консоль",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> CliOptions:
    """Parse ``argv`` into typed options.

    Raises:
        SystemExit: argparse rejected the arguments or handled ``--version``.
    """
    parser = build_parser()
    namespace = parser.parse_args(argv)

    profile: Path | None = namespace.profile
    portable = bool(namespace.portable)
    if profile is not None and portable:
        parser.error("--profile и --portable нельзя использовать одновременно")
    if namespace.aec_self_test_report is not None and not namespace.aec_self_test:
        parser.error("--aec-self-test-report требует --aec-self-test")

    # Whether the user actually passed --log-level. When they did not, the
    # setting from config wins once it is loaded; when they did, the command
    # line beats the file for this run only.
    given = list(argv) if argv is not None else sys.argv[1:]
    log_level_from_cli = "--log-level" in given

    return CliOptions(
        minimized=bool(namespace.minimized),
        profile=profile,
        log_level=str(namespace.log_level),
        portable=portable,
        no_console_log=bool(namespace.no_console_log),
        log_level_from_cli=log_level_from_cli,
        aec_self_test=bool(namespace.aec_self_test),
        aec_self_test_report=namespace.aec_self_test_report,
        obsidian_self_test=namespace.obsidian_self_test,
    )


def _install_excepthook() -> None:
    """Route unhandled exceptions into the log instead of a silent crash.

    In the windowed build there is no console, so an uncaught traceback would
    otherwise vanish entirely. :class:`AyrisApp` installs its own, richer hook
    at startup; this one is the safety net for the boot sequence itself.
    """

    def hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        _log.critical("unhandled exception", exc_info=(exc_type, exc_value, exc_tb))

    sys.excepthook = hook


def _bootstrap(options: CliOptions) -> AppPaths:
    """Resolve paths and configure logging before Qt exists."""
    paths = init_paths(portable=options.portable, profile=options.profile)
    setup_logging(options.log_level, console=not options.no_console_log, log_dir=paths.logs_dir)
    _install_excepthook()

    _log.info("%s %s starting", __app_name__, __version__)
    _log.info("python %s on %s", sys.version.split()[0], sys.platform)
    _log.info("profile root: %s", paths.root)
    return paths


def _install_signal_handlers(quit_callback: Callable[[], None]) -> None:
    """Make Ctrl+C and SIGTERM quit the application."""

    def handler(signum: int, _frame: FrameType | None) -> None:
        _log.info("received signal %d, shutting down", signum)
        quit_callback()

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


class _QtBridge:
    """Move queued bus events onto the Qt event loop.

    A worker thread publishes an event; the bus calls :meth:`request_drain`,
    which emits a signal. Qt guarantees a queued connection is delivered on the
    thread that owns the receiver — the UI thread — and the slot drains the bus
    there. The bus itself never imports Qt; only this class touches both.
    """

    def __init__(self, app: AyrisApp) -> None:
        from PySide6.QtCore import QObject, Qt, Signal

        bus = app.bus

        class _Waker(QObject):
            """Owned by the UI thread, so its queued slot runs there."""

            fired = Signal()

            def __init__(self) -> None:
                super().__init__()
                self.fired.connect(self._drain, Qt.ConnectionType.QueuedConnection)

            def _drain(self) -> None:
                delivered = bus.drain()
                # drain() stops at DRAIN_BATCH so a burst cannot freeze the UI;
                # the bus re-arms the wake-up itself when it left events behind.
                if delivered:
                    _log.log(5, "delivered %d event(s) on the UI thread", delivered)

        self._waker = _Waker()
        self._bus = bus
        bus.set_wakeup(self.request_drain)

    def request_drain(self) -> None:
        """Called from any thread; returns immediately."""
        self._waker.fired.emit()

    def disconnect(self) -> None:
        """Stop waking the UI thread. Called before the event loop is gone."""
        self._bus.set_wakeup(None)
        self._waker.fired.disconnect()


def _run_application(options: CliOptions) -> int:
    """Create the Qt application and run the event loop."""
    dpi_result = enable_per_monitor_dpi_awareness()
    _log.info("dpi awareness: %s (per-monitor: %s)", dpi_result.value, dpi_result.is_per_monitor)

    # Imported here so that --version and argument errors do not load Qt.
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QGuiApplication, QIcon
    from PySide6.QtWidgets import QApplication

    from ayris.actions.timers import MissedPolicy, TimerScheduler, set_active_scheduler
    from ayris.core.models import AuditEntry
    from ayris.core.pipeline_app import install_pipeline
    from ayris.core.power_events import install_power_events
    from ayris.core.resilience import install_resilience
    from ayris.core.watchdog import install_watchdog, read_shutdown_reason
    from ayris.core.worker_speech import make_transcribe_once
    from ayris.gui.main_window import MainWindow, ShowWindowNativeEventFilter
    from ayris.gui.overlay import ActiveTimer as OverlayTimer
    from ayris.gui.splash import SplashScreen
    from ayris.gui.tabs.devtools import DevToolsServices, set_active_devtools_services
    from ayris.gui.tabs.voice import VoiceServices, set_active_voice_services
    from ayris.gui.theme import ThemeManager
    from ayris.gui.tray import TrayController
    from ayris.gui.widgets import set_active_worker_control
    from ayris.onboarding import build_services, run_onboarding, should_run_onboarding
    from ayris.workers import install_workers

    # PassThrough keeps fractional scaling (125%, 150%) instead of rounding it,
    # which the overlay needs to stay pixel-aligned. Must precede QApplication.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # Only the program name is handed to Qt; our own flags are already parsed.
    app = QApplication(sys.argv[:1])
    app.setApplicationName(__app_name__)
    app.setApplicationDisplayName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setOrganizationName(__app_name__)
    icon_path = executable_dir() / "resources" / "icons" / "ayris.ico"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    # Closing settings only hides them; the tray or an explicit action owns exit.
    app.setQuitOnLastWindowClosed(False)
    theme = ThemeManager(app)
    theme.set_mode("system")

    # Everything below the window belongs to the lifecycle. Startup binds the
    # event bus to this thread, so a handler that publishes from the UI thread
    # is delivered inline and one published from a worker is queued.
    ayris = AyrisApp(
        AppOptions(
            profile=options.profile,
            portable=options.portable,
            log_level=options.log_level if options.log_level_from_cli else None,
            console_log=False if options.no_console_log else None,
            minimized=options.minimized,
        )
    )
    try:
        ayris.startup()
    except AlreadyRunningError as exc:
        # The running instance was already asked to show its window.
        _log.info("%s", exc.technical)
        sys.stderr.write(f"{exc.user_message}\n")
        return EXIT_ALREADY_RUNNING

    with ayris:
        from ayris.triggers import install_triggers

        # A frameless splash covers the heavy GUI/worker bring-up below. No event
        # loop runs yet (that starts at app.exec), so we pump paint events by hand;
        # it is closed just before the window is shown. Honours the «Общие» toggle.
        splash: SplashScreen | None = None
        if ayris.settings.general.show_splash:
            splash = SplashScreen(theme)
            splash.show()
            app.processEvents()

        dispatcher = install_triggers(ayris)
        bridge = _QtBridge(ayris)

        # Workers come up on their own background thread (start is blocking by
        # design); the supervisor is registered for the resource monitor and the
        # restart buttons in «Общие», and cleared before the GUI tears down so
        # nothing queries a supervisor that is on its way out.
        if splash is not None:
            splash.set_stage("Поднимаем воркеры…")
            app.processEvents()
        worker_manager = install_workers(ayris)
        set_active_worker_control(worker_manager)
        from ayris.audio.tts.app_router import active_tts_router

        tts_router = active_tts_router()
        if tts_router is not None:
            threading.Thread(
                target=lambda r=tts_router: (r.warm(), r.preload()),
                name="ayris-tts-warm",
                daemon=True,
            ).start()
        ayris.add_component(
            Component(
                name="worker_control",
                stage=LifecycleStage.GUI,
                stop=lambda: set_active_worker_control(None),
            )
        )

        # Задача 69: устойчивость и восстановление. Единый слой сообщений об
        # отказах, watchdog главного процесса (heartbeat цикла событий + воркеров)
        # и обработка сна/пробуждения — все утиные и опциональные, поэтому
        # монтируются здесь, где supervisor и QApplication уже подняты. Причина
        # прошлого аварийного завершения, если она была записана watchdog'ом,
        # всплывает в лог один раз при следующем запуске.
        install_resilience(ayris, worker_manager)
        install_watchdog(ayris, worker_manager, qapp=app)
        previous_exit = read_shutdown_reason(ayris.paths)
        if previous_exit is not None:
            _log.warning(
                "прошлый сеанс завершился аварийно (%s): %s",
                previous_exit.get("kind", "watchdog"),
                str(previous_exit.get("reason", "")).strip() or "причина не записана",
            )

        # The «Голос» tab is built by the plain register_tab factory, which cannot
        # carry the live microphone or STT worker its self-tests need, so — like
        # DevTools below — it reads them through a module seam we publish here.
        # Only the recognition self-test is wired: make_transcribe_once records the
        # next spoken phrase off the audio worker and recognises it on the STT
        # worker, returning the text and timing «Записать фразу» shows. The other
        # voice services stay None, so their buttons remain disabled as before.
        set_active_voice_services(
            VoiceServices(transcribe_once=make_transcribe_once(worker_manager, report_engine=True))
        )
        ayris.add_component(
            Component(
                name="voice_services",
                stage=LifecycleStage.GUI,
                stop=lambda: set_active_voice_services(None),
            )
        )

        # The dispatcher (task 18) becomes the text field's destination: a typed
        # command runs the same understanding → IntentMatched path a spoken one
        # does, and the trigger dispatcher executes what matched. Handed the
        # worker supervisor too, so the voice input path — wake word / hotkey →
        # audio worker phrase → STT worker → understanding — is wired to the same
        # pipeline; it degrades softly while the workers are still starting.
        pipeline = install_pipeline(ayris, worker_manager)

        def submit_text(text: str, request_id: str = "") -> None:
            # run_text is synchronous by design (it returns a result); keep it off
            # the UI thread so a slow match or a spoken answer never freezes the
            # window. The dashboard already logged the line; events carry the rest.
            threading.Thread(
                target=pipeline.run_text,
                args=(text,),
                kwargs={"request_id": request_id},
                name="ayris-text-command",
                daemon=True,
            ).start()

        # The DevTools tab reads its live objects through a module seam, so the
        # settings window can keep building it through the plain factory. The REPL
        # namespace is the running application; the audit callback writes every
        # submission to the security journal unconditionally, and is_session_active
        # lets the worker buttons warn before they cut a live session short.
        def audit_repl(source: str) -> None:
            ayris.repositories.audit.add(
                AuditEntry(command_name="devtools.repl", params={"code": source})
            )

        engine = dispatcher._engine
        from typing import cast

        from ayris.actions.registry import ActionRegistry
        from ayris.nlu.llm.tools import RegistryGateway

        pipeline.set_gateway(RegistryGateway(cast(ActionRegistry, engine.registry)))
        set_active_devtools_services(
            DevToolsServices(
                pipeline=pipeline,
                worker_control=worker_manager,
                repl_namespace={
                    "app": ayris,
                    "config": ayris.config,
                    "settings": ayris.settings,
                    "bus": ayris.bus,
                    "repositories": ayris.repositories,
                    "state": ayris.state,
                    "pipeline": pipeline,
                    "dispatcher": dispatcher,
                    "engine": engine,
                    "registry": engine.registry,
                    "workers": worker_manager,
                },
                audit=audit_repl,
                is_session_active=lambda: pipeline.busy,
            )
        )
        ayris.add_component(
            Component(
                name="devtools_services",
                stage=LifecycleStage.GUI,
                stop=lambda: set_active_devtools_services(None),
            )
        )

        timers_cfg = ayris.settings.timers
        scheduler = TimerScheduler(
            ayris.repositories,
            ayris.bus,
            missed_policy=MissedPolicy(timers_cfg.missed_policy),
            missed_grace=timedelta(minutes=timers_cfg.missed_grace_min),
        )
        set_active_scheduler(scheduler)

        # Пробуждение из сна пересчитывает просроченные таймеры через
        # scheduler.resume() и пересоздаёт аудиопоток; на Windows фильтр событий
        # ловит WM_POWERBROADCAST, без Qt/Windows координатор просто доступен коду.
        install_power_events(ayris, worker_manager, timer_scheduler=scheduler, qapp=app)

        class _OverlayTimers:
            """Adapts the scheduler's active list to the dashboard's timer provider."""

            def active_timers(self) -> list[OverlayTimer]:
                return [
                    OverlayTimer(id=t.id, label=t.label, due=t.fire_at, kind=str(t.kind))
                    for t in scheduler.active()
                ]

            def cancel_timer(self, timer_id: int) -> None:
                scheduler.cancel(timer_id)

        window = MainWindow(
            theme=theme,
            manager=ayris.config,
            bus=ayris.bus,
            timer_provider=_OverlayTimers(),
            submit_text=submit_text,
            submit_chat_text=submit_text,
            profiles=ayris.profile_manager.list_all,
            switch_profile=ayris.profile_manager.switch,
            profile_manager=ayris.profile_manager,
            snapshot=ayris.state.snapshot,
        )
        window._pipeline = pipeline
        tray = TrayController(ayris, window, theme, parent=app)
        tray.start()
        scheduler.start()
        native_window_handle = int(window.winId()) if sys.platform == "win32" else 0
        if native_window_handle:
            register_main_window(native_window_handle)
        show_window_filter: ShowWindowNativeEventFilter | None = None
        if sys.platform == "win32":
            message_id = register_show_window_message()
            if message_id:
                show_window_filter = ShowWindowNativeEventFilter(window, message_id)
                app.installNativeEventFilter(show_window_filter)

        # Teardown of Qt objects must run on the owning thread after app.exec().
        ayris.add_component(
            Component(
                name="main_window",
                stage=LifecycleStage.GUI,
                stop=window.exit,
                stop_timeout=0.0,
            )
        )
        ayris.add_component(
            Component(
                name="system_tray",
                stage=LifecycleStage.GUI,
                stop=tray.close,
                stop_timeout=0.0,
            )
        )

        def stop_scheduler() -> None:
            scheduler.stop()
            set_active_scheduler(None)

        ayris.add_component(Component(name="timers", stage=LifecycleStage.GUI, stop=stop_scheduler))

        # The window is built but not yet shown: close the splash, then run the
        # first-run wizard modally over it. The wizard's own nested event loop
        # animates its sphere and level meter; downloads it starts are owned by a
        # coordinator that outlives it, so it never blocks the launch.
        if splash is not None:
            splash.finish()
            splash = None
        if should_run_onboarding(ayris.config):

            def tutorial_command_name(command_id: int) -> str:
                command = ayris.repositories.commands.get(command_id)
                active = ayris.profile_manager.active
                return (
                    command.name if command is not None and command.profile_id == active.id else ""
                )

            try:
                run_onboarding(
                    build_services(
                        theme,
                        ayris.config,
                        ayris.bus,
                        submit_text=submit_text,
                        submit_probe=submit_text,
                        command_name=tutorial_command_name,
                        worker=worker_manager,
                    ),
                    parent=window,
                )
            except Exception:  # сбой мастера не должен блокировать запуск
                _log.exception("мастер первого запуска завершился с ошибкой")

        if options.minimized or ayris.settings.general.start_minimized:
            _log.info("запущено свёрнутым в трей")
        else:
            window.show()

        _install_signal_handlers(app.quit)
        # Python runs signal handlers only between bytecode instructions, and
        # QApplication.exec blocks inside C++. A periodic no-op timer hands
        # control back to the interpreter often enough for Ctrl+C to be noticed.
        signal_timer = QTimer(app)
        signal_timer.timeout.connect(lambda: None)
        signal_timer.start(_SIGNAL_POLL_MS)

        _log.info("entering Qt event loop")
        try:
            exit_code = app.exec()
        finally:
            if show_window_filter is not None:
                app.removeNativeEventFilter(show_window_filter)
            if native_window_handle:
                unregister_main_window(native_window_handle)
            bridge.disconnect()

    _log.info("Qt event loop finished with code %d", exit_code)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Process entry point. Returns the process exit code."""
    multiprocessing.freeze_support()
    options = parse_args(argv)

    if options.obsidian_self_test is not None:
        from ayris.gui.obsidian.view import run_obsidian_self_test

        return EXIT_OK if run_obsidian_self_test(options.obsidian_self_test) else EXIT_FAILURE

    if options.aec_self_test:
        from ayris.audio.aec_self_test import run_self_test, write_report

        try:
            report = run_self_test()
            content = write_report(report, options.aec_self_test_report)
            if sys.stdout is not None:
                sys.stdout.write(content)
            return EXIT_OK if report["ok"] else EXIT_FAILURE
        except OSError as exc:
            if sys.stderr is not None:
                sys.stderr.write(f"AEC self-test: {exc}\n")
            return EXIT_FAILURE

    try:
        paths = _bootstrap(options)
    except AyrisError as exc:
        # Logging may not exist yet, so this one message also goes to stderr.
        sys.stderr.write(f"{exc.user_message}\n")
        return EXIT_STARTUP_ERROR

    try:
        return _run_application(options)
    except KeyboardInterrupt:
        _log.info("interrupted by user")
        return EXIT_OK
    except AyrisError as exc:
        _log.critical("fatal: %s", exc.technical, exc_info=exc)
        sys.stderr.write(f"{exc.user_message}\n")
        return EXIT_FAILURE
    except Exception:
        _log.critical("unexpected fatal error in profile %s", paths.root, exc_info=True)
        return EXIT_FAILURE
    finally:
        shutdown_logging()


if __name__ == "__main__":
    sys.exit(main())
