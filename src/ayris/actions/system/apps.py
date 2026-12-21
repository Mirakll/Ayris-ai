"""Starting and stopping programs.

Two actions: :class:`RunApp` and :class:`CloseApp`. Both take a spoken name —
«хром», «вс код», «диспетчер задач» — and hand it to the index from
:mod:`ayris.actions.system.app_index`, which either answers with one program,
refuses, or asks which of two was meant. None of that logic lives here.

**Three ways to start something, and they are not interchangeable.** A plain
``.exe`` is started with its arguments and working directory. A Start-menu ``.lnk``
must go through ``ShellExecuteW``: the shortcut carries its own target, arguments,
icon and «run as administrator» flag, and re-implementing that by parsing the
binary would get the easy cases right and the interesting ones wrong. A Store
application has no path at all — it is a package plus an application id, and the
only supported way in is ``explorer.exe shell:AppsFolder\\<AUMID>``, which asks the
shell to activate the package the same way a click on the tile does.

**Closing is not killing.** ``CloseApp`` posts ``WM_CLOSE`` to every window the
program owns, which is what clicking the cross does: the editor gets to ask about
unsaved changes, the browser gets to write its session. Only when the caller passed
``force`` — and only after the grace period — does it reach for
``TerminateProcess``, and it says so in the result. A voice assistant that discards
an unsaved document because it heard «закрой ворд» is worse than one that reports
«Word не закрылся сам».
"""

from __future__ import annotations

import time
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, Protocol

import psutil
from pydantic import Field, model_validator

from ayris.actions.base import Action, ActionCategory, ActionMeta, ActionParams
from ayris.actions.registry import check_action_active, register
from ayris.actions.result import ActionResult
from ayris.actions.system.app_index import (
    STORE_PREFIX,
    AppAmbiguous,
    AppCandidate,
    AppNotFound,
    get_app_index,
)
from ayris.actions.system.windows import WindowQuery, WindowRecord, focus_window, get_window_backend
from ayris.core.errors import ActionError, ActionUnavailable
from ayris.utils import winapi
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ayris.actions.system.windows import WindowBackend

__all__ = [
    "AppLauncher",
    "CloseApp",
    "CloseOutcome",
    "LaunchKind",
    "LaunchRequest",
    "OpenSteamLibrary",
    "RunApp",
    "WinApiLauncher",
    "executable_stem",
    "get_launcher",
    "set_launcher",
]

_log = get_logger(__name__)

#: How long ``CloseApp`` waits for a program to close itself, by default.
DEFAULT_CLOSE_TIMEOUT_MS: Final = 5_000

#: The shell binary that activates Store packages. Never a full path: it is
#: resolved through ``App Paths``, and hard-coding ``C:\Windows`` is wrong on a
#: machine whose Windows lives elsewhere.
SHELL_BINARY: Final = "explorer.exe"

#: Pause between polls while waiting for a program to exit.
_POLL_S: Final = 0.05
_LAUNCH_WINDOW_POLLS = 25
_LAUNCH_POLL_S = 0.2
_LAUNCH_SETTLE_S = 0.8
_WINDOW_STABLE_S = 0.35
_SHORTCUT_ERRORS: Final[tuple[type[Exception], ...]] = (
    *winapi.COM_ERRORS,
    ImportError,
    AttributeError,
    ValueError,
)


class LaunchKind(StrEnum):
    """Which of the three launch paths a target needs."""

    EXECUTABLE = "executable"
    SHORTCUT = "shortcut"
    STORE = "store"

    @classmethod
    def of(cls, target: str) -> LaunchKind:
        """Classify a target string the way :class:`RunApp` will launch it."""
        lowered = target.strip().lower()
        if lowered.startswith(STORE_PREFIX.lower()) or lowered.startswith("shell:"):
            return cls.STORE
        if lowered.endswith(".lnk") or lowered.endswith(".url"):
            return cls.SHORTCUT
        return cls.EXECUTABLE


@dataclass(frozen=True, slots=True)
class LaunchRequest:
    """Everything needed to start one program, decided but not yet done.

    A value object rather than four arguments, because it is the whole contract
    between the decision (which program, which path, which arguments) and the
    backend that performs it — which is what lets the tests assert that «открой
    настройки» reaches the shell as ``explorer.exe shell:AppsFolder\\…`` and not as
    a file path.
    """

    target: str
    kind: LaunchKind = LaunchKind.EXECUTABLE
    arguments: str = ""
    working_dir: str = ""
    name: str = ""
    direct_shell: bool = False

    @classmethod
    def for_candidate(
        cls,
        candidate: AppCandidate,
        *,
        arguments: str = "",
        working_dir: str = "",
        direct_shell: bool = False,
    ) -> LaunchRequest:
        """Build a request from a resolved application.

        Arguments given in the command win over the ones the shortcut carried: «открой
        хром с профилем» is a deliberate override, and silently appending both would
        produce a command line neither the user nor the shortcut's author meant.

        Raises:
            AppNotFound: the match has nothing launchable behind it — a dictionary
                entry for a program that is not installed and has no bare
                executable name to fall back on.
        """
        target = candidate.target.strip()
        if not target:
            raise AppNotFound(
                f"application {candidate.app_id!r} has no launch target",
                user_message=f"Знаю «{candidate.name}», но не нашла его на этом компьютере.",
            )
        app = candidate.app
        wd = working_dir.strip() or (app.working_dir if app is not None else "")
        if not wd and target:
            try:
                target_path = Path(target)
                if target_path.is_absolute() and target_path.is_file():
                    wd = str(target_path.parent)
            except OSError:
                pass
        return cls(
            target=target,
            kind=LaunchKind.of(target),
            arguments=arguments.strip() or (app.arguments if app is not None else ""),
            working_dir=wd,
            name=candidate.name,
            direct_shell=direct_shell,
        )

    @property
    def shell_file(self) -> str:
        """What ``ShellExecuteW`` gets as its file: the target, or the shell."""
        return SHELL_BINARY if self.kind is LaunchKind.STORE else self.target

    @property
    def shell_arguments(self) -> str:
        """What ``ShellExecuteW`` gets as its arguments.

        For a Store application the moniker *is* the argument, and anything the
        command added follows it — a packaged app receives extra arguments through
        its activation contract, if it declares one.
        """
        if self.kind is not LaunchKind.STORE:
            return self.arguments
        return f"{self.target} {self.arguments}".strip()

    @property
    def command_ru(self) -> str:
        """The command as one line, for the log and the audit trail."""
        parts = [self.shell_file, self.shell_arguments]
        return " ".join(part for part in parts if part)


@dataclass(frozen=True, slots=True)
class CloseOutcome:
    """What happened while closing a program."""

    windows: int = 0
    closed: bool = False
    killed: tuple[int, ...] = ()
    alive: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether the program is gone, however it went."""
        return not self.alive and (self.closed or bool(self.killed))


class AppLauncher(Protocol):
    """The operating system, as far as starting and stopping programs goes."""

    def launch(self, request: LaunchRequest) -> int:
        """Start a program and return its process id, or ``0`` when unknown."""
        ...

    def close_window(self, hwnd: int) -> bool:
        """Ask one window to close, the way the title-bar cross does."""
        ...

    def running(self, pid: int) -> bool:
        """Whether a process is still alive."""
        ...

    def wait_exit(self, pids: Sequence[int], timeout_ms: int) -> tuple[int, ...]:
        """Wait for processes to exit; return the ones still running."""
        ...

    def terminate(self, pid: int) -> bool:
        """Kill a process. Only ever called with an explicit ``force``."""
        ...


class WinApiLauncher:
    """The real launcher, over :mod:`ayris.utils.winapi`."""

    def launch(self, request: LaunchRequest) -> int:
        """Start a program through the shell.

        Pass desktop targets directly to the shell for its launch result.
        Delegate routine application launches through Explorer.

        Raises:
            ActionError: the shell refused. The Russian text is the user's; the
                Windows message goes to the log.
        """
        try:
            execute = (
                winapi.shell_execute if request.direct_shell else winapi.shell_execute_independent
            )
            return execute(
                request.shell_file,
                arguments=request.shell_arguments,
                directory=request.working_dir,
            )
        except winapi.WinApiError as exc:
            raise ActionError(
                f"failed to launch {request.command_ru!r}: {exc}",
                user_message=f"Не смогла запустить «{request.name or request.target}».",
            ) from exc

    def close_window(self, hwnd: int) -> bool:
        """``WM_CLOSE``, posted rather than sent.

        Posting does not block on a program that is busy or showing a modal
        «сохранить изменения?» dialog — which is exactly the case where a blocking
        send would stall the action until its timeout.
        """
        return winapi.post_close(hwnd)

    def running(self, pid: int) -> bool:
        return winapi.process_running(pid)

    def wait_exit(self, pids: Sequence[int], timeout_ms: int) -> tuple[int, ...]:
        deadline = time.monotonic() + max(0, timeout_ms) / 1000.0
        pending = tuple(dict.fromkeys(pid for pid in pids if pid))
        while pending:
            pending = tuple(pid for pid in pending if winapi.process_running(pid))
            if not pending or time.monotonic() >= deadline:
                break
            time.sleep(_POLL_S)
        return pending

    def terminate(self, pid: int) -> bool:
        try:
            winapi.terminate_process(pid)
        except winapi.WinApiError as exc:
            _log.warning("не удалось завершить процесс %s: %s", pid, exc)
            return False
        return True


_launcher: AppLauncher | None = None


def get_launcher() -> AppLauncher:
    """The launcher in force. Real WinAPI unless a test replaced it.

    Raises:
        ActionUnavailable: this is not Windows and nothing was injected.
    """
    if _launcher is not None:
        return _launcher
    if not winapi.available():
        raise ActionUnavailable(
            "application actions require Windows",
            user_message="Запуск программ работает только в Windows.",
        )
    return WinApiLauncher()


def set_launcher(launcher: AppLauncher | None) -> None:
    """Install a launcher, or restore the real one with ``None``. Test seam."""
    global _launcher
    _launcher = launcher


def app_windows(
    candidate: AppCandidate,
    backend: WindowBackend,
) -> list[WindowRecord]:
    """Windows belonging to a resolved program.

    By process name when there is an executable to compare against, by caption
    otherwise — a Store application runs inside ``ApplicationFrameHost.exe`` along
    with every other Store application, so its process name identifies nothing.
    """
    stem = executable_stem(candidate)
    records = backend.list_windows()
    if stem:
        return [record for record in records if Path(record.process).stem.casefold() == stem]
    query = WindowQuery(title=candidate.name)
    return [record for record in records if query.matches(record)]


def executable_stem(candidate: AppCandidate) -> str:
    """Process name to look for, without ``.exe``, or ``""`` for Store apps.

    Public because a resolved program has to be matched against process names in
    more than one place — windows here, mixer sessions in
    :mod:`ayris.actions.system.audio` — and two copies of this would drift.
    """
    app = candidate.app
    if app is not None:
        if app.is_store:
            return ""
        source = app.executable or (app.target if not app.is_shortcut else "")
        if source:
            return Path(source).stem.casefold()
    entry = candidate.entry
    if entry is not None and not entry.uwp:
        executable = entry.primary_executable
        if executable:
            return Path(executable).stem.casefold()
    return ""


def _owner_is_app(record: WindowRecord, stem: str) -> bool:
    """Окно может принадлежать отдельному процессу интерфейса приложения."""
    try:
        process = psutil.Process(record.pid)
        directory = Path(process.exe()).parent
        # Ограничиваемся процессами из того же дистрибутива. Сам по себе
        # заголовок или запуск программы из другой программы ничего не доказывает.
        for parent in process.parents():
            if Path(parent.name()).stem.casefold() != stem:
                continue
            root = Path(parent.exe()).parent
            return directory.is_relative_to(root)
    except (psutil.Error, OSError):
        pass
    return False


def _shortcut_executable(candidate: AppCandidate) -> Path | None:
    """Read a shortcut's executable without changing how the shell launches it."""
    path = Path(candidate.target)
    if path.suffix.casefold() != ".lnk" or not path.is_file():
        return None
    try:
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        try:
            shell = comtypes.client.CreateObject("WScript.Shell", dynamic=True)
            target = Path(str(shell.CreateShortcut(str(path)).TargetPath))
        finally:
            comtypes.CoUninitialize()
    except _SHORTCUT_ERRORS as exc:
        _log.debug("Не удалось прочитать цель ярлыка: %s", type(exc).__name__)
        return None
    return target if target.is_absolute() and target.suffix.casefold() == ".exe" else None


def _launch_windows(
    candidate: AppCandidate,
    backend: WindowBackend,
    *,
    reuse: bool = False,
    launch_family: set[int] | None = None,
    shortcut_executable: Path | None = None,
) -> list[WindowRecord]:
    stem = executable_stem(candidate)
    title = WindowQuery(title=candidate.name)
    found: list[WindowRecord] = []
    for record in backend.list_windows():
        check_action_active()
        if not record.pid or not record.visible:
            continue
        if launch_family is not None and "splash" in record.class_name.casefold():
            continue
        if (
            launch_family
            and title.matches(record)
            and (record.pid in launch_family or _descends_from(record.pid, launch_family))
        ):
            matches = True
        elif shortcut_executable is not None:
            if record.process_stem != shortcut_executable.stem.casefold():
                continue
            try:
                matches = Path(psutil.Process(record.pid).exe()) == shortcut_executable
            except (psutil.Error, OSError):
                continue
        elif stem:
            matches = record.process_stem == stem or (
                title.matches(record) and _owner_is_app(record, stem)
            )
        elif reuse or launch_family is not None:
            caption = candidate.name.casefold()
            stem_name = "".join(char for char in caption if char.isalnum())
            store_app = bool(
                (candidate.app and candidate.app.is_store)
                or (candidate.entry and candidate.entry.uwp)
            )
            matches = record.title.casefold() == caption and (
                record.process_stem == stem_name
                or (len(stem_name) >= 5 and record.process_stem.startswith(stem_name))
                or (store_app and record.process_stem == "applicationframehost")
            )
        else:
            matches = title.matches(record)
        if not matches:
            continue
        current = backend.describe(record.hwnd)
        if current and (current.hwnd, current.pid) == (record.hwnd, record.pid) and current.visible:
            found.append(current)
    return found


def _descends_from(pid: int, parents: set[int]) -> bool:
    if not parents:
        return False
    try:
        for parent in psutil.Process(pid).parents():
            if parent.pid in parents:
                parents.add(pid)
                return True
    except (psutil.Error, OSError):
        pass
    return False


def _await_launch_window(
    candidate: AppCandidate,
    backend: WindowBackend,
    pid: int,
    wait_ms: int,
    settle_ms: int,
    *,
    reuse: bool = False,
    shortcut_executable: Path | None = None,
) -> tuple[WindowRecord | None, bool]:
    """Wait for a stable visible window, including a child of a launcher."""
    started = time.monotonic()
    earliest = started + settle_ms / 1000
    deadline = max(earliest, started + wait_ms / 1000)
    family = {pid} if pid > 0 and not reuse else set()
    # Remember children while the launcher still exists, so a later hand-off
    # can be recognized even after its parent has exited.
    launcher = None
    if family:
        with suppress(psutil.Error, OSError):
            launcher = psutil.Process(pid)
    previous: tuple[int, int, str, str] | None = None
    stable_since = started
    while True:
        check_action_active()
        if launcher is not None:
            try:
                family.update(child.pid for child in launcher.children(recursive=True))
            except (psutil.Error, OSError):
                launcher = None
        windows = _launch_windows(
            candidate,
            backend,
            reuse=reuse,
            launch_family=family,
            shortcut_executable=shortcut_executable,
        )
        related = [record for record in windows if record.pid in family and record.pid != pid]
        observed = _select_launch_window(related or windows, backend, pid)
        ambiguous = bool(windows) and observed is None
        now = time.monotonic()
        if observed is not None:
            identity = (observed.hwnd, observed.pid, observed.class_name, observed.title)
            if identity != previous:
                previous, stable_since = identity, now
            if now >= earliest and now - stable_since >= _WINDOW_STABLE_S:
                return observed, False
        else:
            previous = None
        if now >= deadline:
            return None, ambiguous
        time.sleep(min(0.1, deadline - now))


def _select_launch_window(
    windows: list[WindowRecord], backend: WindowBackend, pid: int
) -> WindowRecord | None:
    if len(windows) == 1:
        return windows[0]
    direct = [record for record in windows if record.pid == pid]
    if len(direct) == 1:
        return direct[0]
    foreground = backend.foreground()
    return next((record for record in windows if record.hwnd == foreground), None)


@register
class RunApp(Action):
    """Start a program by the name a person would say."""

    meta: ClassVar = ActionMeta(
        name="RunApp",
        category=ActionCategory.APPS,
        title_ru="Запустить программу",
        description_ru="Найти программу по названию и запустить её",
        timeout_ms=15_000,
    )

    class Params(ActionParams):
        app: str = Field(
            min_length=1,
            max_length=120,
            description="Название программы, например «хром» или «вс код»",
        )
        desktop_only: bool = Field(
            default=False,
            description="Искать программу только на рабочем столе",
        )
        arguments: str = Field(
            default="",
            max_length=1_000,
            description="Аргументы командной строки",
        )
        working_dir: str = Field(
            default="",
            max_length=500,
            description="Рабочая папка",
        )
        expected_app_id: str = Field(
            default="", max_length=500, description="Идентификатор выбранного приложения"
        )
        expected_target: str = Field(
            default="", max_length=2_000, description="Проверенный адрес запуска приложения"
        )
        reuse_existing: bool = Field(
            default=False, description="Выбрать уже открытое окно вместо нового запуска"
        )
        window_wait_ms: int = Field(
            default=0, ge=0, le=10_000, description="Предел ожидания окна для следующих действий"
        )
        settle_ms: int = Field(
            default=0, ge=0, le=10_000, description="Явно заданная пауза перед действиями в окне"
        )

        @model_validator(mode="after")
        def _expected_identity(self) -> RunApp.Params:
            if bool(self.expected_app_id) != bool(self.expected_target):
                raise ValueError("expected_app_id и expected_target должны быть указаны вместе")
            return self

    def run(self, params: Params) -> ActionResult[int]:
        check_action_active()
        require_window = bool(params.window_wait_ms or params.settle_ms)
        index = get_app_index()
        try:
            candidate = (
                index.resolve_desktop(params.app)
                if params.desktop_only
                else index.resolve(params.app)
            )
        except AppNotFound:
            if not params.desktop_only:
                raise
            return ActionResult.failed(f"На рабочем столе не нашла «{params.app}».")
        except AppAmbiguous as exc:
            if not params.desktop_only and not require_window:
                raise
            return ActionResult.failed(exc.user_message, data={"reason": "app_ambiguous"})
        request = LaunchRequest.for_candidate(
            candidate,
            arguments=params.arguments,
            working_dir=params.working_dir,
            direct_shell=params.desktop_only or require_window,
        )
        if params.expected_app_id and (
            candidate.app_id != params.expected_app_id or request.target != params.expected_target
        ):
            return ActionResult.failed(
                "Выбранное приложение изменилось. Назовите его ещё раз.",
                data={"verified": False},
            )
        backend: WindowBackend | None = None
        try:
            backend = get_window_backend()
        except ActionUnavailable as exc:
            _log.debug("RunApp window observation unavailable: %s", exc)
        shortcut = (
            _shortcut_executable(candidate)
            if backend is not None and require_window and not executable_stem(candidate)
            else None
        )
        if (
            backend is not None
            and params.reuse_existing
            and (not params.desktop_only or require_window)
            and not request.arguments
            and not params.working_dir.strip()
        ):
            windows = _launch_windows(candidate, backend, reuse=True, shortcut_executable=shortcut)
            existing = _select_launch_window(windows, backend, 0)
            if windows and existing is None:
                return ActionResult.failed(
                    f"У «{candidate.name}» открыто несколько окон.",
                    data={
                        "app_id": candidate.app_id,
                        "name": candidate.name,
                        "reason": "window_ambiguous",
                    },
                )
            if existing is not None:
                if params.settle_ms:
                    existing, ambiguous = _await_launch_window(
                        candidate,
                        backend,
                        0,
                        params.window_wait_ms,
                        params.settle_ms,
                        reuse=True,
                        shortcut_executable=shortcut,
                    )
                    if existing is None:
                        return ActionResult.failed(
                            f"Окно «{candidate.name}» ещё не готово.",
                            data={
                                "reason": "window_ambiguous" if ambiguous else "window_not_ready"
                            },
                        )
                existing_data = {
                    "app_id": candidate.app_id,
                    "name": candidate.name,
                    "verified": True,
                    "window": existing.as_dict(),
                    "hwnd": existing.hwnd,
                    "pid": existing.pid,
                    "title": existing.title,
                    "process": existing.process,
                }
                if focus_window(existing, backend=backend).ok:
                    return ActionResult.done(
                        f"Открыла окно «{candidate.name}».",
                        value=existing.pid,
                        data=existing_data,
                    )
                return ActionResult.failed(
                    f"Нашла окно «{candidate.name}», но Windows не дала выбрать его.",
                    value=existing.pid,
                    data={**existing_data, "reason": "window_not_ready"},
                )

        launcher = get_launcher()
        check_action_active()
        pid = launcher.launch(request)
        check_action_active()
        launches = index.note_launch(candidate.app_id)
        _log.info("запуск «%s»: %s (pid %s)", candidate.name, request.command_ru, pid)

        observed: WindowRecord | None = None
        windows_seen = False
        ambiguous = False
        focus_ok = True
        if backend is not None:
            try:
                if require_window:
                    observed, ambiguous = _await_launch_window(
                        candidate,
                        backend,
                        pid,
                        params.window_wait_ms,
                        params.settle_ms,
                        shortcut_executable=shortcut,
                    )
                    windows_seen = observed is not None
                    if observed is not None and _launcher is None:
                        focus_ok = focus_window(observed, backend=backend).ok
                for attempt in range(0 if require_window else _LAUNCH_WINDOW_POLLS):
                    check_action_active()
                    wins = _launch_windows(candidate, backend)
                    if wins:
                        windows_seen = True
                        observed = _select_launch_window(wins, backend, pid)
                        if observed is not None and _launcher is None:
                            if not params.reuse_existing:
                                time.sleep(_LAUNCH_SETTLE_S)
                            check_action_active()
                            try:
                                focus_ok = focus_window(observed, backend=backend).ok
                            except ActionError:
                                raise
                            except Exception:
                                pass
                        if observed is not None:
                            current = backend.describe(observed.hwnd)
                            if (
                                current is None
                                or (current.hwnd, current.pid) != (observed.hwnd, observed.pid)
                                or not current.visible
                            ):
                                observed = None
                                windows_seen = False
                            else:
                                observed = current
                        if windows_seen:
                            break
                    if attempt + 1 < _LAUNCH_WINDOW_POLLS:
                        time.sleep(_LAUNCH_POLL_S)
            except ActionError:
                raise
            except Exception as exc:
                _log.debug("RunApp window wait encountered: %s", exc)
        check_action_active()
        process_seen = False
        if (
            not require_window
            and not windows_seen
            and request.kind is LaunchKind.EXECUTABLE
            and pid > 0
        ):
            try:
                process_seen = launcher.running(pid)
            except Exception as exc:
                _log.debug("RunApp process verification encountered: %s", exc)
        check_action_active()
        data: dict[str, Any] = {
            "app_id": candidate.app_id,
            "name": candidate.name,
            "target": request.target,
            "kind": str(request.kind),
            "pid": pid,
            "confidence": round(candidate.confidence, 3),
            "launches": launches,
            "verified": windows_seen or process_seen,
            "launch_requested": True,
        }
        if observed is not None:
            data.update(
                window=observed.as_dict(),
                hwnd=observed.hwnd,
                pid=observed.pid,
                title=observed.title,
                process=observed.process,
                launch_pid=pid,
            )
            if not focus_ok:
                data["reason"] = "window_not_ready"
                return ActionResult.failed(
                    f"Открыла «{candidate.name}», но Windows не дала выбрать его окно.",
                    value=pid,
                    data=data,
                )
        if not windows_seen and not process_seen:
            if require_window:
                data["reason"] = "window_ambiguous" if ambiguous else "window_not_ready"
                return ActionResult.failed(
                    (
                        f"Не удалось выбрать одно окно «{candidate.name}»."
                        if ambiguous
                        else f"Окно «{candidate.name}» ещё не готово."
                    ),
                    value=pid,
                    data=data,
                )
            data["reason"] = "launch_pending"
            if params.desktop_only:
                return ActionResult.done(
                    f"Отправила Windows команду открыть «{candidate.name}».", value=pid, data=data
                )
            return ActionResult.failed(
                f"Отправила запрос на запуск «{candidate.name}», "
                "но не смогла подтвердить открытие.",
                value=pid,
                data=data,
            )
        return ActionResult.done(
            f"Открываю «{candidate.name}».",
            value=pid,
            detail=f"launched {request.command_ru} as pid {pid}",
            data=data,
        )


@register
class OpenSteamLibrary(Action):
    """Передать Steam запрос на открытие библиотеки через протокол клиента."""

    meta: ClassVar = ActionMeta(
        name="OpenSteamLibrary",
        category=ActionCategory.APPS,
        title_ru="Открыть библиотеку Steam",
        description_ru="Открыть раздел библиотеки в клиенте Steam",
        timeout_ms=5_000,
    )

    def run(self, _params: Any) -> ActionResult[str]:
        uri = "steam://open/library"
        check_action_active()
        try:
            winapi.shell_execute(uri)
        except winapi.WinApiError as exc:
            return ActionResult.failed("Не смогла открыть библиотеку Steam.", detail=str(exc))
        return ActionResult.done("Отправила Steam команду открыть библиотеку.", value=uri)


@register
class CloseApp(Action):
    """Close a program politely, and kill it only when told to.

    Marked dangerous because of the ``force`` path: an unsaved document is a real
    loss, and the confirmation layer from section 14 exists for exactly this.
    """

    meta: ClassVar = ActionMeta(
        name="CloseApp",
        category=ActionCategory.APPS,
        title_ru="Закрыть программу",
        description_ru="Закрыть окна программы, при необходимости завершить процесс",
        is_dangerous=True,
        timeout_ms=35_000,
    )

    class Params(ActionParams):
        app: str = Field(
            min_length=1,
            max_length=120,
            description="Название программы",
        )
        force: bool = Field(
            default=False,
            title="Принудительно",
            description="Завершить процесс, если окна не закрылись сами",
        )
        timeout_ms: int = Field(
            default=DEFAULT_CLOSE_TIMEOUT_MS,
            ge=200,
            le=30_000,
            description="Сколько ждать закрытия",
            json_schema_extra={"unit_ru": "мс"},
        )

    def run(self, params: Params) -> ActionResult[CloseOutcome]:
        index = get_app_index()
        candidate = index.resolve(params.app)
        backend = get_window_backend()
        launcher = get_launcher()

        records = app_windows(candidate, backend)
        if not records:
            return ActionResult.failed(
                f"«{candidate.name}» и так не запущен.",
                detail=f"no windows for {candidate.app_id}",
                value=CloseOutcome(),
                data={"app_id": candidate.app_id, "name": candidate.name},
            )

        for record in records:
            check_action_active()
            launcher.close_window(record.hwnd)
        # Chromium/Steam can retain a background process after their windows close.
        # Wait for the original windows, not those long-lived processes.
        deadline = time.monotonic() + params.timeout_ms / 1000
        remaining = records
        while True:
            check_action_active()
            remaining = [
                record
                for record in remaining
                if (current := backend.describe(record.hwnd)) is not None
                and current.pid == record.pid
                and current.visible
            ]
            if not remaining or time.monotonic() >= deadline:
                break
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        alive = tuple(dict.fromkeys(record.pid for record in remaining if record.pid))

        killed: tuple[int, ...] = ()
        if alive and params.force:
            terminated: list[int] = []
            for pid in alive:
                check_action_active()
                if launcher.terminate(pid):
                    terminated.append(pid)
            killed = tuple(terminated)
            alive = tuple(pid for pid in alive if pid not in killed)

        # An unidentifiable window cannot be terminated by PID. Keep that
        # unresolved window in the failure outcome even if other kills worked.
        alive = alive + ((0,) if any(record.pid == 0 for record in remaining) else ())
        outcome = CloseOutcome(
            windows=len(records),
            closed=not remaining and not killed,
            killed=killed,
            alive=alive,
        )
        return self._result(candidate.name, candidate.app_id, outcome)

    def _result(
        self,
        name: str,
        app_id: str,
        outcome: CloseOutcome,
    ) -> ActionResult[CloseOutcome]:
        """Turn the outcome into a phrase that matches what actually happened."""
        data = {
            "app_id": app_id,
            "name": name,
            "windows": outcome.windows,
            "killed": list(outcome.killed),
            "alive": list(outcome.alive),
        }
        if outcome.closed:
            return ActionResult.done(f"Закрыла «{name}».", value=outcome, data=data)
        if outcome.killed and not outcome.alive:
            return ActionResult.done(
                f"«{name}» не закрылся сам, завершила процесс.",
                value=outcome,
                detail=f"terminated pids {outcome.killed}",
                data=data,
            )
        return ActionResult.failed(
            f"«{name}» не закрывается — возможно, спрашивает про несохранённое.",
            detail=f"pids still alive: {outcome.alive}",
            value=outcome,
            data=data,
        )
