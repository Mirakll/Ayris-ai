"""Файловые действия: поиск, чтение и безопасные изменения в разрешённых папках.

Любой путь сначала проходит :func:`_resolve_inside` — операция касается только
тех корней, что пользователь сам перечислил в ``[actions.files] allowed_dirs``.
Пустой список означает «доступа нет»: действие честно отказывает, а не идёт по
всему диску. Проверка — разрешающий список, а не запреты, и путь резолвится и
лексически, и по-настоящему (``realpath``), поэтому символической ссылкой из
разрешённой папки нельзя дотянуться наружу.

Чтение (список, поиск, текст, сведения) безвредно и идёт прямо по файловой
системе. Изменения (удалить, переместить, скопировать, создать папку) спрятаны
за швом :class:`FileSystem`, чтобы тест не трогал настоящий диск; удаление и
перемещение помечены ``is_dangerous`` и спрашивают подтверждение, а удаление по
умолчанию отправляет в корзину, а не стирает насовсем.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import stat as stat_flags
import subprocess
import sys
import time
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, Self

from pydantic import Field, model_validator

from ayris.actions.base import Action, ActionCategory, ActionMeta, ActionParams
from ayris.actions.registry import check_action_active, register
from ayris.actions.result import ActionResult
from ayris.core.errors import ActionError, ActionUnavailable
from ayris.utils import winapi
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayris.core.config import FilesActionsConfig

__all__ = [
    "CopyFile",
    "CreateFolder",
    "DeleteFile",
    "ExplorerSelection",
    "FileEntry",
    "FileFacts",
    "FileInfo",
    "FileObservation",
    "FileSystem",
    "FindFiles",
    "ListDir",
    "MoveFile",
    "OpenFolder",
    "OpenTextFile",
    "ReadTextFile",
    "RealFileSystem",
    "RecordingFileSystem",
    "WriteTextFile",
    "get_explorer_selection",
    "get_file_system",
    "observe_file",
    "set_file_system",
]

_log = get_logger(__name__)

#: Encodings tried in order when reading text (Russian Windows is cp1251).
_TEXT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1251")

#: Cap on how many entries a listing or search returns, so a huge tree does not
#: flood the spoken answer or the model's context.
_MAX_ENTRIES: int = 1000
_MAX_SELECTION: int = 8
_SELECTION_TIMEOUT_S = 0.75
_selection_lock = Lock()
_SELECTION_ERRORS: tuple[type[Exception], ...] = (
    *winapi.COM_ERRORS,
    ImportError,
    AttributeError,
    TypeError,
    ValueError,
    RuntimeError,
    ActionError,
)


class FileObservation(ActionParams):
    """Один прочитанный stat; имя не заменяет идентичность файла."""

    path: str = Field(min_length=1, max_length=32_767)
    device: int = Field(ge=0)
    inode: int = Field(gt=0)
    mode: int = Field(ge=0)
    size: int = Field(ge=0)
    mtime_ns: int
    ctime_ns: int


class ExplorerSelection(ActionParams):
    """Снимок выделения одной видимой вкладки; COM-объектов здесь нет."""

    hwnd: int = Field(gt=0)
    pid: int = Field(gt=0)
    view_hwnd: int = Field(gt=0)
    folder: str = Field(min_length=1, max_length=32_767)
    items: tuple[FileObservation, ...] = Field(min_length=1, max_length=_MAX_SELECTION)

    @model_validator(mode="after")
    def distinct_paths(self) -> Self:
        if len({Path(item.path) for item in self.items}) != len(self.items):
            raise ValueError("Выбранные пути должны быть различны")
        return self


def _local_path(raw: str | Path) -> Path:
    """Проверить форму пути и локальный диск до любого stat."""
    path = Path(raw).expanduser()
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("selection requires an absolute local path")
    if sys.platform == "win32":
        if path.drive.startswith("\\\\"):
            raise ValueError("network and device paths are not selection targets")
        drive_type = ctypes.WinDLL("kernel32", use_last_error=True).GetDriveTypeW
        drive_type.argtypes = [ctypes.c_wchar_p]
        drive_type.restype = ctypes.c_uint
        if drive_type(path.anchor) not in {2, 3, 5, 6}:
            raise ValueError("selection is not on a local drive")
    return path


def _allowed_selection_path(raw: str) -> Path:
    """Те же allowed_dirs, с отказом до обхода сетевого корня или ссылки."""
    config = _config()
    if not config.allowed_dirs:
        raise ActionError(
            "no allowed_dirs configured",
            user_message="Доступ к файлам не настроен. Разрешите папку в настройках.",
        )
    path = _local_path(raw)
    roots: list[Path] = []
    for entry in config.allowed_dirs:
        try:
            # Как _allowed_roots: expanduser и относительность от cwd; env и
            # русские алиасы в allowed_dirs не получают новой семантики.
            expanded = Path(entry).expanduser()
            absolute = Path(os.path.abspath(expanded))  # noqa: PTH100 — без realpath/сети
            roots.append(_local_path(absolute))
        except (OSError, ValueError):
            continue
    if not _within(path, roots):
        raise ActionError(
            f"path outside allowed roots: {path}",
            user_message="Эта папка не разрешена в настройках.",
        )
    # Сначала разрешения, затем предки: stat потомка не должен пересечь junction.
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat_flags.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("reparse points are not selection targets")
    return path


def observe_file(path: str) -> FileObservation:
    """Прочитать идентичность разрешённого локального файла без его содержимого."""
    target = _allowed_selection_path(path)
    info = target.stat(follow_symlinks=False)
    if (
        info.st_ino <= 0
        or not (stat_flags.S_ISREG(info.st_mode) or stat_flags.S_ISDIR(info.st_mode))
        or getattr(info, "st_file_attributes", 0) & 0x400
    ):
        raise ValueError("file identity is unavailable")
    return FileObservation(
        path=str(target),
        device=info.st_dev,
        inode=info.st_ino,
        mode=info.st_mode,
        size=info.st_size,
        mtime_ns=info.st_mtime_ns,
        ctime_ns=info.st_ctime_ns,
    )


def _explorer_is_foreground(hwnd: int, pid: int) -> bool:
    return (
        hwnd > 0
        and pid > 0
        and winapi.foreground_window() == hwnd
        and winapi.window_pid(hwnd) == pid
        and winapi.is_window_visible(hwnd)
        and winapi.window_class_name(hwnd) in {"CabinetWClass", "ExploreWClass"}
        and Path(winapi.process_image_name(pid)).name.casefold() == "explorer.exe"
    )


@cache
def _shell_browser_interface() -> Any:
    """Один набор типов: ctypes удерживает классы интерфейсов в pointer cache."""
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

    class ShellView(IUnknown):  # type: ignore[misc]  # comtypes is untyped
        _iid_ = GUID("{000214E3-0000-0000-C000-000000000046}")
        _methods_: ClassVar = [
            COMMETHOD([], HRESULT, "GetWindow", (["out"], ctypes.POINTER(ctypes.c_void_p), "hwnd")),
            COMMETHOD([], HRESULT, "ContextSensitiveHelp", (["in"], ctypes.c_int, "enter")),
        ]

    class ShellBrowser(IUnknown):  # type: ignore[misc]  # comtypes is untyped
        _iid_ = GUID("{000214E2-0000-0000-C000-000000000046}")
        # The uncalled slots preserve the native IShellBrowser vtable layout.
        _methods_ = [
            COMMETHOD([], HRESULT, name)
            for name in (
                "GetWindow",
                "ContextSensitiveHelp",
                "InsertMenusSB",
                "SetMenuSB",
                "RemoveMenusSB",
                "SetStatusTextSB",
                "EnableModelessSB",
                "TranslateAcceleratorSB",
                "BrowseObject",
                "GetViewStateStream",
                "GetControlWindow",
                "SendControlMsg",
            )
        ] + [
            COMMETHOD(
                [],
                HRESULT,
                "QueryActiveShellView",
                (["out"], ctypes.POINTER(ctypes.POINTER(ShellView)), "view"),
            ),
        ]

    return ShellBrowser


def _shell_view_handle(window: Any) -> int:
    """HWND текущего IShellView, а не общий HWND всех вкладок Win11."""
    from comtypes import GUID, IServiceProvider

    service = browser = view = None
    try:
        service = window.QueryInterface(IServiceProvider)
        browser = service.QueryService(
            GUID("{4C96BE40-915C-11CF-99D3-00AA004AE837}"), _shell_browser_interface()
        )
        view = browser.QueryActiveShellView()
        return int(view.GetWindow() or 0)
    finally:
        view = browser = service = None


def _active_explorer_view(view_hwnd: int, hwnd: int, pid: int) -> bool:
    if (
        view_hwnd <= 0
        or not winapi.is_window_visible(view_hwnd)
        or winapi.window_pid(view_hwnd) != pid
    ):
        return False
    if view_hwnd == hwnd:
        # Win11 tabs may share the top HWND. Without a distinct visible view,
        # a unique ShellWindows record does not prove that its tab is active.
        return 0 < winapi.windows_build() < 22000
    ancestor = ctypes.WinDLL("user32", use_last_error=True).GetAncestor
    ancestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    ancestor.restype = ctypes.c_void_p
    return int(ancestor(view_hwnd, 2) or 0) == hwnd  # GA_ROOT


def _selection_paths(
    document: Any, check_active: Callable[[], None]
) -> tuple[str, tuple[str, ...]] | None:
    folder = selected = item = None
    try:
        check_active()
        folder = document.Folder.Self
        if not folder.IsFileSystem:
            return None
        folder_path = str(_allowed_selection_path(str(folder.Path)))
        selected = document.SelectedItems()
        count = int(selected.Count)
        if not 1 <= count <= _MAX_SELECTION:
            return None
        paths: list[str] = []
        for index in range(count):
            check_active()
            item = selected.Item(index)
            if not item.IsFileSystem:
                return None
            path = str(item.Path)
            if not Path(path).is_absolute():
                return None
            paths.append(path)
        if len({Path(path) for path in paths}) != len(paths):
            return None
        return folder_path, tuple(sorted(paths))
    finally:
        item = selected = folder = None


def _read_shell_selection(
    shell: Any, hwnd: int, pid: int, check_active: Callable[[], None]
) -> ExplorerSelection | None:
    windows = window = document = None
    candidates: list[tuple[Any, int]] = []
    try:
        check_active()
        windows = shell.Windows()
        count = int(windows.Count)
        if not 1 <= count <= 256:
            return None
        for index in range(count):
            check_active()
            window = windows.Item(index)
            if int(window.HWND) != hwnd:
                continue
            view_hwnd = _shell_view_handle(window)
            if _active_explorer_view(view_hwnd, hwnd, pid):
                candidates.append((window, view_hwnd))
        # Несколько записей на видимом HWND неоднозначны: не берём первую.
        if len(candidates) != 1:
            return None
        window, view_hwnd = candidates[0]
        document = window.Document
        before = _selection_paths(document, check_active)
        if before is None:
            return None
        folder, paths = before
        observations: list[FileObservation] = []
        for path in paths:
            check_active()
            observations.append(observe_file(path))
        if (
            _selection_paths(document, check_active) != before
            or _shell_view_handle(window) != view_hwnd
            or not _active_explorer_view(view_hwnd, hwnd, pid)
            or not _explorer_is_foreground(hwnd, pid)
        ):
            return None
        check_active()
        return ExplorerSelection(
            hwnd=hwnd, pid=pid, view_hwnd=view_hwnd, folder=folder, items=tuple(observations)
        )
    finally:
        candidates.clear()
        document = window = windows = None


def _capture_explorer_selection(
    hwnd: int, pid: int, check_active: Callable[[], None]
) -> ExplorerSelection | None:
    """Создать, прочитать и освободить COM-объекты в текущем apartment."""
    try:
        check_active()
        if not _explorer_is_foreground(hwnd, pid):
            return None
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
    except _SELECTION_ERRORS as exc:
        _log.debug("Выделение Проводника недоступно: %s", str(exc))
        return None
    shell = None
    try:
        try:
            check_active()
            shell = comtypes.client.CreateObject("Shell.Application", dynamic=True)
            return _read_shell_selection(shell, hwnd, pid, check_active)
        except _SELECTION_ERRORS as exc:
            # Сохранённый LogRecord не должен удерживать traceback с COM-объектами
            # после CoUninitialize. В журнал передаём только текст ошибки.
            _log.debug("Выделение Проводника не прочитано: %s", str(exc))
            return None
    finally:
        shell = None
        comtypes.CoUninitialize()


def get_explorer_selection(hwnd: int, pid: int) -> ExplorerSelection | None:
    """Ограниченное чтение выделения; зависший Shell не копит потоки/запросы."""
    check_action_active()
    lock = _selection_lock
    if not winapi.available() or not lock.acquire(blocking=False):
        return None
    done = Event()
    abandoned = Event()
    deadline = time.monotonic() + _SELECTION_TIMEOUT_S
    results: list[ExplorerSelection | None] = []

    def check_active() -> None:
        check_action_active()
        if abandoned.is_set() or time.monotonic() >= deadline:
            raise TimeoutError("Explorer selection read expired")

    def capture() -> None:
        try:
            results.append(_capture_explorer_selection(hwnd, pid, check_active))
        except Exception as exc:
            # Граница фонового reader: ошибка не должна выглядеть успешным
            # наблюдением или превратиться в необработанное исключение потока.
            _log.debug("Чтение выделения Проводника завершилось ошибкой: %s", str(exc))
        finally:
            lock.release()
            done.set()

    context = copy_context()
    worker = Thread(
        target=context.run, args=(capture,), name="ayris-explorer-selection", daemon=True
    )
    try:
        worker.start()
    except RuntimeError:
        lock.release()
        return None
    try:
        while True:
            check_action_active()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if done.wait(min(0.025, remaining)):
                check_action_active()
                if time.monotonic() >= deadline:
                    return None
                return results[0] if results else None
    finally:
        abandoned.set()


@dataclass(frozen=True, slots=True)
class FileEntry:
    """Одна строка листинга или результата поиска."""

    name: str
    path: str
    is_dir: bool
    size_bytes: int

    def as_data(self) -> dict[str, object]:
        return {
            "name": self.name,
            "path": self.path,
            "is_dir": self.is_dir,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class FileFacts:
    """Сведения об одном файле или папке для :class:`FileInfo`."""

    path: str
    exists: bool
    is_dir: bool
    size_bytes: int
    modified_unix: float

    def as_data(self) -> dict[str, object]:
        return {
            "path": self.path,
            "exists": self.exists,
            "is_dir": self.is_dir,
            "size_bytes": self.size_bytes,
            "modified_unix": self.modified_unix,
        }


def _config() -> FilesActionsConfig:
    """Live ``[actions.files]`` settings; re-read every call (hot-reloadable)."""
    from ayris.core.config import get_settings

    return get_settings().actions.files


def _allowed_roots(config: FilesActionsConfig) -> list[Path]:
    """Configured roots as fully-resolved absolute paths; bad entries dropped."""
    roots: list[Path] = []
    for raw in config.allowed_dirs:
        try:
            roots.append(_normalize_user_path(raw).resolve())
        except (OSError, ValueError):
            continue
    return roots


def _within(path: Path, roots: Sequence[Path]) -> bool:
    """Whether ``path`` is one of the roots or lives under one of them."""
    return any(path == root or path.is_relative_to(root) for root in roots)


def _normalize_user_path(raw: str) -> Path:
    """Expand env vars and well-known folder aliases like Desktop or Рабочий стол."""
    text = os.path.expandvars(str(raw).strip())
    norm = text.replace("\\", "/")
    home = Path.home()
    first, separator, rest = norm.removeprefix("~/").partition("/")
    if first.casefold() in {"desktop", "рабочий стол"}:
        desktop = winapi.desktop_folder()
        target = Path(desktop) if desktop else home / "Desktop"
        return target / rest if separator else target
    aliases = {
        "документы": home / "Documents",
        "documents": home / "Documents",
        "загрузки": home / "Downloads",
        "downloads": home / "Downloads",
        "изображения": home / "Pictures",
        "картинки": home / "Pictures",
        "pictures": home / "Pictures",
        "видео": home / "Videos",
        "videos": home / "Videos",
        "музыка": home / "Music",
        "music": home / "Music",
    }
    norm_lower = norm.lower()
    for alias, target in aliases.items():
        if norm_lower == alias:
            return target
        if norm_lower.startswith(alias + "/"):
            rest = norm[len(alias) + 1 :]
            return target / rest
    return Path(text).expanduser()


def _resolve_inside(raw: str, *, must_exist: bool = False) -> Path:
    """Разрешить путь и убедиться, что он внутри разрешённого корня.

    Пустой ``allowed_dirs`` — доступа нет. Путь проверяется и лексически
    (``abspath``, нормализует ``..`` без перехода по ссылкам), и по-настоящему
    (``realpath``); оба обязаны лежать внутри корня, поэтому ни ``..``, ни
    символическая ссылка не выведут наружу. При ``follow_symlinks=False``
    расхождение этих двух путей — признак перехода по ссылке, и он отклоняется.
    """
    config = _config()
    roots = _allowed_roots(config)
    if not roots:
        raise ActionError(
            "no allowed_dirs configured",
            user_message="Доступ к файлам не настроен. Разрешите папку в настройках.",
        )
    text = str(raw).strip()
    if not text:
        raise ActionError("empty path", user_message="Не указан путь.")
    base = _normalize_user_path(text)
    try:
        lexical = Path(os.path.abspath(base))  # noqa: PTH100 — свернуть .. без перехода по ссылкам
        real = base.resolve()
    except (OSError, ValueError) as exc:
        raise ActionError(f"bad path {text!r}", user_message="Не разобрала путь.") from exc
    if not _within(lexical, roots) or not _within(real, roots):
        raise ActionError(
            f"path outside allowed roots: {lexical}",
            user_message="Эта папка не разрешена в настройках.",
        )
    if not config.follow_symlinks and lexical.is_symlink():
        raise ActionError(
            f"symlink refused: {lexical}",
            user_message="Переход по символической ссылке запрещён настройками.",
        )
    if must_exist and not lexical.exists():
        raise ActionError(f"not found: {lexical}", user_message="Не нашла такой файл или папку.")
    return lexical


def _entry_of(path: Path) -> FileEntry:
    """One listing row; a stat failure degrades to zero size, never raises."""
    try:
        is_dir = path.is_dir()
        size = path.stat().st_size if path.is_file() else 0
    except OSError:
        is_dir = False
        size = 0
    return FileEntry(name=path.name, path=str(path), is_dir=is_dir, size_bytes=size)


def _decode_text(data: bytes) -> str:
    """Decode bytes trying UTF-8 then cp1251; last resort replaces bad bytes."""
    for encoding in _TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _human_size(size: int) -> str:
    """Short Russian size label, e.g. «3.4 МБ»."""
    value = float(size)
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if value < 1024 or unit == "ТБ":
            return f"{int(value)} {unit}" if unit == "Б" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} Б"


class FileSystem(Protocol):
    """ОС в объёме изменяющих файловых операций — без решений, только вызовы."""

    def trash(self, path: str) -> None: ...
    def remove(self, path: str, *, recursive: bool) -> None: ...
    def copy(self, source: str, destination: str) -> None: ...
    def move(self, source: str, destination: str) -> None: ...
    def make_dir(self, path: str) -> None: ...
    def write_text(self, path: str, text: str, *, append: bool = False) -> None: ...
    def create_text(self, path: str, text: str) -> None: ...
    def open_folder(self, path: str) -> None: ...
    def open_text(self, path: str) -> None: ...


class RealFileSystem:
    """Настоящие изменения: ``shutil`` для копирования и корзина через ``send2trash``.

    ``send2trash`` импортируется лениво: на линуксовом джобе CI его может не быть,
    а модуль обязан импортироваться там всё равно — изменяющие тесты подставляют
    :class:`RecordingFileSystem` и настоящего диска не касаются.
    """

    def open_text(self, path: str) -> None:
        from ayris.utils import winapi

        try:
            winapi.shell_execute("notepad.exe", arguments=subprocess.list2cmdline([path]))
        except OSError as exc:
            raise ActionError(
                f"open text failed: {exc}", user_message="Не смогла открыть файл в Блокноте."
            ) from exc

    def open_folder(self, path: str) -> None:
        try:
            winapi.shell_execute(path, verb="open")
        except (OSError, winapi.WinApiError) as exc:
            raise ActionError(
                f"open folder failed: {exc}", user_message="Не смогла открыть папку."
            ) from exc

    def trash(self, path: str) -> None:
        try:
            from send2trash import send2trash
        except ImportError as exc:
            raise ActionUnavailable(
                "send2trash is not installed",
                user_message="Удаление в корзину недоступно: не установлен компонент send2trash.",
            ) from exc
        try:
            send2trash(path)
        except OSError as exc:
            raise ActionError(
                f"send2trash failed: {exc}", user_message="Не смогла отправить в корзину."
            ) from exc

    def remove(self, path: str, *, recursive: bool) -> None:
        target = Path(path)
        try:
            if target.is_dir() and not target.is_symlink():
                if recursive:
                    shutil.rmtree(target)
                else:
                    target.rmdir()
            else:
                target.unlink()
        except OSError as exc:
            raise ActionError(f"remove failed: {exc}", user_message="Не смогла удалить.") from exc

    def copy(self, source: str, destination: str) -> None:
        src = Path(source)
        try:
            if src.is_dir():
                shutil.copytree(src, destination)
            else:
                shutil.copy2(source, destination)
        except OSError as exc:
            raise ActionError(f"copy failed: {exc}", user_message="Не смогла скопировать.") from exc

    def move(self, source: str, destination: str) -> None:
        try:
            shutil.move(source, destination)
        except OSError as exc:
            raise ActionError(f"move failed: {exc}", user_message="Не смогла переместить.") from exc

    def make_dir(self, path: str) -> None:
        try:
            Path(path).mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise ActionError(
                f"mkdir failed: {exc}", user_message="Не смогла создать папку."
            ) from exc

    def write_text(self, path: str, text: str, *, append: bool = False) -> None:
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            with target.open(mode, encoding="utf-8") as handle:
                handle.write(text)
        except OSError as exc:
            raise ActionError(
                f"write failed: {exc}", user_message="Не смогла записать файл."
            ) from exc

    def create_text(self, path: str, text: str) -> None:
        try:
            with Path(path).open("x", encoding="utf-8") as handle:
                handle.write(text)
        except FileExistsError:
            raise
        except OSError as exc:
            raise ActionError(
                f"create file failed: {exc}", user_message="Не смогла создать файл."
            ) from exc


@dataclass(slots=True)
class RecordingFileSystem:
    """Пишет вызов в ``calls`` и ничего не делает — для тестов и dry-run."""

    calls: list[tuple[object, ...]] = field(default_factory=list)

    def open_text(self, path: str) -> None:
        self.calls.append(("open_text", path))

    def open_folder(self, path: str) -> None:
        self.calls.append(("open_folder", path))

    def trash(self, path: str) -> None:
        self.calls.append(("trash", path))

    def remove(self, path: str, *, recursive: bool) -> None:
        self.calls.append(("remove", path, recursive))

    def copy(self, source: str, destination: str) -> None:
        self.calls.append(("copy", source, destination))

    def move(self, source: str, destination: str) -> None:
        self.calls.append(("move", source, destination))

    def make_dir(self, path: str) -> None:
        self.calls.append(("make_dir", path))

    def write_text(self, path: str, text: str, *, append: bool = False) -> None:
        self.calls.append(("write_text", path, text, append))

    def create_text(self, path: str, text: str) -> None:
        self.calls.append(("create_text", path, text))


_backend: FileSystem | None = None
_default: FileSystem = RealFileSystem()


def get_file_system() -> FileSystem:
    """Активный бэкенд изменений; по умолчанию настоящий (как у яркости/браузера)."""
    return _backend if _backend is not None else _default


def set_file_system(backend: FileSystem | None) -> None:
    """Поставить бэкенд (тест ставит запись); ``None`` возвращает настоящий."""
    global _backend
    _backend = backend


@register
class ListDir(Action):
    """Содержимое папки: файлы и вложенные папки."""

    meta: ClassVar = ActionMeta(
        name="ListDir",
        category=ActionCategory.FILES,
        title_ru="Список файлов",
        description_ru="Показать содержимое папки",
    )

    class Params(ActionParams):
        path: str = Field(
            min_length=1,
            max_length=32_767,
            description="Папка, содержимое которой показать",
        )

    def run(self, params: Params) -> ActionResult[tuple[FileEntry, ...]]:
        target = _resolve_inside(params.path, must_exist=True)
        if not target.is_dir():
            return ActionResult.failed("Это не папка.", detail=f"not a directory: {target}")
        try:
            children = sorted(
                target.iterdir(), key=lambda item: (not item.is_dir(), item.name.casefold())
            )
        except OSError as exc:
            raise ActionError(
                f"iterdir failed: {exc}", user_message="Не смогла прочитать папку."
            ) from exc
        entries = tuple(_entry_of(item) for item in children[:_MAX_ENTRIES])
        dirs = sum(1 for entry in entries if entry.is_dir)
        files = len(entries) - dirs
        return ActionResult.done(
            f"В папке {dirs} папок и {files} файлов.",
            value=entries,
            detail=f"listed {len(entries)} entries in {target}",
            data={"path": str(target), "dirs": dirs, "files": files, "count": len(entries)},
        )


@register
class FindFiles(Action):
    """Поиск файлов по маске имени внутри разрешённой папки."""

    meta: ClassVar = ActionMeta(
        name="FindFiles",
        category=ActionCategory.FILES,
        title_ru="Найти файлы",
        description_ru="Поиск по маске имени в папке и подпапках",
        timeout_ms=30_000,
    )

    class Params(ActionParams):
        root: str = Field(min_length=1, max_length=32_767, description="Где искать")
        pattern: str = Field(
            default="*",
            max_length=256,
            title="Маска",
            description="Маска имени, например *.pdf или отчёт*",
        )
        recursive: bool = Field(
            default=True, title="В подпапках", description="Искать и во вложенных папках"
        )
        limit: int = Field(default=100, ge=1, le=_MAX_ENTRIES, title="Сколько максимум")

    def run(self, params: Params) -> ActionResult[tuple[FileEntry, ...]]:
        root = _resolve_inside(params.root, must_exist=True)
        if not root.is_dir():
            return ActionResult.failed("Это не папка.", detail=f"not a directory: {root}")
        globber = root.rglob if params.recursive else root.glob
        try:
            found: list[Path] = []
            for match in globber(params.pattern):
                found.append(match)
                if len(found) >= params.limit:
                    break
        except (OSError, ValueError) as exc:
            raise ActionError(
                f"glob failed: {exc}", user_message="Не смогла выполнить поиск."
            ) from exc
        entries = tuple(_entry_of(item) for item in found)
        if entries:
            message = f"Нашла {len(entries)} совпадений."
        else:
            message = f"Ничего не нашла по маске «{params.pattern}»."
        return ActionResult.done(
            message,
            value=entries,
            detail=f"found {len(entries)} for {params.pattern!r} in {root}",
            data={"root": str(root), "pattern": params.pattern, "count": len(entries)},
        )


@register
class ReadTextFile(Action):
    """Прочитать текстовый файл (с лимитом размера из настроек)."""

    meta: ClassVar = ActionMeta(
        name="ReadTextFile",
        category=ActionCategory.FILES,
        title_ru="Прочитать файл",
        description_ru="Прочитать текст из файла",
    )

    class Params(ActionParams):
        path: str = Field(min_length=1, max_length=32_767, description="Файл для чтения")

    def run(self, params: Params) -> ActionResult[str]:
        target = _resolve_inside(params.path, must_exist=True)
        if not target.is_file():
            return ActionResult.failed("Это не файл.", detail=f"not a file: {target}", value="")
        cap = _config().max_read_bytes
        try:
            with target.open("rb") as handle:
                chunk = handle.read(cap + 1)
        except OSError as exc:
            raise ActionError(
                f"read failed: {exc}", user_message="Не смогла прочитать файл."
            ) from exc
        truncated = len(chunk) > cap
        text = _decode_text(chunk[:cap])
        note = " (прочитала не весь файл — слишком большой)" if truncated else ""
        return ActionResult.done(
            f"Прочитала {target.name}{note}.",
            value=text,
            detail=f"read {min(len(chunk), cap)} bytes from {target}",
            data={"path": str(target), "bytes": min(len(chunk), cap), "truncated": truncated},
        )


@register
class FileInfo(Action):
    """Сведения о файле или папке: размер, дата изменения, тип."""

    meta: ClassVar = ActionMeta(
        name="FileInfo",
        category=ActionCategory.FILES,
        title_ru="Сведения о файле",
        description_ru="Размер, дата изменения и тип файла или папки",
    )

    class Params(ActionParams):
        path: str = Field(min_length=1, max_length=32_767, description="Файл или папка")
        expected_selection: ExplorerSelection | None = Field(
            default=None, description="Проверенное выделение Проводника для локальной команды"
        )

        @model_validator(mode="after")
        def selected_path(self) -> Self:
            if self.expected_selection is not None and self.path not in {
                item.path for item in self.expected_selection.items
            }:
                raise ValueError("Путь должен входить в исходное выделение")
            return self

    def run(self, params: Params) -> ActionResult[FileFacts]:
        check_action_active()
        if params.expected_selection is not None:
            return self._selected(params.path, params.expected_selection)
        target = _resolve_inside(params.path)
        try:
            stat = target.stat()
        except OSError:
            missing = FileFacts(
                path=str(target), exists=False, is_dir=False, size_bytes=0, modified_unix=0.0
            )
            return ActionResult.failed(
                "Такого файла или папки нет.", detail=f"missing: {target}", value=missing
            )
        facts = FileFacts(
            path=str(target),
            exists=True,
            is_dir=target.is_dir(),
            size_bytes=stat.st_size,
            modified_unix=stat.st_mtime,
        )
        return self._reply(facts, verified=False)

    @staticmethod
    def _selected(path: str, expected: ExplorerSelection) -> ActionResult[FileFacts]:
        initial = next(item for item in expected.items if item.path == path)
        try:
            # Живые allowed_dirs и stat проверяются даже с подменённым backend.
            observed = observe_file(path)
        except _SELECTION_ERRORS as exc:
            check_action_active()
            return ActionResult.failed(
                "Выбранный файл недоступен. Выберите его в Проводнике ещё раз.", detail=str(exc)
            )
        check_action_active()
        if observed != initial:
            return ActionResult.failed("Выбранный файл изменился. Выберите его ещё раз.")
        current = get_explorer_selection(expected.hwnd, expected.pid)
        check_action_active()
        if current != expected:
            return ActionResult.failed(
                "Выделение в Проводнике изменилось или недоступно. Выберите файл ещё раз."
            )
        # Сведения взяты из только что перепроверенного снимка, без нового
        # разрешения пути/имени после проверки идентичности.
        facts = FileFacts(
            path=initial.path,
            exists=True,
            is_dir=stat_flags.S_ISDIR(initial.mode),
            size_bytes=initial.size,
            modified_unix=initial.mtime_ns / 1_000_000_000,
        )
        return FileInfo._reply(facts, verified=True)

    @staticmethod
    def _reply(facts: FileFacts, *, verified: bool) -> ActionResult[FileFacts]:
        target = Path(facts.path)
        kind = "папка" if facts.is_dir else "файл"
        size = "" if facts.is_dir else f", {_human_size(facts.size_bytes)}"
        data = facts.as_data()
        if verified:
            data["verified"] = True
        check_action_active()
        return ActionResult.done(
            f"{target.name}: {kind}{size}.",
            value=facts,
            detail=f"stat {target}",
            data=data,
        )


@register
class DeleteFile(Action):
    """Удалить файл или папку — по умолчанию в корзину."""

    meta: ClassVar = ActionMeta(
        name="DeleteFile",
        category=ActionCategory.FILES,
        title_ru="Удалить файл",
        description_ru="Отправить файл или папку в корзину (или удалить насовсем)",
        is_dangerous=True,
        timeout_ms=30_000,
    )

    class Params(ActionParams):
        path: str = Field(
            min_length=1, max_length=32_767, description="Файл или папка для удаления"
        )
        recursive: bool = Field(
            default=False,
            title="Со всем содержимым",
            description="Удалять папку вместе с содержимым",
        )
        permanent: bool = Field(
            default=False,
            title="Насовсем",
            description="Удалить мимо корзины, без возможности восстановить",
        )

    def run(self, params: Params) -> ActionResult[str]:
        target = _resolve_inside(params.path, must_exist=True)
        to_trash = _config().delete_to_trash and not params.permanent
        backend = get_file_system()
        if to_trash:
            backend.trash(str(target))
            return ActionResult.done(
                f"Отправила {target.name} в корзину.",
                value=str(target),
                detail=f"trashed {target}",
                data={"path": str(target), "trash": True},
            )
        backend.remove(str(target), recursive=params.recursive)
        return ActionResult.done(
            f"Удалила {target.name} насовсем.",
            value=str(target),
            detail=f"removed {target}",
            data={"path": str(target), "trash": False},
        )


@register
class MoveFile(Action):
    """Переместить или переименовать файл либо папку."""

    meta: ClassVar = ActionMeta(
        name="MoveFile",
        category=ActionCategory.FILES,
        title_ru="Переместить файл",
        description_ru="Переместить или переименовать файл или папку",
        is_dangerous=True,
        timeout_ms=30_000,
    )

    class Params(ActionParams):
        source: str = Field(min_length=1, max_length=32_767, description="Что перемещаем")
        destination: str = Field(
            min_length=1, max_length=32_767, description="Куда: новый путь или имя"
        )
        overwrite: bool = Field(
            default=False,
            title="Перезаписать",
            description="Заменить файл в месте назначения, если он уже есть",
        )

    def run(self, params: Params) -> ActionResult[str]:
        src = _resolve_inside(params.source, must_exist=True)
        dst = _resolve_inside(params.destination)
        if dst.exists() and not params.overwrite:
            return ActionResult.failed(
                "В месте назначения уже есть такой файл.",
                detail=f"destination exists: {dst}",
                value=str(dst),
            )
        get_file_system().move(str(src), str(dst))
        return ActionResult.done(
            f"Переместила {src.name}.",
            value=str(dst),
            detail=f"moved {src} -> {dst}",
            data={"source": str(src), "destination": str(dst)},
        )


@register
class CopyFile(Action):
    """Скопировать файл или папку."""

    meta: ClassVar = ActionMeta(
        name="CopyFile",
        category=ActionCategory.FILES,
        title_ru="Скопировать файл",
        description_ru="Создать копию файла или папки",
        timeout_ms=30_000,
    )

    class Params(ActionParams):
        source: str = Field(min_length=1, max_length=32_767, description="Что копируем")
        destination: str = Field(min_length=1, max_length=32_767, description="Куда копируем")
        recursive: bool = Field(
            default=False,
            title="Со всем содержимым",
            description="Копировать папку вместе с содержимым",
        )

    def run(self, params: Params) -> ActionResult[str]:
        src = _resolve_inside(params.source, must_exist=True)
        dst = _resolve_inside(params.destination)
        if src.is_dir() and not params.recursive:
            return ActionResult.failed(
                "Это папка — включите «со всем содержимым».",
                detail=f"directory without recursive: {src}",
                value=str(src),
            )
        if dst.exists():
            return ActionResult.failed(
                "В месте назначения уже есть такой файл.",
                detail=f"destination exists: {dst}",
                value=str(dst),
            )
        get_file_system().copy(str(src), str(dst))
        return ActionResult.done(
            f"Скопировала {src.name}.",
            value=str(dst),
            detail=f"copied {src} -> {dst}",
            data={"source": str(src), "destination": str(dst)},
        )


@register
class CreateFolder(Action):
    """Создать папку."""

    meta: ClassVar = ActionMeta(
        name="CreateFolder",
        category=ActionCategory.FILES,
        title_ru="Создать папку",
        description_ru="Создать новую папку",
    )

    class Params(ActionParams):
        path: str = Field(
            min_length=1,
            max_length=32_767,
            description=(
                "Путь новой папки (используй ~/Desktop/имя, ~/Documents/имя или ~/Downloads/имя)"
            ),
        )

    def run(self, params: Params) -> ActionResult[str]:
        target = _resolve_inside(params.path)
        if target.exists():
            return ActionResult.failed(
                "Такая папка уже есть.", detail=f"already exists: {target}", value=str(target)
            )
        get_file_system().make_dir(str(target))
        return ActionResult.done(
            f"Создала папку {target.name}.",
            value=str(target),
            detail=f"mkdir {target}",
            data={"path": str(target)},
        )


@register
class OpenFolder(Action):
    """Открыть существующую папку в Проводнике."""

    meta: ClassVar = ActionMeta(
        name="OpenFolder",
        category=ActionCategory.FILES,
        title_ru="Открыть папку",
        description_ru="Открыть существующую разрешённую папку в Проводнике",
    )

    class Params(ActionParams):
        path: str = Field(
            min_length=1,
            max_length=32_767,
            description="Путь существующей папки (например ~/Desktop/имя)",
        )

    def run(self, params: Params) -> ActionResult[str]:
        target = _resolve_inside(params.path, must_exist=True)
        if not target.is_dir():
            return ActionResult.failed("По этому пути нет папки.")
        check_action_active()
        get_file_system().open_folder(str(target))
        return ActionResult.done(
            f"Открываю папку «{target.name}».", value=str(target), data={"path": str(target)}
        )


@register
class WriteTextFile(Action):
    """Создать или перезаписать текстовый файл."""

    meta: ClassVar = ActionMeta(
        name="WriteTextFile",
        category=ActionCategory.FILES,
        title_ru="Записать файл",
        description_ru="Создать или обновить текстовый файл с указанным содержимым",
    )

    class Params(ActionParams):
        path: str = Field(
            min_length=1,
            max_length=32_767,
            description=(
                "Путь к файлу (используй ~/Desktop/имя, ~/Documents/имя или ~/Downloads/имя)"
            ),
        )
        text: str = Field(description="Текст для записи в файл")
        append: bool = Field(
            default=False,
            description="Дописать в конец файла (True) или перезаписать целиком (False)",
        )
        create_new: bool = Field(
            default=False, description="Создать новый файл, сохранив существующий при совпадении"
        )

        @model_validator(mode="after")
        def _check_mode(self) -> Self:
            if self.append and self.create_new:
                raise ValueError("Выберите дописывание или создание нового файла")
            return self

    def run(self, params: Params) -> ActionResult[str]:
        target = _resolve_inside(params.path)
        check_action_active()
        backend = get_file_system()
        if params.create_new:
            try:
                backend.create_text(str(target), params.text)
            except FileExistsError:
                return ActionResult.failed(
                    f"Файл «{target.name}» уже есть. Его содержимое сохранено."
                )
            verb = "Создала"
        else:
            backend.write_text(str(target), params.text, append=params.append)
            verb = "Дописала в" if params.append else "Записала"
        return ActionResult.done(
            f"{verb} файл {target.name}.",
            value=str(target),
            detail=f"write_text {target} (append={params.append})",
            data={"path": str(target), "chars": len(params.text), "append": params.append},
        )


@register
class OpenTextFile(Action):
    """Открыть сохранённый текстовый файл по точному пути, без ввода в чужое окно."""

    meta: ClassVar = ActionMeta(
        name="OpenTextFile",
        category=ActionCategory.FILES,
        title_ru="Открыть текстовый файл",
        description_ru="Открыть существующий текстовый файл в Блокноте по полному пути",
    )

    class Params(ActionParams):
        path: str = Field(min_length=1, max_length=32_767, description="Путь сохранённого файла")

    def run(self, params: Params) -> ActionResult[str]:
        target = _resolve_inside(params.path, must_exist=True)
        if not target.is_file():
            return ActionResult.failed("Это папка, а не текстовый файл.")
        check_action_active()
        get_file_system().open_text(str(target))
        return ActionResult.done(
            f"Открыла файл {target.name} в Блокноте.",
            value=str(target),
            data={"path": str(target)},
        )
