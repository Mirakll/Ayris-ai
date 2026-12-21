"""Файловые действия: песочница по разрешённым папкам, корзина, подтверждение.

Как и у питания (``test_power.py``), всё, что меняет диск, идёт через шов
:class:`~ayris.actions.system.files.FileSystem`, а в тестах стоит
:class:`RecordingFileSystem` — он пишет вызов в ``calls`` вместо того, чтобы его
делать. Поэтому ни один обычный тест не трогает настоящий диск; единственное
исключение — windows-only ``TestRealDelete`` под ``tmp_path``. Чтение безвредно
и идёт прямо по ``tmp_path``.
"""

from __future__ import annotations

import logging
import sys
import weakref
from pathlib import Path
from threading import Event, Lock, get_ident
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from ayris.actions.registry import ActionRegistry
from ayris.actions.system import files
from ayris.actions.system.files import (
    CopyFile,
    CreateFolder,
    DeleteFile,
    FileInfo,
    FindFiles,
    ListDir,
    MoveFile,
    OpenTextFile,
    ReadTextFile,
    WriteTextFile,
)
from ayris.core.errors import ActionError, ActionNotConfirmed, ActionTimeout

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from os import stat_result

pytestmark = pytest.mark.unit


def _selection(*paths: Path) -> files.ExplorerSelection:
    return files.ExplorerSelection(
        hwnd=100,
        pid=200,
        view_hwnd=101,
        folder=str(paths[0].parent),
        items=tuple(files.observe_file(str(path)) for path in sorted(paths)),
    )


@pytest.fixture
def selected(root: Path, monkeypatch: pytest.MonkeyPatch) -> files.ExplorerSelection:
    first, second = root / "первая.txt", root / "вторая.txt"
    first.write_text("12345", encoding="utf-8")
    second.write_text("abcdefgh", encoding="utf-8")
    selection = _selection(first, second)
    monkeypatch.setattr(files, "get_explorer_selection", lambda _hwnd, _pid: selection)
    return selection


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``tmp_path`` as the one allowed root; ``_config`` patched to point at it."""
    from ayris.core.config import FilesActionsConfig

    monkeypatch.setattr(files, "_config", lambda: FilesActionsConfig(allowed_dirs=[str(tmp_path)]))
    return tmp_path


@pytest.fixture(autouse=True)
def recorder() -> Iterator[files.RecordingFileSystem]:
    """Recording backend installed for every test; no real mutation can happen."""
    rec = files.RecordingFileSystem()
    files.set_file_system(rec)
    try:
        yield rec
    finally:
        files.set_file_system(None)


class TestSandbox:
    def test_no_allowed_dirs_denies(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from ayris.core.config import FilesActionsConfig

        monkeypatch.setattr(files, "_config", lambda: FilesActionsConfig(allowed_dirs=[]))
        with pytest.raises(ActionError) as info:
            files._resolve_inside(str(tmp_path / "a.txt"))
        assert "не настроен" in info.value.user_message.casefold()

    def test_inside_is_accepted(self, root: Path) -> None:
        resolved = files._resolve_inside(str(root / "note.txt"))
        assert resolved == root / "note.txt"

    def test_outside_is_rejected(self, root: Path) -> None:
        with pytest.raises(ActionError):
            files._resolve_inside(str(root.parent / "secret.txt"))

    def test_traversal_is_rejected(self, root: Path) -> None:
        with pytest.raises(ActionError):
            files._resolve_inside(str(root / ".." / "secret.txt"))


class TestMetadata:
    def test_delete_and_move_are_dangerous(self) -> None:
        assert DeleteFile.meta.is_dangerous is True
        assert MoveFile.meta.is_dangerous is True

    def test_reads_and_benign_writes_are_not_dangerous(self) -> None:
        assert ListDir.meta.is_dangerous is False
        assert CopyFile.meta.is_dangerous is False
        assert CreateFolder.meta.is_dangerous is False

    def test_category_is_files(self) -> None:
        from ayris.actions.base import ActionCategory

        assert DeleteFile.meta.category is ActionCategory.FILES


class TestReads:
    def test_list_dir_counts_files_and_folders(self, root: Path) -> None:
        (root / "a.txt").write_text("x", encoding="utf-8")
        (root / "b.txt").write_text("y", encoding="utf-8")
        (root / "sub").mkdir()
        result = ListDir().run(ListDir.Params(path=str(root)))
        assert result.ok
        assert result.value is not None
        assert len(result.value) == 3
        assert result.data["dirs"] == 1
        assert result.data["files"] == 2

    def test_find_files_by_pattern(self, root: Path) -> None:
        (root / "report.pdf").write_text("x", encoding="utf-8")
        (root / "notes.txt").write_text("y", encoding="utf-8")
        (root / "deep").mkdir()
        (root / "deep" / "old.pdf").write_text("z", encoding="utf-8")
        result = FindFiles().run(FindFiles.Params(root=str(root), pattern="*.pdf"))
        assert result.ok
        assert result.data["count"] == 2

    def test_read_text_file(self, root: Path) -> None:
        target = root / "hello.txt"
        target.write_text("привет мир", encoding="utf-8")
        result = ReadTextFile().run(ReadTextFile.Params(path=str(target)))
        assert result.ok
        assert result.value == "привет мир"
        assert result.data["truncated"] is False

    def test_read_text_file_truncates_at_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ayris.core.config import FilesActionsConfig

        monkeypatch.setattr(
            files,
            "_config",
            lambda: FilesActionsConfig(allowed_dirs=[str(tmp_path)], max_read_bytes=1024),
        )
        target = tmp_path / "big.txt"
        target.write_text("a" * 4096, encoding="utf-8")
        result = ReadTextFile().run(ReadTextFile.Params(path=str(target)))
        assert result.ok
        assert result.data["truncated"] is True
        assert len(result.value or "") == 1024

    def test_file_info_missing(self, root: Path) -> None:
        result = FileInfo().run(FileInfo.Params(path=str(root / "nope.txt")))
        assert not result.ok
        assert result.value is not None
        assert result.value.exists is False


class TestSelectedFileInfo:
    def test_registry_reads_exact_selected_file_without_mutation(
        self, selected: files.ExplorerSelection, recorder: files.RecordingFileSystem
    ) -> None:
        item = selected.items[1]
        before = [Path(entry.path).read_bytes() for entry in selected.items]
        registry = ActionRegistry(audit_enabled=lambda: False)
        registry.add(FileInfo)
        try:
            result = registry.execute(
                "FileInfo",
                {"path": item.path, "expected_selection": selected.model_dump(mode="json")},
            )
        finally:
            registry.shutdown()
        assert result.ok and result.data["verified"] is True
        assert result.value is not None and result.value.path == item.path
        assert result.data["size_bytes"] == item.size
        assert Path(item.path).name in result.message_ru and "файл" in result.message_ru
        assert str(item.size) in result.message_ru
        assert recorder.calls == []
        assert [Path(entry.path).read_bytes() for entry in selected.items] == before

    def test_guardless_file_info_keeps_ordinary_result(self, root: Path) -> None:
        path = root / "note.txt"
        path.write_text("text", encoding="utf-8")
        result = FileInfo().run(FileInfo.Params(path=str(path)))
        assert result.ok and result.data["size_bytes"] == 4
        assert "verified" not in result.data

    def test_folder_information_is_not_reported_as_file_size(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = root / "каталог"
        directory.mkdir()
        selection = _selection(directory)
        monkeypatch.setattr(files, "get_explorer_selection", lambda _hwnd, _pid: selection)
        result = FileInfo().run(FileInfo.Params(path=str(directory), expected_selection=selection))
        assert result.ok and result.data["verified"] is True
        assert result.data["is_dir"] is True
        assert result.message_ru == "каталог: папка."

    @pytest.mark.parametrize("change", ["selection", "hwnd", "pid", "view", "folder", "gone"])
    def test_changed_explorer_snapshot_never_verifies(
        self,
        selected: files.ExplorerSelection,
        monkeypatch: pytest.MonkeyPatch,
        change: str,
    ) -> None:
        updates = {
            "selection": {"items": selected.items[:1]},
            "hwnd": {"hwnd": 900},
            "pid": {"pid": 901},
            "view": {"view_hwnd": 902},
            "folder": {"folder": str(Path(selected.folder).parent)},
        }
        current = None if change == "gone" else selected.model_copy(update=updates[change])
        monkeypatch.setattr(files, "get_explorer_selection", lambda _hwnd, _pid: current)
        result = FileInfo().run(
            FileInfo.Params(path=selected.items[-1].path, expected_selection=selected)
        )
        assert not result.ok and result.data.get("verified") is not True
        assert result.value is None

    @pytest.mark.parametrize("change", ["delete", "replace", "edit"])
    def test_file_identity_is_checked_even_when_backend_returns_old_selection(
        self, selected: files.ExplorerSelection, change: str
    ) -> None:
        path = Path(selected.items[0].path)
        if change == "delete":
            path.unlink()
        elif change == "replace":
            path.rename(path.with_suffix(".old"))
            path.write_bytes(b"x" * selected.items[0].size)
        else:
            path.write_text("new longer contents", encoding="utf-8")
        result = FileInfo().run(FileInfo.Params(path=str(path), expected_selection=selected))
        assert not result.ok and result.data.get("verified") is not True
        assert result.value is None

    @pytest.mark.parametrize("permission", ["empty", "other"])
    def test_current_allowed_dirs_cannot_be_bypassed_by_a_snapshot(
        self,
        selected: files.ExplorerSelection,
        monkeypatch: pytest.MonkeyPatch,
        permission: str,
    ) -> None:
        from ayris.core.config import FilesActionsConfig

        allowed = [] if permission == "empty" else [str(Path(selected.folder) / "other")]
        monkeypatch.setattr(files, "_config", lambda: FilesActionsConfig(allowed_dirs=allowed))
        result = FileInfo().run(
            FileInfo.Params(path=selected.items[0].path, expected_selection=selected)
        )
        assert not result.ok and not result.data.get("verified")

    def test_guard_requires_selected_exact_path(self, selected: files.ExplorerSelection) -> None:
        with pytest.raises(ValidationError, match="исходное выделение"):
            FileInfo.Params(
                path=str(Path(selected.folder) / "other.txt"), expected_selection=selected
            )

    @pytest.mark.parametrize("invalid", ["empty", "too_many", "duplicate", "zero_inode"])
    def test_invalid_selection_fails_param_validation(
        self, selected: files.ExplorerSelection, invalid: str
    ) -> None:
        data = selected.model_dump(mode="json")
        if invalid == "empty":
            data["items"] = []
        elif invalid == "too_many":
            data["items"] *= 5
        elif invalid == "duplicate":
            data["items"] = [data["items"][0], data["items"][0]]
        else:
            data["items"][0]["inode"] = 0
        with pytest.raises(ValidationError):
            FileInfo.Params(path=selected.items[0].path, expected_selection=data)

    @pytest.mark.parametrize("stage", ["stat", "selection", "reply"])
    def test_registry_cancellation_after_observation_prevents_verified_result(
        self,
        selected: files.ExplorerSelection,
        monkeypatch: pytest.MonkeyPatch,
        recorder: files.RecordingFileSystem,
        stage: str,
    ) -> None:
        cancelled = [False]
        observe = files.observe_file
        human_size = files._human_size

        def stat_then_cancel(path: str) -> files.FileObservation:
            value = observe(path)
            cancelled[0] = True
            return value

        def selection_then_cancel(_hwnd: int, _pid: int) -> files.ExplorerSelection:
            cancelled[0] = True
            return selected

        def reply_then_cancel(size: int) -> str:
            cancelled[0] = True
            return human_size(size)

        if stage == "stat":
            monkeypatch.setattr(files, "observe_file", stat_then_cancel)
        elif stage == "selection":
            monkeypatch.setattr(files, "get_explorer_selection", selection_then_cancel)
        else:
            monkeypatch.setattr(files, "_human_size", reply_then_cancel)
        registry = ActionRegistry(audit_enabled=lambda: False)
        registry.add(FileInfo)
        try:
            with pytest.raises(ActionError):
                registry.execute(
                    "FileInfo",
                    {"path": selected.items[0].path, "expected_selection": selected},
                    cancel=lambda: cancelled[0],
                )
        finally:
            registry.shutdown()
        assert recorder.calls == []

    def test_expired_deadline_after_selection_propagates(
        self, selected: files.ExplorerSelection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expired = [False]

        def read(_hwnd: int, _pid: int) -> files.ExplorerSelection:
            expired[0] = True
            return selected

        def check_active() -> None:
            if expired[0]:
                raise ActionTimeout("expired")

        monkeypatch.setattr(files, "get_explorer_selection", read)
        monkeypatch.setattr(files, "check_action_active", check_active)
        with pytest.raises(ActionTimeout):
            FileInfo().run(
                FileInfo.Params(path=selected.items[0].path, expected_selection=selected)
            )


class TestFileObservation:
    def test_outside_allowed_root_is_rejected_before_stat(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_stat(_path: Path) -> None:
            raise AssertionError("must check allowed roots before filesystem")

        monkeypatch.setattr(Path, "lstat", no_stat)
        with pytest.raises(ActionError):
            files.observe_file(str(root.parent / "outside.txt"))

    @pytest.mark.parametrize("form", ["relative", "home", "environment", "alias"])
    def test_allowed_roots_keep_existing_path_semantics(
        self, root: Path, monkeypatch: pytest.MonkeyPatch, form: str
    ) -> None:
        from ayris.core.config import FilesActionsConfig

        path = root / "note.txt"
        path.write_text("text", encoding="utf-8")
        monkeypatch.chdir(root.parent)
        real_expanduser = Path.expanduser

        def expanduser(value: Path) -> Path:
            if str(value).startswith("~"):
                return root.parent / str(value)[2:]
            return real_expanduser(value)

        monkeypatch.setattr(Path, "expanduser", expanduser)
        monkeypatch.setenv("AYRIS_SELECTION_TEST_ROOT", str(root))
        values = {
            "relative": root.name,
            "home": f"~/{root.name}",
            "environment": "$AYRIS_SELECTION_TEST_ROOT",
            "alias": "документы",
        }
        monkeypatch.setattr(
            files, "_config", lambda: FilesActionsConfig(allowed_dirs=[values[form]])
        )
        if form in ("environment", "alias"):
            with pytest.raises(ActionError):
                files.observe_file(str(path))
        else:
            assert files.observe_file(str(path)).path == str(path)

    def test_reparse_ancestor_is_refused_before_descending(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        link = root / "link"
        real_lstat = Path.lstat
        reads: list[Path] = []

        def lstat(path: Path) -> stat_result | SimpleNamespace:
            reads.append(path)
            if path == link:
                return SimpleNamespace(st_mode=0o40755, st_file_attributes=0x400)
            assert path != link / "remote.txt"
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", lstat)
        with pytest.raises(ValueError, match="reparse"):
            files.observe_file(str(link / "remote.txt"))
        assert reads[-1] == link

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows drive syntax")
    @pytest.mark.parametrize("path", [r"\\server\share\file", r"\\?\C:\file", r"\\.\C:\file"])
    def test_network_and_device_paths_are_refused_before_stat(
        self, path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_stat(_path: Path) -> None:
            raise AssertionError("network path must not be resolved")

        monkeypatch.setattr(Path, "lstat", no_stat)
        with pytest.raises(ValueError, match="network and device"):
            files._local_path(path)


class _ReadObject(SimpleNamespace):
    """Обычный объект с weakref; имитирует только читаемые COM-свойства."""


class _ReadCollection:
    def __init__(self, items: list[_ReadObject]) -> None:
        self.items = items

    @property
    def Count(self) -> int:  # noqa: N802 — COM property
        return len(self.items)

    def Item(self, index: int) -> _ReadObject:  # noqa: N802 — COM method
        return self.items[index]


def _document(folder: Path, paths: list[Path]) -> _ReadObject:
    selected = _ReadCollection([_ReadObject(IsFileSystem=True, Path=str(path)) for path in paths])
    return _ReadObject(
        Folder=_ReadObject(Self=_ReadObject(IsFileSystem=True, Path=str(folder))),
        SelectedItems=lambda: selected,
    )


def _shell(*windows: _ReadObject) -> _ReadObject:
    collection = _ReadCollection(list(windows))
    return _ReadObject(Windows=lambda: collection)


@pytest.fixture
def explorer(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    env = SimpleNamespace(foreground=True, visible={101})
    monkeypatch.setattr(files, "_explorer_is_foreground", lambda _hwnd, _pid: env.foreground)
    monkeypatch.setattr(files, "_shell_view_handle", lambda window: window.view)
    monkeypatch.setattr(
        files, "_active_explorer_view", lambda view, _hwnd, _pid: view in env.visible
    )
    return env


class TestExplorerReader:
    def test_only_active_visible_tab_is_observed(
        self, root: Path, explorer: SimpleNamespace
    ) -> None:
        active, hidden = root / "active.txt", root / "hidden.txt"
        active.write_text("active", encoding="utf-8")
        hidden.write_text("hidden", encoding="utf-8")
        shell = _shell(
            _ReadObject(HWND=100, view=102, Document=_document(root, [hidden])),
            _ReadObject(HWND=100, view=101, Document=_document(root, [active])),
        )
        selection = files._read_shell_selection(shell, 100, 200, lambda: None)
        assert selection == _selection(active)

    @pytest.mark.parametrize("count", [0, 1, 8, 9])
    def test_selection_count_is_bounded(
        self, root: Path, explorer: SimpleNamespace, count: int
    ) -> None:
        paths = [root / f"{index}.txt" for index in range(count)]
        for path in paths:
            path.write_text("x", encoding="utf-8")
        shell = _shell(_ReadObject(HWND=100, view=101, Document=_document(root, paths)))
        selection = files._read_shell_selection(shell, 100, 200, lambda: None)
        if count in (1, 8):
            assert selection is not None and len(selection.items) == count
        else:
            assert selection is None

    @pytest.mark.parametrize(
        "case", ["virtual_folder", "virtual_item", "relative", "duplicates", "ambiguous"]
    )
    def test_virtual_or_ambiguous_selection_is_not_a_target(
        self, root: Path, explorer: SimpleNamespace, case: str
    ) -> None:
        path = root / "note.txt"
        path.write_text("x", encoding="utf-8")
        document = _document(root, [path])
        if case == "virtual_folder":
            document.Folder.Self.IsFileSystem = False
        elif case == "virtual_item":
            document.SelectedItems().items[0].IsFileSystem = False
        elif case == "relative":
            document.SelectedItems().items[0].Path = "note.txt"
        elif case == "duplicates":
            document.SelectedItems().items *= 2
        window = _ReadObject(HWND=100, view=101, Document=document)
        shell = _shell(window, window) if case == "ambiguous" else _shell(window)
        assert files._read_shell_selection(shell, 100, 200, lambda: None) is None

    @pytest.mark.parametrize("change", ["selection", "view", "hidden", "foreground"])
    def test_change_while_reading_is_not_returned(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        explorer: SimpleNamespace,
        change: str,
    ) -> None:
        path = root / "note.txt"
        path.write_text("x", encoding="utf-8")
        document = _document(root, [path])
        window = _ReadObject(HWND=100, view=101, Document=document)
        observe = files.observe_file

        def observe_then_change(value: str) -> files.FileObservation:
            observation = observe(value)
            if change == "selection":
                document.SelectedItems().items.clear()
            elif change == "view":
                window.view = 103
            elif change == "hidden":
                explorer.visible.clear()
            else:
                explorer.foreground = False
            return observation

        monkeypatch.setattr(files, "observe_file", observe_then_change)
        assert files._read_shell_selection(_shell(window), 100, 200, lambda: None) is None


class _NativeFunction:
    def __init__(self, result: int) -> None:
        self.result = result

    def __call__(self, *_args: object) -> int:
        return self.result


class TestExplorerNativeGuards:
    @pytest.mark.skipif(sys.platform != "win32", reason="comtypes interface definitions")
    def test_shell_view_is_read_from_active_view_not_shared_browser_window(self) -> None:
        view = _ReadObject(GetWindow=lambda: 101)
        browser = _ReadObject(GetWindow=lambda: 100, QueryActiveShellView=lambda: view)
        service = _ReadObject(QueryService=lambda _sid, _interface: browser)
        window = _ReadObject(QueryInterface=lambda _interface: service)
        assert files._shell_view_handle(window) == 101

    @pytest.mark.parametrize(
        ("view", "visible", "view_pid", "root_hwnd", "build", "expected"),
        [
            (101, True, 200, 100, 22631, True),
            (101, False, 200, 100, 22631, False),
            (101, True, 999, 100, 22631, False),
            (101, True, 200, 900, 22631, False),
            (100, True, 200, 100, 22631, False),
            (100, True, 200, 100, 19045, True),
            (100, True, 200, 100, 0, False),
        ],
    )
    def test_active_view_requires_visibility_process_and_parent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        view: int,
        visible: bool,
        view_pid: int,
        root_hwnd: int,
        build: int,
        expected: bool,
    ) -> None:
        monkeypatch.setattr(files.winapi, "is_window_visible", lambda _hwnd: visible)
        monkeypatch.setattr(files.winapi, "window_pid", lambda _hwnd: view_pid)
        monkeypatch.setattr(files.winapi, "windows_build", lambda: build)
        monkeypatch.setattr(
            files.ctypes,
            "WinDLL",
            lambda *_args, **_kwargs: SimpleNamespace(GetAncestor=_NativeFunction(root_hwnd)),
            raising=False,
        )
        assert files._active_explorer_view(view, 100, 200) is expected

    @pytest.mark.parametrize("mismatch", ["none", "hwnd", "pid", "class", "process", "hidden"])
    def test_foreground_must_be_the_same_explorer_process(
        self, root: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str
    ) -> None:
        monkeypatch.setattr(
            files.winapi, "foreground_window", lambda: 999 if mismatch == "hwnd" else 100
        )
        monkeypatch.setattr(
            files.winapi, "window_pid", lambda _hwnd: 999 if mismatch == "pid" else 200
        )
        monkeypatch.setattr(files.winapi, "is_window_visible", lambda _hwnd: mismatch != "hidden")
        monkeypatch.setattr(
            files.winapi,
            "window_class_name",
            lambda _hwnd: "Other" if mismatch == "class" else "CabinetWClass",
        )
        process = "other.exe" if mismatch == "process" else "explorer.exe"
        monkeypatch.setattr(files.winapi, "process_image_name", lambda _pid: str(root / process))
        assert files._explorer_is_foreground(100, 200) is (mismatch == "none")

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows drive types")
    def test_mapped_network_drive_is_rejected_before_stat(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            files.ctypes,
            "WinDLL",
            lambda *_args, **_kwargs: SimpleNamespace(GetDriveTypeW=_NativeFunction(4)),
        )
        with pytest.raises(ValueError, match="local drive"):
            files._local_path(r"Z:\file.txt")

    def test_off_windows_does_not_create_a_reader(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(files.winapi, "available", lambda: False)
        monkeypatch.setattr(
            files,
            "_capture_explorer_selection",
            lambda *_args: pytest.fail("COM must not be reached"),
        )
        assert files.get_explorer_selection(100, 200) is None


class TestExplorerApartment:
    @pytest.mark.parametrize("fail", [False, True])
    def test_com_objects_released_before_uninitialize_in_same_thread(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        explorer: SimpleNamespace,
        fail: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.DEBUG, logger=files._log.name)
        path = root / "note.txt"
        path.write_text("123", encoding="utf-8")
        events: list[tuple[str, int]] = []
        refs: list[weakref.ReferenceType[object]] = []

        def track(value: _ReadObject | _ReadCollection) -> _ReadObject | _ReadCollection:
            refs.append(weakref.ref(value))
            return value

        def initialize() -> None:
            events.append(("initialize", get_ident()))

        def uninitialize() -> None:
            assert all(ref() is None for ref in refs)
            events.append(("uninitialize", get_ident()))

        def create(_name: str, *, dynamic: bool) -> _ReadObject:
            assert dynamic and events[0][0] == "initialize"
            events.append(("read", get_ident()))

            def selected_items() -> _ReadCollection:
                if fail:
                    raise OSError("Explorer stopped responding")
                item = track(_ReadObject(IsFileSystem=True, Path=str(path)))
                return track(_ReadCollection([item]))

            folder = track(_ReadObject(Self=track(_ReadObject(IsFileSystem=True, Path=str(root)))))
            document = track(
                _ReadObject(
                    Folder=folder,
                    SelectedItems=selected_items,
                )
            )
            window = track(_ReadObject(HWND=100, view=101, Document=document))
            windows = track(_ReadCollection([window]))
            return track(_ReadObject(Windows=lambda: windows))

        fake_com = ModuleType("comtypes")
        fake_client = ModuleType("comtypes.client")
        fake_com.CoInitialize = initialize
        fake_com.CoUninitialize = uninitialize
        fake_com.client = fake_client
        fake_client.CreateObject = create
        monkeypatch.setitem(sys.modules, "comtypes", fake_com)
        monkeypatch.setitem(sys.modules, "comtypes.client", fake_client)
        monkeypatch.setattr(files.winapi, "available", lambda: True)
        monkeypatch.setattr(files, "_selection_lock", Lock())
        selection = files.get_explorer_selection(100, 200)
        assert (selection is None) is fail
        assert [kind for kind, _thread in events] == ["initialize", "read", "uninitialize"]
        assert len({thread for _kind, thread in events}) == 1
        assert events[0][1] != get_ident()
        assert all(ref() is None for ref in refs)

    @pytest.mark.parametrize("error_class", files.winapi.COM_ERRORS)
    def test_com_and_os_errors_return_unknown_target(
        self, monkeypatch: pytest.MonkeyPatch, error_class: type[Exception]
    ) -> None:
        error = (
            OSError("unavailable")
            if error_class is OSError
            else error_class(-2147467259, "unavailable", None)
        )

        def unavailable(_hwnd: int, _pid: int) -> bool:
            raise error

        monkeypatch.setattr(files, "_explorer_is_foreground", unavailable)
        monkeypatch.setattr(files.winapi, "available", lambda: True)
        monkeypatch.setattr(files, "_selection_lock", Lock())
        assert files.get_explorer_selection(100, 200) is None

    def test_timeout_discards_late_snapshot_and_does_not_queue_another_reader(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = root / "late.txt"
        path.write_text("late", encoding="utf-8")
        selected = _selection(path)
        entered, release, finished = Event(), Event(), Event()
        gate = Lock()
        calls: list[int] = []

        def blocked(_hwnd: int, _pid: int, _check: Callable[[], None]) -> files.ExplorerSelection:
            calls.append(get_ident())
            entered.set()
            try:
                assert release.wait(2)
                return selected
            finally:
                finished.set()

        monkeypatch.setattr(files.winapi, "available", lambda: True)
        monkeypatch.setattr(files, "_capture_explorer_selection", blocked)
        monkeypatch.setattr(files, "_selection_lock", gate)
        monkeypatch.setattr(
            files, "time", SimpleNamespace(monotonic=lambda: 101.0 if entered.is_set() else 100.0)
        )
        try:
            assert files.get_explorer_selection(100, 200) is None
            assert entered.is_set() and gate.locked()
            assert files.get_explorer_selection(100, 200) is None
            assert len(calls) == 1
        finally:
            release.set()
            assert finished.wait(2)
            assert gate.acquire(timeout=2)
            gate.release()

    def test_caller_cancel_stops_waiting_and_late_reader_cannot_publish(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = root / "cancelled.txt"
        path.write_text("text", encoding="utf-8")
        selected = _selection(path)
        entered, release, finished = Event(), Event(), Event()
        gate = Lock()

        def blocked(_hwnd: int, _pid: int, _check: Callable[[], None]) -> files.ExplorerSelection:
            entered.set()
            try:
                assert release.wait(2)
                return selected
            finally:
                finished.set()

        def check_active() -> None:
            if entered.is_set():
                raise ActionError("cancelled", user_message="Действие отменено.")

        monkeypatch.setattr(files.winapi, "available", lambda: True)
        monkeypatch.setattr(files, "_capture_explorer_selection", blocked)
        monkeypatch.setattr(files, "_selection_lock", gate)
        monkeypatch.setattr(files, "check_action_active", check_active)
        try:
            with pytest.raises(ActionError, match="cancelled"):
                files.get_explorer_selection(100, 200)
            assert gate.locked()
        finally:
            release.set()
            assert finished.wait(2)
            assert gate.acquire(timeout=2)
            gate.release()


class TestMutations:
    def test_delete_goes_to_trash_by_default(
        self, root: Path, recorder: files.RecordingFileSystem
    ) -> None:
        target = root / "junk.txt"
        target.write_text("x", encoding="utf-8")
        result = DeleteFile().run(DeleteFile.Params(path=str(target)))
        assert result.ok
        assert recorder.calls == [("trash", str(target))]
        assert target.exists()  # рекордер не трогал диск

    def test_delete_permanent_removes(
        self, root: Path, recorder: files.RecordingFileSystem
    ) -> None:
        target = root / "junk.txt"
        target.write_text("x", encoding="utf-8")
        result = DeleteFile().run(DeleteFile.Params(path=str(target), permanent=True))
        assert result.ok
        assert recorder.calls == [("remove", str(target), False)]

    def test_move_refuses_overwrite(self, root: Path, recorder: files.RecordingFileSystem) -> None:
        src = root / "a.txt"
        dst = root / "b.txt"
        src.write_text("x", encoding="utf-8")
        dst.write_text("y", encoding="utf-8")
        result = MoveFile().run(MoveFile.Params(source=str(src), destination=str(dst)))
        assert not result.ok
        assert recorder.calls == []

    def test_move_records_when_clear(self, root: Path, recorder: files.RecordingFileSystem) -> None:
        src = root / "a.txt"
        src.write_text("x", encoding="utf-8")
        dst = root / "moved.txt"
        result = MoveFile().run(MoveFile.Params(source=str(src), destination=str(dst)))
        assert result.ok
        assert recorder.calls == [("move", str(src), str(dst))]

    def test_copy_refuses_directory_without_recursive(
        self, root: Path, recorder: files.RecordingFileSystem
    ) -> None:
        src = root / "folder"
        src.mkdir()
        result = CopyFile().run(CopyFile.Params(source=str(src), destination=str(root / "copy")))
        assert not result.ok
        assert recorder.calls == []

    def test_create_folder_refuses_existing(
        self, root: Path, recorder: files.RecordingFileSystem
    ) -> None:
        existing = root / "there"
        existing.mkdir()
        result = CreateFolder().run(CreateFolder.Params(path=str(existing)))
        assert not result.ok
        assert recorder.calls == []

    def test_write_and_append(self, root: Path, recorder: files.RecordingFileSystem) -> None:
        target = root / "note.txt"
        result = WriteTextFile().run(WriteTextFile.Params(path=str(target), text="первая строка"))
        assert result.ok
        assert recorder.calls == [("write_text", str(target), "первая строка", False)]

        result_append = WriteTextFile().run(
            WriteTextFile.Params(path=str(target), text="вторая строка", append=True)
        )
        assert result_append.ok
        assert recorder.calls[-1] == ("write_text", str(target), "вторая строка", True)


class TestOpenTextFile:
    def test_exact_path_with_spaces_is_one_notepad_argument(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, str]] = []

        def shell_execute(target: str, *, arguments: str) -> None:
            calls.append((target, arguments))

        monkeypatch.setattr("ayris.utils.winapi.shell_execute", shell_execute)
        files.RealFileSystem().open_text(r"C:\Мои заметки\планы на завтра.txt")
        assert calls == [("notepad.exe", '"C:\\Мои заметки\\планы на завтра.txt"')]

    @pytest.mark.parametrize("action", [OpenTextFile, WriteTextFile])
    def test_cancel_after_path_resolution_prevents_late_effects(
        self,
        action: type,
        root: Path,
        recorder: files.RecordingFileSystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = root / "note.txt"
        path.write_text("original", encoding="utf-8")
        stopped = [False]
        resolve = files._resolve_inside

        def resolve_then_cancel(value: str, *, must_exist: bool = False) -> Path:
            target = resolve(value, must_exist=must_exist)
            stopped[0] = True
            return target

        monkeypatch.setattr(files, "_resolve_inside", resolve_then_cancel)
        registry = ActionRegistry(audit_enabled=lambda: False)
        registry.add(action)
        params = {"path": str(path)}
        if action is WriteTextFile:
            params["text"] = "replacement"
        try:
            with pytest.raises(ActionError):
                registry.execute(action.meta.name, params, cancel=lambda: stopped[0])
            assert recorder.calls == []
            assert path.read_text(encoding="utf-8") == "original"
        finally:
            registry.shutdown()


class TestConfirmation:
    def test_refusal_stops_delete(self, root: Path, recorder: files.RecordingFileSystem) -> None:
        target = root / "x.txt"
        target.write_text("x", encoding="utf-8")
        registry = ActionRegistry(audit_enabled=lambda: False, confirm=lambda _request: False)
        registry.add(DeleteFile)
        try:
            with pytest.raises(ActionNotConfirmed):
                registry.execute("DeleteFile", {"path": str(target)})
        finally:
            registry.shutdown()
        assert recorder.calls == []

    def test_confirmation_lets_delete_through(
        self, root: Path, recorder: files.RecordingFileSystem
    ) -> None:
        target = root / "x.txt"
        target.write_text("x", encoding="utf-8")
        registry = ActionRegistry(audit_enabled=lambda: False, confirm=lambda _request: True)
        registry.add(DeleteFile)
        try:
            result = registry.execute("DeleteFile", {"path": str(target)})
        finally:
            registry.shutdown()
        assert result.ok
        assert recorder.calls == [("trash", str(target))]


@pytest.mark.hardware
@pytest.mark.skipif(sys.platform != "win32", reason="удаляет настоящий файл в корзину")
class TestRealDelete:
    def test_removes_to_trash(self, root: Path) -> None:
        pytest.importorskip("send2trash")
        files.set_file_system(files.RealFileSystem())
        try:
            target = root / "real-delete.txt"
            target.write_text("x", encoding="utf-8")
            result = DeleteFile().run(DeleteFile.Params(path=str(target)))
            assert result.ok
            assert not target.exists()
        finally:
            files.set_file_system(None)
