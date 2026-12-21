"""Локальные цели строятся из наблюдений, без запуска и выбора первого совпадения."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from ayris.actions import fast_targets
from ayris.actions.fast_targets import SystemTargetProvider
from ayris.actions.media.smtc import MediaSession, PlaybackStatus, RecordingSessions
from ayris.actions.system.app_index import (
    STORE_PREFIX,
    AppAmbiguous,
    AppCandidate,
    AppIndexResolver,
    AppIndexSnapshot,
    IndexedApp,
    IndexSource,
)
from ayris.actions.system.apps import LaunchRequest
from ayris.actions.system.audio_devices import AudioDevice, DeviceKind, DeviceState
from ayris.actions.system.files import ExplorerSelection, FileObservation
from ayris.actions.system.windows import WindowRecord
from ayris.actions.timers.scheduler import TimerScheduler
from ayris.core.database import Database
from ayris.core.events import EventBus
from ayris.core.models import Timer, TimerKind
from ayris.core.repositories import Repositories
from ayris.nlu.apps import load_apps
from ayris.nlu.context import ContextSnapshot, ObjectKind, WindowInfo
from ayris.nlu.slot_types import AppType

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

NOW = datetime(2026, 6, 1, 12, 0, 0, 123456, tzinfo=UTC)
CATALOG = load_apps().apps
INDEXED = (
    IndexedApp(
        name="Google Chrome",
        target=r"C:\Apps\Chrome\chrome.exe",
        source=IndexSource.START_MENU,
        executable="chrome.exe",
        catalog_id="chrome",
    ),
    IndexedApp(
        name="Mozilla Firefox",
        target=r"C:\Apps\Firefox\firefox.exe",
        source=IndexSource.START_MENU,
        executable="firefox.exe",
        catalog_id="firefox",
    ),
)
CHROME = WindowRecord(hwnd=101, pid=1001, title="Новости — Chrome", process="chrome.exe")
CHROME_DOCS = WindowRecord(hwnd=102, pid=1001, title="Договор — Chrome", process="chrome.exe")
EDITOR = WindowRecord(hwnd=201, pid=2001, title="Файл — редактор", process="Code.exe")


class ReadOnlyWindows:
    """Перечень может устареть, describe возвращает текущее владение HWND."""

    def __init__(self) -> None:
        self.records = (CHROME, CHROME_DOCS, EDITOR)
        self.current = {record.hwnd: record for record in self.records}
        self.foreground_hwnd = EDITOR.hwnd

    def list_windows(self) -> list[WindowRecord]:
        return list(self.records)

    def describe(self, hwnd: int) -> WindowRecord | None:
        return self.current.get(hwnd)

    def foreground(self) -> int:
        return self.foreground_hwnd


@pytest.fixture
def snapshot() -> ContextSnapshot:
    return ContextSnapshot(
        at=NOW,
        profile_id=42,
        window=WindowInfo(
            hwnd=EDITOR.hwnd, pid=EDITOR.pid, title=EDITOR.title, process=EDITOR.process
        ),
    )


@pytest.fixture(autouse=True)
def observed(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Все внешние чтения подменены, настоящий рабочий стол недоступен тестам."""
    env = SimpleNamespace(
        resolver=AppIndexResolver.build(AppIndexSnapshot(apps=INDEXED), entries=CATALOG),
        windows=ReadOnlyWindows(),
        sessions=RecordingSessions(),
        player=None,
        devices=[],
        volumes={},
        audio_reads=[],
        selection=None,
        selection_reads=[],
        scheduler=None,
    )

    def endpoints(kind: DeviceKind) -> list[AudioDevice]:
        assert kind is DeviceKind.OUTPUT
        return list(env.devices)

    def volume(kind: DeviceKind, device_id: str) -> float:
        assert kind is DeviceKind.OUTPUT and device_id
        env.audio_reads.append(device_id)
        if device_id not in env.volumes:
            raise OSError("endpoint disconnected")
        return float(env.volumes[device_id])

    def no_database() -> Database:
        raise AssertionError("test must supply a temporary database")

    def selection(hwnd: int, pid: int) -> ExplorerSelection | None:
        env.selection_reads.append((hwnd, pid))
        return env.selection

    monkeypatch.setattr(
        fast_targets, "get_app_index", lambda: SimpleNamespace(resolver=lambda: env.resolver)
    )
    monkeypatch.setattr(fast_targets, "get_window_backend", lambda: env.windows)
    monkeypatch.setattr(fast_targets, "get_sessions", lambda: env.sessions)
    monkeypatch.setattr(fast_targets, "peek_ym_player", lambda: env.player)
    monkeypatch.setattr(fast_targets, "list_audio_devices", endpoints)
    monkeypatch.setattr(
        fast_targets, "get_audio_backend", lambda: SimpleNamespace(get_master_volume=volume)
    )
    monkeypatch.setattr(fast_targets, "volume_step", lambda: 7)
    monkeypatch.setattr(fast_targets, "active_scheduler", lambda: env.scheduler)
    monkeypatch.setattr(fast_targets, "get_database", no_database)
    monkeypatch.setattr(fast_targets, "get_explorer_selection", selection)
    return env


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Database]:
    handle = Database.open(tmp_path / "targets.db")
    monkeypatch.setattr(fast_targets, "get_database", lambda: handle)
    try:
        yield handle
    finally:
        handle.close()


def test_ambiguous_apps_keep_every_addressable_option(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    targets = SystemTargetProvider().targets("app", "браузер", snapshot)
    assert {target.value for target in targets} == {"chrome", "firefox"}
    for target in targets:
        chosen = observed.resolver.resolve(target.params["app"])
        request = LaunchRequest.for_candidate(chosen)
        assert target.params["expected_app_id"] == chosen.app_id == target.value
        assert target.params["expected_target"] == request.target
        assert target.at == snapshot.at and target.profile_id == snapshot.profile_id
        assert target.kind is ObjectKind.APP and snapshot.target_is_current(target)


def test_personal_app_alias_is_preserved(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.resolver = AppIndexResolver.build(
        AppIndexSnapshot(apps=INDEXED), entries=CATALOG, user_aliases={"мой браузер": "firefox"}
    )
    targets = SystemTargetProvider().targets("app", "мой браузер", snapshot)
    assert len(targets) == 1 and targets[0].value == "firefox"
    assert targets[0].params["app"] == "мой браузер"
    assert targets[0].params["expected_target"] == INDEXED[1].target


@pytest.mark.parametrize("query", ["блокнот", "параметры"])
def test_catalog_launch_target_remains_available_without_index_entry(
    snapshot: ContextSnapshot, query: str
) -> None:
    targets = SystemTargetProvider().targets("app", query, snapshot)
    assert len(targets) == 1
    target = targets[0].params["expected_target"]
    if query == "блокнот":
        assert target == "notepad.exe"
    else:
        assert target.startswith(STORE_PREFIX)


def test_unknown_application_is_not_invented(snapshot: ContextSnapshot) -> None:
    assert SystemTargetProvider().targets("app", "непонятно что", snapshot) == ()


def test_unlaunchable_ambiguous_option_does_not_make_other_option_automatic(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    chrome = observed.resolver.resolve("хром")
    ghost = AppCandidate(app_id="ghost", name="Неустановленный браузер", confidence=1.0)

    def resolve(query: str) -> AppCandidate:
        if query == "браузер":
            raise AppAmbiguous("two browsers", options=(chrome.name, ghost.name))
        return chrome if query in (chrome.name, chrome.app_id) else ghost

    observed.resolver = SimpleNamespace(resolve=resolve, candidates=lambda _query: [chrome, ghost])
    assert SystemTargetProvider().targets("app", "браузер", snapshot) == ()


def test_window_alias_preserves_all_windows_and_foreground_context_binding(
    snapshot: ContextSnapshot,
) -> None:
    targets = SystemTargetProvider().targets("window", "хром", snapshot)
    assert {target.value for target in targets} == {"101:1001", "102:1001"}
    assert snapshot.window is not None
    for target in targets:
        assert target.params == {"hwnd": int(target.value.split(":")[0]), "pid": 1001}
        assert target.window_identity == snapshot.window.identity
        assert target.at == snapshot.at and snapshot.target_is_current(target)
        changed = replace(snapshot, window=WindowInfo(hwnd=CHROME.hwnd, pid=CHROME.pid))
        assert not changed.target_is_current(target)


def test_literal_title_finds_specific_window(snapshot: ContextSnapshot) -> None:
    targets = SystemTargetProvider().targets("window", "Договор", snapshot)
    assert len(targets) == 1 and targets[0].params["hwnd"] == CHROME_DOCS.hwnd


@pytest.mark.parametrize("stale", ["missing", "reused", "hidden"])
def test_window_disappearing_after_enumeration_is_not_a_target(
    snapshot: ContextSnapshot, observed: SimpleNamespace, stale: str
) -> None:
    if stale == "missing":
        observed.windows.current.pop(CHROME_DOCS.hwnd)
    else:
        observed.windows.current[CHROME_DOCS.hwnd] = (
            replace(CHROME_DOCS, pid=9999)
            if stale == "reused"
            else replace(CHROME_DOCS, visible=False)
        )
    assert SystemTargetProvider().targets("window", "Договор", snapshot) == ()


def test_foreground_is_an_exact_pair_with_recheck_required(snapshot: ContextSnapshot) -> None:
    targets = SystemTargetProvider().targets("foreground", "", snapshot)
    assert len(targets) == 1
    assert targets[0].params == {"hwnd": EDITOR.hwnd, "pid": EDITOR.pid, "require_foreground": True}


def _file_selection(folder: Path, count: int) -> ExplorerSelection:
    return ExplorerSelection(
        hwnd=EDITOR.hwnd,
        pid=EDITOR.pid,
        view_hwnd=EDITOR.hwnd + 1,
        folder=str(folder),
        items=tuple(
            FileObservation(
                path=str(folder / str(index) / "note.txt"),
                device=1,
                inode=index + 1,
                mode=0o100644,
                size=8,
                mtime_ns=1,
                ctime_ns=1,
            )
            for index in range(count)
        ),
    )


@pytest.mark.parametrize("count", [1, 2, 8])
def test_file_targets_keep_exact_path_and_complete_guard_for_each_choice(
    tmp_path: Path, snapshot: ContextSnapshot, observed: SimpleNamespace, count: int
) -> None:
    selection = _file_selection(tmp_path, count)
    observed.selection = selection
    targets = SystemTargetProvider().targets("file", "", snapshot)
    assert len(targets) == count
    assert observed.selection_reads == [(EDITOR.hwnd, EDITOR.pid)]
    assert {target.value for target in targets} == {item.path for item in selection.items}
    assert {target.name for target in targets} == {"note.txt"}
    for target in targets:
        assert target.kind is ObjectKind.FILE and target.verified
        assert target.source == "explorer_selection" and target.at == NOW
        assert target.profile_id == snapshot.profile_id
        assert target.window_identity == (EDITOR.hwnd, EDITOR.pid)
        assert target.params == {
            "path": target.value,
            "expected_selection": selection.model_dump(mode="json"),
        }
        assert snapshot.target_is_current(target)
        changed = replace(snapshot, window=WindowInfo(hwnd=999, pid=2001))
        assert not changed.target_is_current(target)


@pytest.mark.parametrize("mismatch", ["none", "hwnd", "pid"])
def test_file_selection_must_match_snapshot_window_identity(
    tmp_path: Path,
    snapshot: ContextSnapshot,
    observed: SimpleNamespace,
    mismatch: str,
) -> None:
    selection = _file_selection(tmp_path, 1)
    observed.selection = (
        None if mismatch == "none" else selection.model_copy(update={mismatch: 999})
    )
    assert SystemTargetProvider().targets("file", "", snapshot) == ()


@pytest.mark.parametrize("window", [None, WindowInfo(hwnd=0, pid=1), WindowInfo(hwnd=1, pid=0)])
def test_file_selection_requires_a_valid_foreground_snapshot(
    snapshot: ContextSnapshot, observed: SimpleNamespace, window: WindowInfo | None
) -> None:
    assert SystemTargetProvider().targets("file", "", replace(snapshot, window=window)) == ()
    assert observed.selection_reads == []


def test_file_backend_unavailable_is_unknown_without_other_targets(
    snapshot: ContextSnapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(_hwnd: int, _pid: int) -> None:
        raise OSError("Explorer COM unavailable")

    monkeypatch.setattr(fast_targets, "get_explorer_selection", unavailable)
    assert SystemTargetProvider().targets("file", "", snapshot) == ()


@pytest.mark.parametrize("changed", ["foreground", "pid", "missing"])
def test_foreground_snapshot_must_still_match_the_desktop(
    snapshot: ContextSnapshot, observed: SimpleNamespace, changed: str
) -> None:
    if changed == "foreground":
        observed.windows.foreground_hwnd = CHROME.hwnd
    elif changed == "pid":
        observed.windows.current[EDITOR.hwnd] = replace(EDITOR, pid=9999)
    else:
        observed.windows.current.pop(EDITOR.hwnd)
    assert SystemTargetProvider().targets("foreground", "", snapshot) == ()


def test_audio_default_is_verified_by_its_endpoint_id(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.devices = [
        AudioDevice("speakers", "Колонки", is_default=True),
        AudioDevice("headphones", "Наушники"),
    ]
    observed.volumes = {"speakers": 0.5, "headphones": 0.7}
    targets = SystemTargetProvider().targets("audio", "", snapshot)
    assert len(targets) == 1 and targets[0].params == {"device_id": "speakers"}
    assert targets[0].kind is ObjectKind.DEVICE and snapshot.target_is_current(targets[0])
    assert observed.audio_reads == ["speakers"]


def test_audio_unavailable_default_never_falls_back_to_another_endpoint(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.devices = [
        AudioDevice("gone", "Колонки", is_default=True),
        AudioDevice("working", "Наушники"),
    ]
    observed.volumes = {"working": 0.5}
    assert SystemTargetProvider().targets("audio", "", snapshot) == ()
    assert observed.audio_reads == ["gone"]


def test_named_audio_retains_ambiguity_and_filters_unusable_or_input_devices(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.devices = [
        AudioDevice("one", "Наушники USB"),
        AudioDevice("two", "Наушники BT"),
        AudioDevice("one", "Наушники USB"),
        AudioDevice("off", "Наушники старые", state=DeviceState.DISABLED),
        AudioDevice("mic", "Наушники микрофон", kind=DeviceKind.INPUT),
    ]
    observed.volumes = {"one": 0.5, "two": 0.7, "off": 0.0, "mic": 1.0}
    targets = SystemTargetProvider().targets("audio", "наушники", snapshot)
    assert {target.value for target in targets} == {"one", "two"}
    assert observed.audio_reads == ["one", "two"]


def test_no_default_audio_endpoint_requires_a_new_observation(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.devices = [AudioDevice("one", "Колонки")]
    observed.volumes = {"one": 0.5}
    assert SystemTargetProvider().targets("audio", "", snapshot) == ()
    assert observed.audio_reads == []


def test_multiple_players_remain_choices_without_transport_commands(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.sessions = RecordingSessions(
        [
            MediaSession("Spotify", title="Трек", status=PlaybackStatus.PLAYING, can_pause=True),
            MediaSession("Chrome", title="Видео", status=PlaybackStatus.PLAYING, can_pause=True),
        ]
    )
    targets = SystemTargetProvider().targets("player", "pause", snapshot)
    assert {target.value for target in targets} == {"smtc:Spotify", "smtc:Chrome"}
    assert all(target.params["player_id"] == target.value for target in targets)
    assert all(snapshot.target_is_current(target) for target in targets)
    assert observed.sessions.commands == []


@pytest.mark.parametrize(
    ("command", "status", "capable", "expected"),
    [
        ("pause", PlaybackStatus.PLAYING, True, True),
        ("pause", PlaybackStatus.PAUSED, True, False),
        ("pause", PlaybackStatus.PLAYING, False, False),
        ("resume", PlaybackStatus.PAUSED, True, True),
        ("resume", PlaybackStatus.PLAYING, True, False),
        ("next", PlaybackStatus.PLAYING, False, False),
        ("next", PlaybackStatus.STOPPED, True, False),
        ("previous", PlaybackStatus.PAUSED, True, True),
    ],
)
def test_player_state_and_capability_both_authorize_the_command(
    snapshot: ContextSnapshot,
    observed: SimpleNamespace,
    command: str,
    status: PlaybackStatus,
    capable: bool,
    expected: bool,
) -> None:
    observed.sessions = RecordingSessions(
        [
            MediaSession(
                "player",
                title="Трек",
                status=status,
                can_play=capable,
                can_pause=capable,
                can_next=capable,
                can_previous=capable,
            )
        ]
    )
    assert bool(SystemTargetProvider().targets("player", command, snapshot)) is expected
    assert observed.sessions.commands == []


def test_empty_media_session_does_not_authorize_global_key_fallback(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.sessions = RecordingSessions(
        [MediaSession("empty", status=PlaybackStatus.PLAYING, can_pause=True)]
    )
    assert SystemTargetProvider().targets("player", "pause", snapshot) == ()
    assert observed.sessions.commands == []


def test_builtin_player_target_contains_current_generation(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    observed.player = SimpleNamespace(
        get_status=lambda: {
            "generation": 8,
            "has_media": True,
            "playing": True,
            "can_pause": True,
            "title": "Песня",
        }
    )
    targets = SystemTargetProvider().targets("player", "pause", snapshot)
    assert len(targets) == 1 and targets[0].value == "builtin:ym:8"
    assert targets[0].params == {"player_id": "builtin:ym:8"}
    assert targets[0].source == "builtin:ym" and snapshot.target_is_current(targets[0])


def test_duplicate_player_ids_do_not_make_a_third_player_automatic(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    one = MediaSession("Chrome", title="Видео", status=PlaybackStatus.PLAYING, can_pause=True)
    observed.sessions = RecordingSessions(
        [one, replace(one, title="Другое видео"), replace(one, app_id="Spotify")]
    )
    assert SystemTargetProvider().targets("player", "pause", snapshot) == ()
    assert observed.sessions.commands == []


def test_builtin_target_survives_an_unavailable_smtc_backend(
    snapshot: ContextSnapshot, observed: SimpleNamespace
) -> None:
    def unavailable() -> tuple[MediaSession, ...]:
        raise OSError("SMTC unavailable")

    observed.sessions = SimpleNamespace(sessions=unavailable)
    observed.player = SimpleNamespace(
        get_status=lambda: {
            "generation": 9,
            "has_media": True,
            "playing": True,
            "can_pause": True,
        }
    )
    targets = SystemTargetProvider().targets("player", "pause", snapshot)
    assert len(targets) == 1 and targets[0].value == "builtin:ym:9"


def test_timers_include_only_future_enabled_oneshots_and_keep_duplicate_labels(
    snapshot: ContextSnapshot, database: Database
) -> None:
    repo = Repositories(database).timers
    first = repo.create(Timer(label="чай", fire_at=NOW + timedelta(minutes=5)))
    second = repo.create(Timer(label="чай", fire_at=NOW + timedelta(minutes=8)))
    repo.create(Timer(label="чай", fire_at=NOW, enabled=True))
    repo.create(Timer(label="чай", fire_at=NOW + timedelta(minutes=1), enabled=False))
    repo.create(Timer(label="чай", kind=TimerKind.REMINDER, fire_at=NOW + timedelta(minutes=2)))
    repo.create(Timer(label="чай", kind=TimerKind.ALARM, fire_at=NOW + timedelta(minutes=3)))
    repo.create(Timer(label="чай", cron="0 12 * * *", fire_at=NOW + timedelta(days=1)))
    before = repo.list_all()
    targets = SystemTargetProvider().targets("timer", "чай", snapshot)
    assert {target.value for target in targets} == {str(first.id), str(second.id)}
    for target in targets:
        stored = repo.get(int(target.value))
        assert stored is not None and stored.fire_at is not None
        assert target.params == {
            "timer_id": stored.id,
            "expected_kind": "timer",
            "expected_fire_at": stored.fire_at.isoformat(),
        }
        assert target.kind is ObjectKind.TIMER and snapshot.target_is_current(target)
    assert repo.list_all() == before


def test_scheduler_targets_read_the_database_owned_by_that_scheduler(
    snapshot: ContextSnapshot,
    database: Database,
    observed: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = TimerScheduler(Repositories(database), EventBus(thread_id=None), clock=lambda: NOW)
    created = scheduler.add(Timer(label="кофе", fire_at=NOW + timedelta(minutes=3)))
    observed.scheduler = scheduler

    def no_fallback_database() -> Database:
        raise AssertionError("active scheduler owns the database")

    monkeypatch.setattr(fast_targets, "get_database", no_fallback_database)
    targets = SystemTargetProvider().targets("timer", "кофе", snapshot)
    assert len(targets) == 1 and targets[0].params["timer_id"] == created.id
    monkeypatch.setattr(scheduler, "get", lambda _timer_id: None)
    assert SystemTargetProvider().targets("timer", "кофе", snapshot) == ()


def test_slot_context_does_not_initialize_an_application_index(
    snapshot: ContextSnapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_index() -> None:
        raise AssertionError("volume parsing must not initialize an app index")

    monkeypatch.setattr(fast_targets, "get_app_index", no_index)
    context = SystemTargetProvider().slot_context(snapshot)
    assert context.now == NOW and context.step == 7


def test_app_slot_uses_personal_aliases_from_a_lazy_catalog_snapshot(
    snapshot: ContextSnapshot,
    observed: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed.resolver = AppIndexResolver.build(
        AppIndexSnapshot(apps=INDEXED), entries=CATALOG, user_aliases={"мой браузер": "firefox"}
    )
    reads: list[bool] = []

    def index() -> SimpleNamespace:
        reads.append(True)
        return SimpleNamespace(resolver=lambda: observed.resolver)

    monkeypatch.setattr(fast_targets, "get_app_index", index)
    context = SystemTargetProvider().slot_context(snapshot)
    assert reads == []
    match = AppType().parse("мой браузер", context)
    assert match is not None and match.app_id == "firefox"
    assert match.target == INDEXED[1].target
    assert reads == [True]

    observed.resolver = AppIndexResolver.build(
        AppIndexSnapshot(apps=INDEXED), entries=CATALOG, user_aliases={"мой браузер": "chrome"}
    )
    assert AppType().parse("мой браузер", context) == match
    assert reads == [True]


def test_unknown_target_kind_is_empty(snapshot: ContextSnapshot) -> None:
    assert SystemTargetProvider().targets("unknown", "anything", snapshot) == ()
