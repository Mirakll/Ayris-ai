"""Tests for automated resolution and execution of open app/site commands."""

from __future__ import annotations

from pathlib import PureWindowsPath
from typing import TYPE_CHECKING

import pytest

from ayris.actions.registry import ActionRegistry
from ayris.actions.system import files
from ayris.actions.system.app_index import (
    AppIndex,
    IndexedApp,
    IndexSource,
)
from ayris.actions.system.apps import AppLauncher
from ayris.actions.system.browser import RecordingOpener, set_opener
from ayris.actions.system.windows import WindowBackend, WindowRecord
from ayris.core.config import FilesActionsConfig
from ayris.core.events import EventBus
from ayris.core.pipeline import Pipeline
from ayris.core.state import StateMachine
from ayris.nlu.llm.tools import ActionReply, RegistryGateway, parse_image_search, parse_open_target

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from ayris.actions.system.apps import LaunchRequest


class ObservedLaunchBackend(AppLauncher, WindowBackend):
    """Запуск виден в окнах и процессах только после вызова launch."""

    def __init__(self) -> None:
        self.launched: list[str] = []
        self.windows: list[WindowRecord] = []

    def launch(self, request: LaunchRequest) -> int:
        self.launched.append(request.command_ru)
        pid = 12345 + len(self.launched)
        self.windows.insert(
            0,
            WindowRecord(
                hwnd=1000 + len(self.launched),
                pid=pid,
                title=request.name,
                process=PureWindowsPath(request.target).with_suffix(".exe").name,
            ),
        )
        return pid

    def running(self, pid: int) -> bool:
        return any(record.pid == pid for record in self.windows)

    def list_windows(self) -> list[WindowRecord]:
        return list(self.windows)

    def describe(self, hwnd: int) -> WindowRecord | None:
        return next((record for record in self.windows if record.hwnd == hwnd), None)

    def foreground(self) -> int:
        return self.windows[0].hwnd if self.windows else 0


@pytest.fixture
def launch_backend(monkeypatch: pytest.MonkeyPatch) -> ObservedLaunchBackend:
    backend = ObservedLaunchBackend()
    monkeypatch.setattr("ayris.actions.system.apps._launcher", backend)
    monkeypatch.setattr("ayris.actions.system.windows._backend", backend)
    monkeypatch.setattr("ayris.actions.system.apps._LAUNCH_WINDOW_POLLS", 1)
    return backend


@pytest.fixture
def app_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch_backend: ObservedLaunchBackend
) -> Iterator[Callable[[list[IndexedApp]], Pipeline]]:
    bus = EventBus()
    pipeline = Pipeline(bus=bus, state=StateMachine(bus))
    registry = ActionRegistry(audit_enabled=lambda: False)
    registry.discover()
    pipeline.set_gateway(RegistryGateway(registry))
    indexes: list[AppIndex] = []

    def configured(apps: list[IndexedApp]) -> Pipeline:
        index = AppIndex(scanner=lambda: apps, cache_path=tmp_path / "app_index.json")
        indexes.append(index)
        index.refresh_now()
        monkeypatch.setattr("ayris.actions.system.app_index._index", index)
        return pipeline

    try:
        yield configured
    finally:
        registry.shutdown()
        for index in indexes:
            index.close()


@pytest.mark.parametrize(
    "utterance",
    ["айрис", "айрит", "айрист", "айрыс", "айлис", "хайрис", "хайлис", "айлиса", "Ayris", "привет"],
)
def test_address_never_reaches_app_or_website_lookup(
    utterance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*args: object) -> None:
        pytest.fail("Обращение попало в поиск приложения или сайта")

    monkeypatch.setattr("ayris.actions.system.app_index.get_app_index", unexpected)
    monkeypatch.setattr("ayris.nlu.llm.tools.resolve_web_url", unexpected)
    registry = ActionRegistry(audit_enabled=lambda: False)
    try:
        assert RegistryGateway(registry).open_target(utterance) is None
    finally:
        registry.shutdown()


def test_explicit_open_ayris_still_resolves_the_installed_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = AppIndex(
        scanner=lambda: [
            IndexedApp(name="Ayris", target=r"C:\Ayris\Ayris.exe", source=IndexSource.START_MENU)
        ],
        cache_path=tmp_path / "apps.json",
    )
    index.refresh_now()
    monkeypatch.setattr("ayris.actions.system.app_index.get_app_index", lambda: index)
    calls: list[tuple[str, object]] = []
    registry = ActionRegistry(audit_enabled=lambda: False)
    gateway = RegistryGateway(registry)

    def run(name: str, params: object, **kwargs: object) -> ActionReply:
        calls.append((name, params))
        return ActionReply(ok=True, spoken="Ayris открыта.")

    monkeypatch.setattr(gateway, "run_action", run)
    try:
        reply = gateway.open_target("открой Ayris")
        assert reply is not None and reply.ok
        assert [name for name, _params in calls] == ["RunApp"]
    finally:
        registry.shutdown()


def test_parse_open_target() -> None:
    assert parse_open_target("открой блендер") == (None, "блендер")
    assert parse_open_target("привет открой блендер") == (None, "блендер")
    assert parse_open_target("запусти блендер") == (None, "блендер")
    assert parse_open_target("запусти ютуб") == (None, "ютуб")
    assert parse_open_target("айрис открой ка мне блендер") == (None, "блендер")
    assert parse_open_target("айрис открой-ка мне блендер") == (None, "блендер")
    assert parse_open_target("открой мне мой любимый блендер") == (None, "блендер")
    assert parse_open_target("открой мне мой любимый сайт тикток") == ("site", "тикток")
    assert parse_open_target("пожалуйста запусти приложение калькулятор") == ("app", "калькулятор")
    assert parse_open_target("открой сайт тикток") == ("site", "тикток")
    assert parse_open_target("открой в браузере сайт тикток") == ("site", "тикток")
    assert parse_open_target("открой ютуб") == (None, "ютуб")
    assert parse_open_target("запусти сайт https://ya.ru") == ("site", "https://ya.ru")
    assert parse_open_target("открой 7-zip") == (None, "7-zip")
    assert parse_open_target("открой visual studio code") == (None, "visual studio code")
    assert parse_open_target("запусти counter-strike 2") == (None, "counter-strike 2")
    assert parse_open_target("открой vk-video.ru") == (None, "vk-video.ru")
    # Hesitations and phonetic variations
    assert parse_open_target("айрис аткрой эээээ блендер") == (None, "блендер")
    assert parse_open_target("открой эээ блендер") == (None, "блендер")
    assert parse_open_target("запусьти блендер") == (None, "блендер")
    assert parse_open_target("пакажи ютуб") == (None, "ютуб")
    assert parse_open_target("вруби ка мне мой любимый спотифай") == (None, "спотифай")
    assert parse_open_target("слушай айрис запусти пожалуйста эээ тикток") == (None, "тикток")
    assert parse_open_target("какая сейчас погода") is None
    assert parse_open_target("сколько времени") is None
    assert parse_open_target("открой") is None
    # Compound commands: truncate subsequent actions and resolve the primary open target
    assert parse_open_target("открой приложение забор и зайди в любой голосовой канал справа") == (
        "app",
        "забор",
    )
    assert parse_open_target("открой блокнот и напиши привет") == (None, "блокнот")
    compound = "открой приложение забор зайди во вкладку друзья найди человека и напиши привет"
    assert parse_open_target(compound) == ("app", "забор")
    assert parse_open_target("открой приложение забор зайди во вкладку друзья") == (
        "app",
        "забор",
    )
    assert parse_open_target("открой забор на рабочем столе зайди во вкладку друзья") == (
        "desktop",
        "забор",
    )
    assert parse_open_target("открой приложение забор найди ссылку в браузере") == (
        "app",
        "забор",
    )
    assert parse_open_target("запусти стим, запусти кс2") == (None, "стим")
    assert parse_open_target("блокнот и напиши привет") is None
    # Targets with 'и' that are NOT followed by action verbs
    assert parse_open_target("открой герои меча и магии") == (None, "герои меча и магии")
    assert parse_open_target("открой война и мир") == (None, "война и мир")
    assert parse_open_target("открой забор") == (None, "забор")
    assert parse_open_target("открой приложение забор") == ("app", "забор")


@pytest.mark.parametrize(
    ("utterance", "action"),
    [
        ("открой стим", "RunApp"),
        ("открой приложение стим", "RunApp"),
        ("открой стим в браузере", "OpenURL"),
        ("открой в браузере стим", "OpenURL"),
        ("открой сайт стим", "OpenURL"),
    ],
)
def test_installed_app_wins_unless_browser_is_explicit(
    utterance: str, action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = AppIndex(
        scanner=lambda: [
            IndexedApp(name="Steam", target=r"C:\Steam\steam.exe", source=IndexSource.START_MENU)
        ],
        cache_path=tmp_path / "apps.json",
    )
    index.refresh_now()
    monkeypatch.setattr("ayris.actions.system.app_index.get_app_index", lambda: index)
    web_queries: list[str] = []

    def resolve_web(target: str) -> str:
        web_queries.append(target)
        return "https://store.steampowered.com"

    monkeypatch.setattr("ayris.nlu.llm.tools.resolve_web_url", resolve_web)
    calls: list[tuple[str, object]] = []
    registry = ActionRegistry(audit_enabled=lambda: False)
    gateway = RegistryGateway(registry)

    def run(name: str, params: object, **kwargs: object) -> ActionReply:
        calls.append((name, params))
        return ActionReply(ok=True, spoken="Открыла.")

    monkeypatch.setattr(gateway, "run_action", run)
    try:
        reply = gateway.open_target(utterance)
        assert reply is not None and reply.ok
        assert [name for name, _params in calls] == [action]
        assert web_queries == ([] if action == "RunApp" else ["стим"])
    finally:
        registry.shutdown()


@pytest.mark.parametrize(
    ("utterance", "query"),
    [
        ("открой фотографии котов", "котов"),
        ("покажи мне картинки белых котов", "белых котов"),
        ("найди фото Байкала в браузере", "Байкала"),
        ("покажи изображения космоса в интернете", "космоса"),
        ("открой приложение фотографии", None),
        ("открой фотографии", None),
        ("покажи картинки котов и сохрани их", None),
    ],
)
def test_image_requests_preserve_the_subject(utterance: str, query: str | None) -> None:
    assert parse_image_search(utterance) == query


def test_images_route_to_image_search(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = ActionRegistry(audit_enabled=lambda: False)
    gateway = RegistryGateway(registry)
    calls: list[tuple[str, object]] = []

    def run(name: str, params: object, **kwargs: object) -> ActionReply:
        calls.append((name, params))
        return ActionReply(ok=True, spoken="Открыла картинки.")

    monkeypatch.setattr(gateway, "run_action", run)
    try:
        reply = gateway.open_target("открой фотографии котов")
        assert reply is not None and reply.ok
        assert calls == [("SearchWeb", {"query": "котов", "mode": "images"})]
    finally:
        registry.shutdown()


def test_pipeline_open_app_transliteration_and_launch(
    app_pipeline: Callable[[list[IndexedApp]], Pipeline], launch_backend: ObservedLaunchBackend
) -> None:
    # Set up index with Blender on desktop, using isolated cache_path
    blender_app = IndexedApp(
        name="Blender",
        target=r"C:\Users\Test\Desktop\Blender.lnk",
        source=IndexSource.START_MENU,
    )
    pipeline = app_pipeline([blender_app])

    # Test "привет открой блендер"
    res1 = pipeline.run_text("привет открой блендер")
    assert res1.ok is True
    assert "Blender" in res1.spoken
    assert len(launch_backend.launched) == 1

    # Test "айрис открой ка мне блендер"
    res2 = pipeline.run_text("айрис открой ка мне блендер")
    assert res2.ok is True
    assert "Blender" in res2.spoken
    assert len(launch_backend.launched) == 2

    # Test "открой мне мой любимый блендер"
    res3 = pipeline.run_text("открой мне мой любимый блендер")
    assert res3.ok is True
    assert "Blender" in res3.spoken
    assert len(launch_backend.launched) == 3


def test_pipeline_multi_word_digits_hyphens(
    app_pipeline: Callable[[list[IndexedApp]], Pipeline],
) -> None:
    app_7zip = IndexedApp(
        name="7-Zip",
        target=r"C:\Program Files\7-Zip\7zFM.exe",
        source=IndexSource.START_MENU,
        executable="7zFM.exe",
    )
    app_vscode = IndexedApp(
        name="Visual Studio Code",
        target=r"C:\VSCode\code.exe",
        source=IndexSource.START_MENU,
        executable="code.exe",
    )
    app_cs2 = IndexedApp(
        name="Counter-Strike 2",
        target=r"C:\Steam\cs2.exe",
        source=IndexSource.START_MENU,
        executable="cs2.exe",
    )
    pipeline = app_pipeline([app_7zip, app_vscode, app_cs2])

    # 1. "открой 7-zip"
    res1 = pipeline.run_text("открой 7-zip")
    assert res1.ok is True
    assert "7-Zip" in res1.spoken

    # 2. "открой 7 зип"
    res2 = pipeline.run_text("открой 7 зип")
    assert res2.ok is True
    assert "7-Zip" in res2.spoken

    # 3. "запусти visual studio code"
    res3 = pipeline.run_text("запусти visual studio code")
    assert res3.ok is True
    assert "Visual Studio Code" in res3.spoken

    # 4. Shortened multi-word prefix: "открой visual studio"
    res4 = pipeline.run_text("открой visual studio")
    assert res4.ok is True
    assert "Visual Studio Code" in res4.spoken

    # 5. Transliterated shortened prefix: "открой вижуал студио"
    res5 = pipeline.run_text("открой вижуал студио")
    assert res5.ok is True
    assert "Visual Studio Code" in res5.spoken

    # 6. "открой counter-strike 2"
    res6 = pipeline.run_text("открой counter-strike 2")
    assert res6.ok is True
    assert "Counter-Strike 2" in res6.spoken

    # 7. Shortened acronym with number: "запусти кс 2"
    res7 = pipeline.run_text("запусти кс 2")
    assert res7.ok is True
    assert "Counter-Strike 2" in res7.spoken


def test_pipeline_open_site_youtube_and_tiktok() -> None:
    bus = EventBus()
    state = StateMachine(bus)
    pipeline = Pipeline(bus=bus, state=state)

    registry = ActionRegistry()
    registry.discover()
    gateway = RegistryGateway(registry)
    pipeline.set_gateway(gateway)

    opener = RecordingOpener()
    set_opener(opener)

    res_tiktok = pipeline.run_text("открой тикток")
    assert res_tiktok.ok is True
    assert "tiktok.com" in res_tiktok.spoken
    assert any("tiktok.com" in r.url for r in opener.requests)

    res_youtube = pipeline.run_text("запусти ютуб")
    assert res_youtube.ok is True
    assert "youtube.com" in res_youtube.spoken
    assert any("youtube.com" in r.url for r in opener.requests)

    # Site with hyphen and domain
    res_domain = pipeline.run_text("открой vk-video.ru")
    assert res_domain.ok is True
    assert "vk-video.ru" in res_domain.spoken
    assert any("vk-video.ru" in r.url for r in opener.requests)

    # Creative / 3D web platform
    res_sketchfab = pipeline.run_text("открой скетчфаб")
    assert res_sketchfab.ok is True
    assert "sketchfab.com" in res_sketchfab.spoken
    assert any("sketchfab.com" in r.url for r in opener.requests)


def test_pipeline_non_app_non_site_falls_through_to_chat() -> None:
    bus = EventBus()
    state = StateMachine(bus)
    pipeline = Pipeline(bus=bus, state=state)

    registry = ActionRegistry()
    registry.discover()
    gateway = RegistryGateway(registry)
    pipeline.set_gateway(gateway)

    # "открой окно" has no app called "окно" and is not a site -> falls through
    # to chatTurn, which reports LLM not configured since no model is set.
    res = pipeline.run_text("открой окно")
    assert res.ok is False
    assert res.error == "llm not configured"


def test_pipeline_compound_open_app_launches_with_guidance(
    app_pipeline: Callable[[list[IndexedApp]], Pipeline], launch_backend: ObservedLaunchBackend
) -> None:
    zabor_app = IndexedApp(
        name="ZABOR",
        target=r"C:\ProgramData\ZABOR.lnk",
        source=IndexSource.START_MENU,
    )
    pipeline = app_pipeline([zabor_app])

    res = pipeline.run_text("открой приложение забор и зайди в любой голосовой канал")
    assert res.ok is True
    assert len(launch_backend.launched) == 1
    assert "ZABOR" in launch_backend.launched[0]
    assert "ZABOR" in res.spoken
    assert "К действию внутри программы перейдите в приложении" in res.spoken


def test_open_folder_and_create_file_preserves_existing_content_on_repeat(
    app_pipeline: Callable[[list[IndexedApp]], Pipeline],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "Документы проекта"
    folder.mkdir()
    entry = folder / "заметка.txt"
    opened: list[tuple[str, bool]] = []
    monkeypatch.setattr(files, "_config", lambda: FilesActionsConfig(allowed_dirs=[str(tmp_path)]))
    monkeypatch.setattr(files, "_backend", files.RealFileSystem())
    monkeypatch.setattr(
        files.RealFileSystem,
        "open_folder",
        lambda _self, path: opened.append((path, entry.exists())),
    )
    pipeline = app_pipeline([])
    command = f"открой папку «{folder.as_posix()}» и создай там текстовый файл заметка"

    assert pipeline.run_text(command).ok
    assert entry.read_text(encoding="utf-8") == ""
    entry.write_text("Моя заметка", encoding="utf-8")
    repeated = pipeline.run_text(command)
    assert not repeated.ok and "уже есть" in repeated.spoken
    assert entry.read_text(encoding="utf-8") == "Моя заметка"
    assert opened == [(str(folder), False), (str(folder), True)]


def test_desktop_open_uses_current_shortcuts_without_web_fallback(
    app_pipeline: Callable[[list[IndexedApp]], Pipeline],
    launch_backend: ObservedLaunchBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = app_pipeline([])
    monkeypatch.setattr(Pipeline, "_agent_enabled", lambda _pipeline: True)
    monkeypatch.setattr("ayris.actions.system.app_index._desktop_dirs", lambda: (tmp_path,))

    def unexpected(_query: str) -> str:
        pytest.fail("Запрос на открытие ярлыка отправлен в браузер")

    monkeypatch.setattr("ayris.nlu.llm.tools.resolve_web_url", unexpected)
    (tmp_path / "Millida Launcher.lnk").touch()
    (tmp_path / "Stellaris.lnk").touch()

    for phrase, filename in (
        ("открой мелида лаунчер на рабочем столе", "Millida Launcher.lnk"),
        ("открой милиду на рабочем столе", "Millida Launcher.lnk"),
        ("запусти с рабочего стола ярлык стелларис", "Stellaris.lnk"),
    ):
        result = pipeline.run_text(phrase)
        assert result.ok
        assert launch_backend.launched[-1] == str(tmp_path / filename)
    missing = pipeline.run_text("открой несуществующий ярлык на рабочем столе")
    assert not missing.ok
    assert "На рабочем столе не нашла" in missing.spoken
    assert len(launch_backend.launched) == 3


def test_steam_library_opens_without_ui_agent(
    app_pipeline: Callable[[list[IndexedApp]], Pipeline],
    launch_backend: ObservedLaunchBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = app_pipeline([])
    monkeypatch.setattr(Pipeline, "_agent_enabled", lambda _pipeline: True)
    urls: list[str] = []

    def open_uri(uri: str) -> int:
        urls.append(uri)
        return 0

    monkeypatch.setattr("ayris.utils.winapi.shell_execute", open_uri)
    assert pipeline.run_text("Открой Steam и зайди в библиотеку").ok
    assert urls == ["steam://open/library"]
    assert not launch_backend.launched
