"""Target recovery across application layouts, using the real registry and UI actions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from ayris.actions.registry import ActionRegistry
from ayris.actions.result import ActionResult
from ayris.actions.system import ui_tree
from ayris.actions.system.ocr_engines.base import OcrBlock, OcrText
from ayris.actions.system.windows import Rect, WindowRecord
from ayris.core.errors import ActionTargetError
from ayris.nlu.llm import agent
from ayris.nlu.llm.agent import (
    AgentOutcome,
    AgentStep,
    parse_ui_goals,
    run_agent,
    unresolved_failures,
)
from ayris.nlu.llm.base import LlmMessage, LlmResponse, LlmTool, LlmToolCall
from ayris.nlu.llm.tools import ActionReply, RegistryGateway


class Element:
    def __init__(
        self,
        name: str,
        role: int = 50000,
        *,
        x: int = 100,
        y: int = 200,
        value: str = "",
        section: str = "",
        enabled: bool = True,
        offscreen: bool = False,
        password: bool = False,
    ) -> None:
        self.CurrentName = name
        self.CurrentAutomationId = ""
        self.CurrentControlType = role
        self.CurrentLocalizedControlType = "кнопка"
        self.CurrentBoundingRectangle = Rect(x, y, x + 100, y + 30)
        self.CurrentValue = value
        self.CurrentIsPassword = password
        self.CurrentIsEnabled = enabled
        self.CurrentIsOffscreen = offscreen
        self.CurrentIsSelected = None
        self.section = section


class Elements:
    def __init__(self, *items: Element) -> None:
        self.items = items
        self.Length = len(items)

    def GetElement(self, index: int) -> Element:  # noqa: N802
        return self.items[index]

    def context(self, item: Element) -> str:
        return item.section


@pytest.fixture
def window(monkeypatch: pytest.MonkeyPatch) -> WindowRecord:
    win = WindowRecord(
        hwnd=42, title="Application", process="app", class_name="App", rect=Rect(0, 0, 1920, 1080)
    )
    monkeypatch.setattr(ui_tree, "_require_windows", lambda: None)
    monkeypatch.setattr(ui_tree, "_uia_apartment", nullcontext)
    monkeypatch.setattr(ui_tree, "_resolve_target_window", lambda _name: win)
    monkeypatch.setattr(ui_tree, "_ensure_window_ready", lambda _win: None)
    monkeypatch.setattr(
        ui_tree,
        "get_window_backend",
        lambda: SimpleNamespace(foreground=lambda: win.hwnd, describe=lambda _hwnd: win),
    )
    return win


@pytest.fixture
def gateway() -> Iterator[RegistryGateway]:
    registry = ActionRegistry(audit_enabled=lambda: False)
    registry.add(ui_tree.UiInspect)
    registry.add(ui_tree.UiClick)
    try:
        yield RegistryGateway(registry)
    finally:
        registry.shutdown()


def test_search_state_and_unnamed_controls_survive_a_large_tree(
    window: WindowRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    elements = Elements(
        *(Element(f"Item {i}", x=100, y=200 + i) for i in range(60)),
        Element("", 50004, value="po", section="Library", y=180),
        Element("×", y=180),
        Element("", 50004, value="do not expose", password=True, y=230),
    )
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: elements)
    first = ui_tree.UiInspect().run(ui_tree.UiInspect.Params(window="Application", limit=5))
    assert first.value is not None and 'value="po"' in first.value
    assert "do not expose" not in first.value
    assert first.data["next_offset"] == 5 and first.data["total"] == 63
    second = ui_tree.UiInspect().run(
        ui_tree.UiInspect.Params(window="Application", offset=5, limit=5)
    )
    assert first.data["snapshot"] == second.data["snapshot"]
    assert first.data["elements"] != second.data["elements"]
    edits = ui_tree.UiInspect().run(ui_tree.UiInspect.Params(control_type="edit"))
    assert edits.data["total"] == 2
    missing = ui_tree.UiInspect().run(ui_tree.UiInspect.Params(query="Absent"))
    assert missing.data["total"] == 0 and 'value="po"' in missing.value
    assert "do not expose" not in missing.value


@pytest.mark.parametrize(
    ("second_name", "model_first"),
    [(None, False), ("War Thunder", False), ("War Thonder", False), (None, True)],
)
def test_named_row_is_checked_before_search_or_pagination(
    window: WindowRecord,
    gateway: RegistryGateway,
    monkeypatch: pytest.MonkeyPatch,
    second_name: str | None,
    model_first: bool,
) -> None:
    clicks: list[tuple[int, int]] = []
    navigation = Element("БИБЛИОТЕКА", 50019, y=150)
    row = Element("War Thunder", 50029, y=500, section="Каталог")
    label = Element("War Thunder", 50020, y=500, section="Каталог / War Thunder")
    label.CurrentBoundingRectangle = Rect(120, 504, 182, 526)
    library = Elements(
        navigation,
        *(Element(f"Раздел {i}", y=200 + i) for i in range(25)),
        row,
        label,
        Element("War Thunder", 50005, offscreen=True),
        *([Element(second_name, 50029, y=550)] if second_name else []),
    )
    initial = Elements(navigation, *([Element("БИБЛИОТЕКА", 50019, y=180)] if model_first else []))
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: library if clicks else initial)

    def click(_action: ui_tree.MouseClick, params: ui_tree.MouseClick.Params) -> ActionResult[None]:
        assert params.x is not None and params.y is not None
        clicks.append((params.x, params.y))
        return ActionResult.done()

    monkeypatch.setattr(ui_tree.MouseClick, "run", click)
    goals = parse_ui_goals(("зайди в библиотеку", "кликни по игре вартандер"))
    model_calls: list[Sequence[LlmMessage]] = []
    reads: list[ActionReply] = []

    def execute(name: str, args: Mapping[str, object]) -> ActionReply:
        if name == "RunApp":
            return ActionReply(ok=True, data={"title": window.title, "window": {"hwnd": 42}})
        reply = gateway.run_action(name, args)
        if name == "UiInspect":
            reads.append(reply)
        return reply

    def complete(history: Sequence[LlmMessage], tools: Sequence[LlmTool]) -> LlmResponse:
        model_calls.append(history)
        if model_first and not clicks:
            option = reads[0].data["elements"][0]
            return LlmResponse(
                tool_calls=(
                    LlmToolCall(
                        "UiClick", {"name": option["name"], "element_id": option["element_id"]}
                    ),
                )
            )
        return LlmResponse(text="Какую строку выбрать?")

    result = run_agent(
        [],
        gateway.action_tools(),
        complete=complete,
        execute=execute,
        max_steps=3,
        app_open={"app": "Application"},
        ui_goals=goals,
    )
    assert len(reads) == 2
    assert all(item["name"] != "War Thunder" for item in reads[-1].data["elements"])
    if second_name:
        assert clicks == [(150, 165)]
        assert result.stop_reason == "incomplete"
        assert result.remaining == ("кликни по игре вартандер",)
        assert len(model_calls) == 1
    else:
        assert clicks == [(150, 165), (150, 515)]
        assert result.stop_reason == "answered" and not result.remaining
        assert len(model_calls) == int(model_first)


def test_click_without_a_window_change_leaves_navigation_pending(
    window: WindowRecord, gateway: RegistryGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent, "time", SimpleNamespace(sleep=lambda _seconds: None))
    tree = Elements(Element("Библиотека", 50019), Element("War Thunder", 50029, y=260))
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: tree)
    clicks: list[int | None] = []
    monkeypatch.setattr(
        ui_tree.MouseClick,
        "run",
        lambda _self, params: clicks.append(params.y) or ActionResult.done(),
    )

    def execute(name: str, args: Mapping[str, object]) -> ActionReply:
        if name == "RunApp":
            return ActionReply(
                ok=True, data={"title": window.title, "window": {"hwnd": window.hwnd}}
            )
        return gateway.run_action(name, args)

    phrases = ("зайди в библиотеку", "кликни по игре вартандер")
    result = run_agent(
        [],
        gateway.action_tools(),
        complete=lambda *_args: LlmResponse(text="Открыла библиотеку и игру."),
        execute=execute,
        max_steps=4,
        app_open={"app": window.title},
        ui_goals=parse_ui_goals(phrases),
    )
    assert result.stop_reason == "incomplete" and result.remaining == phrases
    assert clicks == [215]


def test_ocr_reads_an_owned_narrow_menu_outside_the_main_window(
    window: WindowRecord, gateway: RegistryGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    menu, unrelated = 43, 44
    bounds = Rect(1900, 160, 2040, 380)
    item = OcrBlock("Создать сеть", Rect(1930, 180, 2020, 200))
    captures: list[Rect] = []

    def read(rect: Rect) -> Rect:
        captures.append(rect)
        return rect

    monkeypatch.setattr(ui_tree.winapi, "enum_windows", lambda: [window.hwnd, menu, unrelated])
    monkeypatch.setattr(ui_tree.winapi, "is_window_visible", lambda _hwnd: True)
    monkeypatch.setattr(
        ui_tree.winapi, "window_is_owned_by", lambda hwnd, *_owner: hwnd in {window.hwnd, menu}
    )
    rectangles = {window.hwnd: window.rect, menu: bounds}
    monkeypatch.setattr(ui_tree.winapi, "extended_frame_bounds", rectangles.__getitem__)
    monkeypatch.setattr(ui_tree.winapi, "window_root_at", lambda _x, _y: menu)
    monkeypatch.setattr(ui_tree, "capture_rect", read)
    monkeypatch.setattr(
        ui_tree,
        "read_frame",
        lambda rect, **_kwargs: SimpleNamespace(
            text=OcrText(blocks=(item,) if rect == bounds else ())
        ),
    )

    result = gateway.run_action("UiInspect", {"window": window.title, "visual": True})
    assert result.ok and result.data["elements"][0]["name"] == item.text
    assert captures == [window.rect, bounds]


def test_ambiguous_diagnostics_reach_the_agent_and_an_id_selects_one_element(
    window: WindowRecord,
    gateway: RegistryGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    elements = Elements(
        Element("Open", x=100, section="News"),
        Element("Open", x=300, section="Library"),
        Element("Search", 50004, value="old", y=180),
    )
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: elements)
    clicks: list[tuple[int | None, int | None]] = []
    monkeypatch.setattr(
        ui_tree.MouseClick,
        "run",
        lambda _action, params: clicks.append((params.x, params.y)) or ActionResult.done(),
    )
    failed = gateway.run_action("UiClick", {"name": "Open", "window": "Application"})
    assert not failed.ok and failed.data["reason"] == "ambiguous"
    assert 'value="old"' in failed.for_agent
    assert "News" in failed.for_agent and "Library" in failed.for_agent and not clicks
    candidates = failed.data["candidates"]
    chosen = candidates[1]["element_id"]
    reply = gateway.run_action(
        "UiClick", {"name": "Open", "window": "Application", "element_id": chosen}
    )
    assert reply.ok and clicks == [(350, 215)]


def test_stale_id_does_not_click_a_replacement(
    window: WindowRecord,
    gateway: RegistryGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = Element("Open")
    reads: list[int] = []

    def read(win: WindowRecord) -> Elements:
        reads.append(win.hwnd)
        return Elements(item)

    monkeypatch.setattr(ui_tree, "_uia_elements", read)
    observation = gateway.run_action("UiInspect", {"window": "Application"})
    element_id = observation.data["elements"][0]["element_id"]
    item.CurrentBoundingRectangle = Rect(300, 200, 400, 230)
    monkeypatch.setattr(ui_tree.MouseClick, "run", lambda *_args: pytest.fail("stale input"))
    reply = gateway.run_action(
        "UiClick", {"name": "Open", "window": "Application", "element_id": element_id}
    )
    assert not reply.ok and reply.data["reason"] == "stale"
    assert reads == [window.hwnd, window.hwnd]


@pytest.mark.parametrize("change", ["disabled", "offscreen", "moved"])
def test_target_is_revalidated_after_focusing_the_window(
    window: WindowRecord,
    gateway: RegistryGateway,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    item = Element("Open")
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: Elements(item))
    observed = gateway.run_action("UiInspect", {"window": "Application"})
    element_id = observed.data["elements"][0]["element_id"]

    def focus(_win: WindowRecord) -> None:
        if change == "disabled":
            item.CurrentIsEnabled = False
        elif change == "offscreen":
            item.CurrentIsOffscreen = True
        else:
            item.CurrentBoundingRectangle = Rect(300, 200, 400, 230)

    monkeypatch.setattr(ui_tree, "_ensure_window_ready", focus)
    monkeypatch.setattr(ui_tree.MouseClick, "run", lambda *_args: pytest.fail("stale input"))
    result = gateway.run_action(
        "UiClick", {"window": "Application", "name": "Open", "element_id": element_id}
    )
    assert not result.ok and result.data["reason"] == "stale"


def test_reused_window_handle_does_not_receive_input(
    window: WindowRecord,
    gateway: RegistryGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: Elements(Element("Open")))
    replacement = WindowRecord(hwnd=window.hwnd, title=window.title, pid=123, rect=window.rect)
    monkeypatch.setattr(
        ui_tree,
        "get_window_backend",
        lambda: SimpleNamespace(foreground=lambda: window.hwnd, describe=lambda _hwnd: replacement),
    )
    monkeypatch.setattr(ui_tree.MouseClick, "run", lambda *_args: pytest.fail("reused handle"))
    result = gateway.run_action("UiClick", {"window": "Application", "name": "Open"})
    assert not result.ok


@pytest.mark.parametrize("enabled,offscreen", [(False, False), (True, True)])
def test_unavailable_duplicate_does_not_shadow_a_visible_target(
    window: WindowRecord,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    offscreen: bool,
) -> None:
    visible = Element("Open", x=300)
    elements = Elements(Element("Open", enabled=enabled, offscreen=offscreen), visible)
    match, _ = ui_tree._find_matching_element(elements, window, "open", "open", "", set())
    assert match is visible


@pytest.mark.parametrize(
    "app,section,target",
    [
        ("Steam", "Библиотека", "Blender"),
        ("Каталог", "Документы", "Отчёт"),
        ("Мессенджер", "Каналы", "Общий"),
    ],
)
def test_lookup_failure_replans_from_search_state_in_any_application(
    window: WindowRecord,
    gateway: RegistryGateway,
    monkeypatch: pytest.MonkeyPatch,
    app: str,
    section: str,
    target: str,
) -> None:
    search = Element("Поиск", 50004, value="po", section=section, y=170)
    target_item = Element(target, x=300, section=section)
    news = Element(target, 50020, x=100, section="Новости")
    state = [Elements(search, news, target_item)]
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: state[0])
    effects: list[str] = []
    monkeypatch.setattr(
        ui_tree.MouseClick,
        "run",
        lambda _action, params: effects.append("search" if params.x == 150 else "target")
        or ActionResult.done(),
    )
    responses: list[LlmResponse] = []
    observed: list[tuple[LlmMessage, ...]] = []

    def tool(tool_name: str, **args: Any) -> LlmResponse:
        return LlmResponse(tool_calls=(LlmToolCall(tool_name, args),))

    def complete(history: Sequence[LlmMessage], _tools: Sequence[LlmTool]) -> LlmResponse:
        observed.append(tuple(history))
        if len(observed) == 1:
            return tool("UiClick", name=target, window=app)
        if len(observed) == 2:
            text = " ".join(message.content for message in history)
            assert 'value="po"' in text and "Перепланируй" in text
            row = ui_tree._observe_element(search, state[0], window)
            responses.extend(
                [
                    tool("KeyPress", combo="ctrl+a"),
                    tool("KeyPress", combo="backspace"),
                    tool("UiInspect", window=app),
                    tool(
                        "UiClick", name=target, window=app, control_type="button", context=section
                    ),
                    tool("UiInspect", window=app),
                    LlmResponse(text="Открыла нужный раздел."),
                ]
            )
            return tool("UiClick", name="Поиск", window=app, element_id=row.element_id)
        return responses.pop(0)

    def execute(name: str, args: Mapping[str, object]) -> ActionReply:
        if name == "KeyPress":
            effects.append(str(args["combo"]))
            if args["combo"] == "backspace":
                search.CurrentValue = ""
                state[0] = Elements(search, target_item)
            return ActionReply(ok=True)
        return gateway.run_action(name, args)

    outcome = run_agent(
        [LlmMessage.user("Открой нужный объект")],
        gateway.action_tools(),
        complete=complete,
        execute=execute,
        max_steps=12,
    )
    assert outcome.stop_reason == "answered"
    assert [step.tool for step in outcome.steps[:2]] == ["UiClick", "UiInspect"]
    assert effects == ["search", "ctrl+a", "backspace", "target"]
    assert not unresolved_failures(outcome)


def test_error_data_contains_only_plain_observations(window: WindowRecord) -> None:
    elements = Elements(Element("Open"), Element("Open", x=300))
    with pytest.raises(ActionTargetError) as exc:
        ui_tree._find_matching_element(elements, window, "open", "open", "", set())
    assert all(isinstance(row, dict) for row in exc.value.data["candidates"])


def test_target_recovery_does_not_hide_a_refusal_or_another_window() -> None:
    target = AgentStep(
        "UiClick",
        {"name": "Open", "window": "A"},
        False,
        "missing",
        window_hwnd=1,
        error_reason="ambiguous",
    )
    other = AgentStep(
        "UiClick",
        {"name": "Open", "window": "A", "element_id": "id"},
        True,
        "clicked",
        window_hwnd=2,
    )
    refusal = AgentStep("DeleteFile", {"path": "a"}, False, "denied")
    outcome = AgentOutcome("Done", (target, refusal, other), "answered")
    assert unresolved_failures(outcome) == (target, refusal)


def test_observed_latin_name_recovers_the_same_cyrillic_target() -> None:
    failed = AgentStep(
        "UiClick",
        {"name": "блендер", "window": "Steam"},
        False,
        "Не нашла",
        window_hwnd=42,
        error_reason="not_found",
    )
    recovered = AgentStep(
        "UiClick",
        {"name": "Blender", "window": "Steam", "element_id": "observed"},
        True,
        "Нажала",
        window_hwnd=42,
    )
    assert not unresolved_failures(AgentOutcome("Открыла", (failed, recovered), "answered"))


def test_unchanged_observations_and_other_windows_do_not_reset_failure_budget() -> None:
    replies = [
        ActionReply(ok=False, data={"reason": "ambiguous", "snapshot": "same"}),
        ActionReply(ok=True, content="page one", data={"snapshot": "same"}),
        ActionReply(ok=True, content="page two", data={"snapshot": "same"}),
        ActionReply(ok=True, content="other window", data={"snapshot": "changed"}),
    ]
    calls: list[str] = []
    responses = [
        LlmToolCall("UiClick", {"name": "Open", "window": "A"}),
        LlmToolCall("UiInspect", {"window": "A", "query": "Open"}),
        LlmToolCall("UiInspect", {"window": "B"}),
        LlmToolCall("UiClick", {"name": "Open", "window": "A"}),
        LlmToolCall("UiClick", {"name": "Open", "window": "A"}),
    ]

    def execute(name: str, args: Mapping[str, object]) -> ActionReply:
        calls.append(name)
        return replies.pop(0)

    outcome = run_agent(
        [],
        [LlmTool("UiInspect")],
        complete=lambda _history, _tools: LlmResponse(tool_calls=(responses.pop(0),)),
        execute=execute,
        max_steps=8,
    )
    assert outcome.stop_reason == "stalled"
    assert calls == ["UiClick", "UiInspect", "UiInspect", "UiInspect"]


def test_recovery_observation_timeout_stops_immediately() -> None:
    calls: list[str] = []

    def execute(name: str, args: Mapping[str, object]) -> ActionReply:
        calls.append(name)
        return (
            ActionReply(ok=False, data={"reason": "ambiguous"})
            if name == "UiClick"
            else ActionReply(ok=False, spoken="Окно не ответило", timed_out=True)
        )

    outcome = run_agent(
        [],
        [LlmTool("UiInspect")],
        complete=lambda _history, _tools: LlmResponse(
            tool_calls=(LlmToolCall("UiClick", {"name": "Open", "window": "A"}),)
        ),
        execute=execute,
        max_steps=8,
    )
    assert outcome.stop_reason == "timeout"
    assert calls == ["UiClick", "UiInspect"]


def test_successful_click_is_observed_before_the_model_can_answer() -> None:
    calls: list[str] = []
    responses = [
        LlmResponse(tool_calls=(LlmToolCall("UiClick", {"name": "Open", "window": "A"}),)),
        LlmResponse(text="Открыл нужный раздел."),
    ]

    def execute(name: str, args: Mapping[str, object]) -> ActionReply:
        calls.append(name)
        if name == "UiClick":
            return ActionReply(ok=True, data={"clicked": True})
        assert args == {"window": "A", "query": ""}
        return ActionReply(ok=True, content="Открыт нужный раздел", data={"snapshot": "new"})

    def complete(history: Sequence[LlmMessage], tools: Sequence[LlmTool]) -> LlmResponse:
        if len(responses) == 1:
            assert "Открыт нужный раздел" in " ".join(item.content for item in history)
        return responses.pop(0)

    result = run_agent([], [LlmTool("UiInspect")], complete=complete, execute=execute, max_steps=2)
    assert result.stop_reason == "answered" and calls == ["UiClick", "UiInspect"]


def test_post_click_observation_respects_timeout() -> None:
    calls: list[str] = []

    def execute(name: str, args: Mapping[str, object]) -> ActionReply:
        calls.append(name)
        return (
            ActionReply(ok=True, data={"clicked": True})
            if name == "UiClick"
            else ActionReply(ok=False, timed_out=True, spoken="Окно не ответило.")
        )

    result = run_agent(
        [],
        [LlmTool("UiInspect")],
        complete=lambda _history, _tools: LlmResponse(
            tool_calls=(LlmToolCall("UiClick", {"name": "Open", "window": "A"}),)
        ),
        execute=execute,
        max_steps=2,
    )
    assert result.stop_reason == "timeout" and calls == ["UiClick", "UiInspect"]


@pytest.mark.parametrize(
    ("extra_args", "changed", "refresh"),
    [
        ({}, True, False),
        ({"query": "Следующая вкладка"}, True, True),
        ({"offset": 20}, True, True),
        ({"window": "Другое окно"}, True, True),
        ({}, False, True),
    ],
)
def test_reuse_only_the_matching_post_click_observation(
    extra_args: dict[str, object], changed: bool, refresh: bool
) -> None:
    calls: list[str] = []
    target = {"window": "Редактор"}
    responses = iter(
        [
            LlmResponse(tool_calls=(LlmToolCall("UiInspect", target),)),
            LlmResponse(tool_calls=(LlmToolCall("UiClick", {**target, "name": "Вкладка"}),)),
            LlmResponse(tool_calls=(LlmToolCall("UiInspect", {**target, **extra_args}),)),
            LlmResponse(text="Открыла вкладку."),
        ]
    )

    def execute(name: str, _args: Mapping[str, object]) -> ActionReply:
        calls.append(name)
        window = {"hwnd": 42, "pid": 17}
        if name == "UiClick":
            return ActionReply(ok=True, data={"clicked": True, "window": window})
        after_click = changed and "UiClick" in calls
        snapshot = "after" if after_click else "before"
        return ActionReply(
            ok=True, content="Состояние окна", data={"snapshot": snapshot, "window": window}
        )

    result = run_agent(
        [],
        [LlmTool("UiInspect"), LlmTool("UiClick")],
        complete=lambda *_args: next(responses),
        execute=execute,
        max_steps=4,
    )
    assert result.stop_reason == "answered"
    assert calls == ["UiInspect", "UiClick", "UiInspect"] + (["UiInspect"] if refresh else [])
