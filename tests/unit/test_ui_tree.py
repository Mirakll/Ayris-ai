"""Unit tests for ui_tree.py safety controls and window-closing prevention."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ayris.actions.base import ActionError
from ayris.actions.registry import ActionRegistry
from ayris.actions.result import ActionResult
from ayris.actions.system import ui_tree
from ayris.actions.system.ui_tree import (
    UiClick,
    UiInspect,
    _find_matching_element,
    _is_window_titlebar_control,
    _observe_element,
)
from ayris.actions.system.windows import Rect, WindowRecord


class MockRect:
    def __init__(self, left: int, top: int, right: int, bottom: int) -> None:
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom


class MockElement:
    def __init__(
        self,
        name: str = "",
        auto_id: str = "",
        rect: MockRect | None = None,
        control_type: str = "кнопка",
    ) -> None:
        self.CurrentName = name
        self.CurrentAutomationId = auto_id
        self.CurrentBoundingRectangle = rect or MockRect(100, 100, 200, 140)
        self.CurrentLocalizedControlType = control_type


class MockElementArray:
    def __init__(self, items: list[MockElement]) -> None:
        self.items = items
        self.Length = len(items)

    def GetElement(self, index: int) -> MockElement:  # noqa: N802 — COM interface
        return self.items[index]


@pytest.fixture
def test_window() -> WindowRecord:
    return WindowRecord(
        hwnd=456,
        title="TestApp",
        process="testapp",
        class_name="TestClass",
        rect=Rect(left=0, top=0, right=1920, bottom=1080),
    )


def test_is_window_titlebar_control_by_autoid(test_window: WindowRecord) -> None:
    for auto_id in ("Close", "Minimize", "titlebar-close"):
        element = MockElement(auto_id=auto_id)
        row = _observe_element(element, None, test_window)
        assert _is_window_titlebar_control(row, test_window)


def test_is_window_titlebar_control_by_geometry(test_window: WindowRecord) -> None:
    el_corner = MockElement(rect=MockRect(1890, 5, 1920, 35))
    corner = _observe_element(el_corner, None, test_window)
    assert _is_window_titlebar_control(corner, test_window)
    el_content = MockElement(name="Кнопка", rect=MockRect(500, 500, 650, 540))
    content = _observe_element(el_content, None, test_window)
    assert not _is_window_titlebar_control(content, test_window)


def test_is_window_titlebar_control_close_glyph(test_window: WindowRecord) -> None:
    for name in ("✕", "Закрыть"):
        item = _observe_element(
            MockElement(name, rect=MockRect(300, 12, 330, 38)), None, test_window
        )
        assert _is_window_titlebar_control(item, test_window)


def test_find_matching_element_skips_titlebar(test_window: WindowRecord) -> None:
    titlebar_close = MockElement(name="Закрыть", auto_id="Close", rect=MockRect(1880, 0, 1920, 32))
    content_btn = MockElement(
        name="Друзья", auto_id="btn_friends", rect=MockRect(300, 400, 400, 440)
    )
    items = MockElementArray([titlebar_close, content_btn])

    match, row = _find_matching_element(items, test_window, "друзья", "druzya", "друзья", set())
    assert match is content_btn and row is not None
    assert row.name == "Друзья" and row.center == (350, 420)
    assert _find_matching_element(items, test_window, "закрыть", "zakryt", "закрыть", set()) == (
        None,
        None,
    )


def test_uiclick_rejects_closing_window() -> None:
    action = UiClick()
    with pytest.raises(ActionError) as exc_info:
        action.run(UiClick.Params(name="закрыть", window="TestApp"))
    assert "CloseApp" in str(exc_info.value) or "CloseApp" in exc_info.value.user_message


@pytest.fixture
def ui_window(test_window: WindowRecord, monkeypatch: pytest.MonkeyPatch) -> WindowRecord:
    monkeypatch.setattr(ui_tree, "_require_windows", lambda: None)
    monkeypatch.setattr(ui_tree, "_uia_apartment", nullcontext)
    monkeypatch.setattr(ui_tree, "_resolve_target_window", lambda _name: test_window)
    return test_window


def test_exact_name_beats_a_substring_and_synonym(ui_window: WindowRecord) -> None:
    exact = MockElement("Друзья", rect=MockRect(300, 400, 400, 440))
    elements = MockElementArray(
        [
            MockElement("Добавить в друзья"),
            MockElement("Friends"),
            exact,
        ]
    )
    match, row = _find_matching_element(
        elements, ui_window, "друзья", "druzya", "друзья", {"friends"}
    )
    assert match is exact and row is not None
    assert row.center == (350, 420) and row.name == "Друзья"


def test_inspection_uses_cached_tree_and_preserves_parent_context(
    ui_window: WindowRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = SimpleNamespace(
        CachedName="Друзья",
        CachedAutomationId="friends",
        CachedControlType=50019,
        CachedBoundingRectangle=Rect(200, 300, 400, 340),
        CachedIsEnabled=True,
        CachedIsOffscreen=False,
        GetCachedPropertyValue=lambda _property_id: (5, 42),
        GetCachedPropertyValueEx=lambda *_args: True,
        GetCachedChildren=lambda: None,
    )
    root = SimpleNamespace(
        CachedIsControlElement=True,
        CachedName="Раздел",
        GetCachedChildren=lambda: MockElementArray([item]),
    )
    elements = ui_tree._UiaElements(
        SimpleNamespace(RawViewWalker=None),
        root,
        cached=ui_tree._cached_descendants(root),
    )
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: elements)
    result = UiInspect().run(UiInspect.Params(control_type="tabitem"))
    (row,) = result.data["elements"]
    assert row["name"] == "Друзья"
    assert row["context"] == "Раздел"
    assert row["selected"] is True


def test_ambiguous_buttons_never_focus_or_click(
    ui_window: WindowRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    elements = MockElementArray(
        [
            MockElement("Играть", rect=MockRect(100, 200, 200, 240)),
            MockElement("Играть", rect=MockRect(300, 400, 400, 440)),
        ]
    )
    monkeypatch.setattr(ui_tree, "_uia_elements", lambda _win: elements)
    monkeypatch.setattr(
        ui_tree,
        "_ensure_window_ready",
        lambda _win: pytest.fail("Неоднозначный элемент захватил фокус"),
    )
    monkeypatch.setattr(
        ui_tree.MouseClick, "run", lambda *_args: pytest.fail("Неоднозначный элемент вызвал клик")
    )
    with pytest.raises(ActionError) as error:
        UiClick().run(UiClick.Params(name="Играть", window="Steam"))
    assert "несколько" in error.value.user_message


def test_inspect_reads_elements_without_focus_or_dismissals(
    ui_window: WindowRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        ui_tree, "_uia_elements", lambda _win: MockElementArray([MockElement("Друзья")])
    )
    monkeypatch.setattr(
        ui_tree, "_ensure_window_ready", lambda _win: pytest.fail("UiInspect поменял фокус")
    )
    monkeypatch.setattr(
        ui_tree, "focus_window", lambda _win: pytest.fail("UiInspect поменял фокус")
    )
    monkeypatch.setattr(
        ui_tree.MouseClick, "run", lambda *_args: pytest.fail("UiInspect нажал элемент")
    )
    result = UiInspect().run(UiInspect.Params(window="Steam", query="Друзья"))
    assert result.ok and result.value is not None and "Друзья" in result.value


def test_cancel_after_uia_response_prevents_focus_and_click(
    ui_window: WindowRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped = [False]

    def elements_then_cancel(win: WindowRecord) -> MockElementArray:
        stopped[0] = True
        return MockElementArray([MockElement("Друзья")])

    monkeypatch.setattr(ui_tree, "_uia_elements", elements_then_cancel)
    monkeypatch.setattr(
        ui_tree, "_ensure_window_ready", lambda _win: pytest.fail("Отменённый клик поменял фокус")
    )
    monkeypatch.setattr(ui_tree.MouseClick, "run", lambda *_args: pytest.fail("Клик после отмены"))
    registry = ActionRegistry(audit_enabled=lambda: False)
    registry.add(UiClick)
    try:
        with pytest.raises(ActionError):
            registry.execute("UiClick", {"name": "Друзья"}, cancel=lambda: stopped[0])
    finally:
        registry.shutdown()


def test_resolved_button_sends_one_click_and_reports_only_that(
    ui_window: WindowRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        ui_tree, "_uia_elements", lambda _win: MockElementArray([MockElement("Друзья")])
    )
    monkeypatch.setattr(ui_tree, "_ensure_window_ready", lambda _win: None)
    monkeypatch.setattr(
        ui_tree,
        "get_window_backend",
        lambda: SimpleNamespace(
            foreground=lambda: ui_window.hwnd,
            describe=lambda _hwnd: ui_window,
        ),
    )
    clicks: list[ui_tree.MouseClick.Params] = []

    def click(action: ui_tree.MouseClick, params: ui_tree.MouseClick.Params) -> ActionResult[None]:
        clicks.append(params)
        return ActionResult.done()

    monkeypatch.setattr(ui_tree.MouseClick, "run", click)
    result = UiClick().run(UiClick.Params(name="Друзья", window="Steam"))
    assert result.ok and result.data["clicked"] is True
    assert len(clicks) == 1 and clicks[0].clicks == 1
    assert (clicks[0].x, clicks[0].y) == (150, 120)
