"""UI Automation actions: inspect elements and click in desktop applications."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from traceback import clear_frames
from typing import Any, ClassVar, Final, Literal

from pydantic import Field, model_validator

from ayris.actions.base import Action, ActionCategory, ActionMeta, ActionParams
from ayris.actions.input.backend import MouseButton
from ayris.actions.input.mouse import MouseClick
from ayris.actions.registry import check_action_active, register
from ayris.actions.result import ActionResult
from ayris.actions.system.ocr import read_frame
from ayris.actions.system.screenshot import capture_rect
from ayris.actions.system.windows import (
    WindowNotFound,
    WindowQuery,
    WindowRecord,
    _checked_window,
    focus_window,
    get_window_backend,
    select_window,
)
from ayris.core.errors import ActionError, ActionTargetError, ActionUnavailable
from ayris.nlu.apps import cyr_to_lat, lat_to_cyr
from ayris.nlu.matcher import levenshtein
from ayris.nlu.normalize import fold_letters
from ayris.utils import winapi
from ayris.utils.logger import get_logger

_log = get_logger(__name__)

_CONTROL_ROLES = {
    50000: "button",
    50002: "checkbox",
    50003: "combobox",
    50004: "edit",
    50005: "link",
    50007: "listitem",
    50008: "list",
    50010: "menubar",
    50011: "menuitem",
    50013: "radio",
    50018: "tab",
    50019: "tabitem",
    50020: "text",
    50023: "tree",
    50024: "treeitem",
    50025: "custom",
    50026: "group",
    50029: "dataitem",
    50030: "document",
    50033: "pane",
    50037: "titlebar",
}
_LOCAL_ROLES = {
    "кнопка": "button",
    "поле ввода": "edit",
    "редактирование": "edit",
    "ссылка": "link",
    "текст": "text",
    "элемент списка": "listitem",
    "элемент вкладки": "tabitem",
}
_NAMED_CONTROL_ROLES: Final = frozenset(
    {
        "button",
        "checkbox",
        "dataitem",
        "link",
        "listitem",
        "menuitem",
        "radio",
        "tabitem",
        "text",
        "treeitem",
    }
)
_UIA_RUNTIME_ID: Final = 30000
_UIA_IS_SELECTED: Final = 30079
_VISUAL_ID_PREFIX: Final = "ocr-"
_CACHED_PROPERTIES: Final = (
    "RuntimeId",
    "Name",
    "AutomationId",
    "ControlType",
    "LocalizedControlType",
    "BoundingRectangle",
    "IsEnabled",
    "IsOffscreen",
    "IsPassword",
    "IsControlElement",
    "SelectionItemIsSelected",
)


def _property(item: Any, name: str, default: Any = "") -> Any:
    try:
        return getattr(item, name)
    except Exception:
        return default


def _pattern_property(item: Any, pattern_id: int, interface: str, name: str) -> Any:
    try:
        from comtypes.gen import UIAutomationClient

        pattern = item.GetCurrentPattern(pattern_id)
        typed = pattern.QueryInterface(getattr(UIAutomationClient, interface))
        return getattr(typed, name)
    except Exception:
        return None


@dataclass(frozen=True, slots=True)
class _UiElement:
    """Plain observation; an element reference is revalidated before any input."""

    element_id: str
    name: str
    role: str
    automation_id: str
    context: str
    value: str
    enabled: bool
    offscreen: bool
    selected: bool | None
    rect: tuple[int, int, int, int]
    surface_hwnd: int = 0

    @property
    def center(self) -> tuple[int, int]:
        left, top, right, bottom = self.rect
        return ((left + right) // 2, (top + bottom) // 2)

    def as_data(self) -> dict[str, object]:
        return {
            "element_id": self.element_id,
            "name": self.name,
            "control_type": self.role,
            "automation_id": self.automation_id,
            "context": self.context,
            "value": self.value,
            "enabled": self.enabled,
            "offscreen": self.offscreen,
            "selected": self.selected,
            "rect": self.rect,
        }

    def render(self) -> str:
        fields = [
            f"- [{self.role}] {json.dumps(self.name, ensure_ascii=False)}",
            f"element_id={self.element_id}",
            f"center={self.center}",
        ]
        for key, value in (
            ("automation_id", self.automation_id),
            ("context", self.context),
            ("value", self.value),
        ):
            if value:
                fields.append(f"{key}={json.dumps(value, ensure_ascii=False)}")
        if not self.enabled:
            fields.append("enabled=false")
        if self.offscreen:
            fields.append("offscreen=true")
        if self.selected is not None:
            fields.append(f"selected={str(self.selected).lower()}")
        return " ".join(fields)


def _element_context(parents: tuple[str, ...]) -> str:
    names = dict.fromkeys(name for name in parents if name)
    return " / ".join(reversed(names))


def _cached_descendants(root: Any) -> list[tuple[Any, str]]:
    """Read names and ancestry from one UIA snapshot, including raw-view controls."""
    rows: list[tuple[Any, str]] = []
    pending: list[tuple[Any, tuple[str, ...]]] = [(root, ())]
    while pending:
        check_action_active()
        item, parents = pending.pop()
        if item is not root:
            rows.append((item, _element_context(parents)))
        children = item.GetCachedChildren()
        if not children:
            continue
        if item.CachedIsControlElement:
            parents = (str(item.CachedName or "")[:100].strip(), *parents[:2])
        for index in reversed(range(children.Length)):
            pending.append((children.GetElement(index), parents))
    return rows


class _UiaElements:
    def __init__(
        self,
        uia: Any,
        root: Any,
        *,
        found: Any = None,
        cached: list[tuple[Any, str]] | None = None,
    ) -> None:
        self._uia = uia
        self._root = root
        self._walker = uia.RawViewWalker
        self._found = found
        self._cached = cached

    @property
    def Length(self) -> int:  # noqa: N802 — COM interface
        return len(self._cached) if self._cached is not None else int(self._found.Length)

    def GetElement(self, index: int) -> Any:  # noqa: N802 — COM interface
        return self._cached[index][0] if self._cached is not None else self._found.GetElement(index)

    def cached_context(self, index: int | None) -> str | None:
        return self._cached[index][1] if self._cached is not None and index is not None else None

    def context(self, item: Any) -> str:
        parts: list[str] = []
        try:
            while len(parts) < 3:
                item = self._walker.GetParentElement(item)
                if not item:
                    break
                if item.CurrentIsControlElement:
                    parts.append(str(item.CurrentName or "")[:100].strip())
                if self._uia.CompareElements(item, self._root):
                    break
        except Exception:
            pass
        return _element_context(tuple(parts))


def _observe_element(
    item: Any,
    found: Any,
    win: WindowRecord,
    *,
    index: int | None = None,
    read_details: bool = True,
) -> _UiElement:
    cached_context = found.cached_context(index) if isinstance(found, _UiaElements) else None
    cached = cached_context is not None
    prefix = "Cached" if cached else "Current"
    name = str(_property(item, f"{prefix}Name") or "")[:200].strip()
    auto_id = str(_property(item, f"{prefix}AutomationId") or "")[:160].strip()
    role = _CONTROL_ROLES.get(_property(item, f"{prefix}ControlType", 0))
    if role is None:
        localized = str(_property(item, f"{prefix}LocalizedControlType", "элемент")).casefold()
        role = _LOCAL_ROLES.get(localized, localized)
    if cached_context is None:
        context_reader = getattr(found, "context", None)
        cached_context = context_reader(item) if callable(context_reader) else ""
    context = cached_context or ""
    value = ""
    if (
        read_details
        and role in {"edit", "combobox"}
        and not _property(item, f"{prefix}IsPassword", True)
        and (not cached or not _property(item, "CurrentIsPassword", True))
    ):
        raw_value = _property(item, "CurrentValue", None)
        if raw_value is None:
            raw_value = _pattern_property(item, 10002, "IUIAutomationValuePattern", "CurrentValue")
        value = str(raw_value or "")[:160]
    selected = None
    if read_details and role in {"listitem", "treeitem", "tabitem", "radio", "dataitem"}:
        if cached:
            try:
                state = item.GetCachedPropertyValueEx(_UIA_IS_SELECTED, True)
            except Exception:
                state = None
            if isinstance(state, int):
                selected = bool(state)
        else:
            selected = _property(item, "CurrentIsSelected", None)
            if selected is None:
                selected = _pattern_property(
                    item, 10010, "IUIAutomationSelectionItemPattern", "CurrentIsSelected"
                )
    rect = getattr(item, f"{prefix}BoundingRectangle")
    bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    try:
        runtime_id = tuple(
            item.GetCachedPropertyValue(_UIA_RUNTIME_ID) if cached else item.GetRuntimeId()
        )
    except Exception:
        runtime_id = ()
    # Cached and live providers can report different ancestry for the same control.
    position = (context, bounds) if not runtime_id else ()
    identity = (win.hwnd, win.pid, runtime_id, name, role, auto_id, position)
    element_id = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:16]
    return _UiElement(
        element_id,
        name,
        role,
        auto_id,
        context,
        value,
        bool(_property(item, f"{prefix}IsEnabled", True)),
        bool(_property(item, f"{prefix}IsOffscreen", False)),
        bool(selected) if selected is not None else None,
        bounds,
    )


def _observation(found: Any, win: WindowRecord) -> list[_UiElement]:
    rows: dict[str, _UiElement] = {}
    for index in range(found.Length):
        check_action_active()
        try:
            item = found.GetElement(index)
            row = _observe_element(item, found, win, index=index)
        except Exception:
            continue
        if row.name or row.automation_id or row.role in {"edit", "combobox"}:
            rows[row.element_id] = row
    return list(rows.values())


def _snapshot_id(rows: list[_UiElement]) -> str:
    payload = [row.as_data() for row in rows]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _visual_rows(win: WindowRecord, label: str) -> list[_UiElement]:
    """Read labels in a visible window and in the popups it owns."""
    backend = get_window_backend()
    current = _checked_window(backend, win.hwnd, win.pid)
    if not current.visible or not winapi.window_is_owned_by(
        backend.foreground(), win.hwnd, win.pid
    ):
        raise ActionError(
            "OCR target window is not in foreground",
            user_message=f"Для чтения экрана окно «{win.title}» должно быть на переднем плане.",
        )
    surfaces = [win.hwnd]
    for hwnd in winapi.enum_windows():
        if (
            hwnd != win.hwnd
            and winapi.is_window_visible(hwnd)
            and winapi.window_is_owned_by(hwnd, win.hwnd, win.pid)
        ):
            surfaces.append(hwnd)
    languages = ("en", "ru") if label and not re.search(r"[а-яё]", label, re.I) else ("ru", "en")
    rows: dict[tuple[str, tuple[int, int, int, int]], _UiElement] = {}
    failed: ActionError | None = None
    for hwnd in surfaces:
        check_action_active()
        rect = winapi.extended_frame_bounds(hwnd)
        if rect.is_empty:
            continue
        try:
            reading = read_frame(capture_rect(rect), preference="windows", languages=languages)
        except ActionError as exc:
            check_action_active()
            failed = exc
            continue
        check_action_active()
        if (
            not winapi.window_is_owned_by(backend.foreground(), win.hwnd, win.pid)
            or not winapi.window_is_owned_by(hwnd, win.hwnd, win.pid)
            or winapi.extended_frame_bounds(hwnd) != rect
        ):
            raise ActionError("OCR window changed", user_message="Окно изменилось во время чтения.")
        for block in (*reading.text.blocks, *reading.text.words):
            name = block.text.strip()[:200]
            box = block.rect
            x, y = (box.left + box.right) // 2, (box.top + box.bottom) // 2
            if not name or box.is_empty or winapi.window_root_at(x, y) != hwnd:
                continue
            bounds = (box.left, box.top, box.right, box.bottom)
            payload = (win.hwnd, win.pid, hwnd, name, bounds)
            element_id = _VISUAL_ID_PREFIX + hashlib.sha256(repr(payload).encode()).hexdigest()[:16]
            rows[name, bounds] = _UiElement(
                element_id, name, "text", "", "С экрана", "", True, False, None, bounds, hwnd
            )
    if failed is not None and not rows:
        raise failed
    return list(rows.values())


def _target_error(
    reason: str,
    win: WindowRecord,
    found: Any,
    query: str,
    candidates: list[_UiElement],
    message: str,
) -> ActionTargetError:
    rows = _observation(found, win) if found is not None else []
    rows_by_id = {row.element_id: row for row in rows}
    diagnostics = [rows_by_id.get(row.element_id, row) for row in candidates]
    candidate_ids = {row.element_id for row in candidates}
    diagnostics.extend(
        row
        for row in rows
        if row.role in {"edit", "combobox", "tabitem"} and row.element_id not in candidate_ids
    )
    report = "\n".join(row.render() for row in diagnostics[:12])
    return ActionTargetError(
        f"UI target {query!r}: {reason}",
        user_message=message,
        data={
            "reason": reason,
            "query": query,
            "window": {"hwnd": win.hwnd, "pid": win.pid, "title": win.title},
            "snapshot": _snapshot_id(rows) if found is not None else "",
            "observation": report,
            "candidates": [
                rows_by_id.get(row.element_id, row).as_data() for row in candidates[:12]
            ],
            "recovery": "Inspect this window without a name filter. Check search values, filters "
            "and selected sections; use an observed element_id or another route. "
            "Do not repeat an unchanged selector or guess coordinates.",
        },
    )


# Common UI intent synonyms in desktop apps (Discord, Zabor, Telegram, Teams, Zoom).
_DISCONNECT_SYNONYMS: frozenset[str] = frozenset(
    {
        "выйти",
        "отключиться",
        "отключить",
        "покинуть",
        "завершить",
        "сбросить",
        "disconnect",
        "leave",
        "hang up",
        "end",
    }
)
_VOICE_SYNONYMS: frozenset[str] = frozenset(
    {"голосовой", "канал", "voice", "участники канала", "войс"}
)


def _require_windows() -> None:
    if sys.platform != "win32":
        raise ActionUnavailable(
            "Действие доступно только на Windows.", user_message="Это работает только на Windows."
        )


def _resolve_target_window(name: str) -> WindowRecord:
    title = name.strip()
    check_action_active()
    if not title:
        backend = get_window_backend()
        active = backend.describe(backend.foreground())
        if active is None:
            raise WindowNotFound("No active window", user_message="Нет активного окна.")
        return active

    q = WindowQuery(title=title)
    lat = cyr_to_lat(title)
    cyr = lat_to_cyr(title)
    queries = [q, *(WindowQuery(title=alias) for alias in (lat, cyr) if alias != title)]
    queries.append(WindowQuery(process=title))
    backend = get_window_backend()
    for attempt in range(4):
        check_action_active()
        windows = backend.list_windows()
        for query in queries:
            for record in windows:
                if query.matches(record):
                    return record
        if attempt < 3:
            time.sleep(0.4)

    return select_window((), q)


def _ensure_window_ready(win: WindowRecord) -> None:
    """Проверить фактический фокус, прежде чем отправлять физический ввод."""
    check_action_active()
    if not focus_window(win).ok:
        raise ActionError(
            "Window did not take foreground",
            user_message=f"Не удалось выбрать окно «{win.title}». Клик отменён.",
        )
    check_action_active()


@contextmanager
def _uia_apartment() -> Iterator[None]:
    """Keep COM available on the action thread until its UIA objects are released."""
    try:
        import comtypes
    except ImportError as exc:
        raise ActionUnavailable(
            "UI Automation unavailable", user_message="Не удалось открыть интерфейс Windows."
        ) from exc

    initialized = False
    try:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        initialized = True
    except OSError as exc:
        # COM can already be initialized as STA on this thread.
        if (exc.winerror or 0) & 0xFFFFFFFF != 0x80010106:
            raise ActionError(
                "Failed to initialize UI Automation",
                user_message="Не удалось открыть интерфейс Windows.",
            ) from exc
    try:
        yield
    except Exception as exc:
        if initialized:
            # A traceback can otherwise retain COM pointers past CoUninitialize.
            for error in (exc, exc.__cause__, exc.__context__):
                if error is not None and error.__traceback__ is not None:
                    clear_frames(error.__traceback__)
        raise
    finally:
        if initialized:
            comtypes.CoUninitialize()


def _uia_elements(win: WindowRecord) -> Any:
    """Один снимок UIA; отдельный шов для проверок без рабочего стола."""
    check_action_active()
    try:
        import comtypes.client

        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient

        uia = comtypes.client.CreateObject(UIAutomationClient.CUIAutomation)
        root = uia.ElementFromHandle(win.hwnd)
        try:
            request = uia.CreateCacheRequest()
            request.TreeScope = UIAutomationClient.TreeScope_Subtree
            request.TreeFilter = uia.RawViewCondition
            for name in _CACHED_PROPERTIES:
                request.AddProperty(getattr(UIAutomationClient, f"UIA_{name}PropertyId"))
            cached_root = root.BuildUpdatedCache(request)
            cached = _cached_descendants(cached_root)
        except ActionError:
            raise
        except Exception as exc:
            check_action_active()
            _log.debug("UIA: снимок с кэшем недоступен, читаю напрямую: %s", type(exc).__name__)
            found = root.FindAll(
                UIAutomationClient.TreeScope_Descendants, uia.CreateTrueCondition()
            )
            elements = _UiaElements(uia, root, found=found)
        else:
            elements = _UiaElements(uia, root, cached=cached)
    except ActionError:
        raise
    except Exception as exc:
        raise ActionError(
            f"Failed to inspect window elements: {exc}",
            user_message=f"Не удалось прочитать элементы окна «{win.title}».",
        ) from exc
    check_action_active()
    return elements


def _is_window_titlebar_control(row: _UiElement, win: WindowRecord) -> bool:
    """Identify frame controls that close, minimize or maximize the entire app."""
    auto_id = row.automation_id.casefold()
    frame_ids = {"close", "minimize", "maximize", "restore", "systemmenu", "sysmenu", "caption"}
    if row.role == "titlebar" or "titlebar" in auto_id or auto_id in frame_ids:
        return True
    name = row.name.casefold()
    is_caption_name = name in {"закрыть", "close", "✕", "✖", "×", "x", "r"} or any(
        word in name
        for word in ("закрыть окно", "close window", "закрыть приложение", "свернуть", "развернуть")
    )
    _, top, right, _ = row.rect
    in_caption = 0 <= top - win.rect.top <= 35
    caption_ids = {f"{action}button" for action in frame_ids}
    return in_caption and (
        is_caption_name
        or auto_id in caption_ids
        or (not name and row.role == "button" and right >= win.rect.right - 80)
    )


def _inside_labelled_control(text: _UiElement, control: _UiElement) -> bool:
    if (
        text.name.casefold() != control.name.casefold()
        or control.name.casefold() not in text.context.casefold().split(" / ")
    ):
        return False
    left, top, right, bottom = text.rect
    outer_left, outer_top, outer_right, outer_bottom = control.rect
    return (
        outer_left <= left and outer_top <= top and right <= outer_right and bottom <= outer_bottom
    )


def _named_targets(
    rows: list[_UiElement], win: WindowRecord, label: str, *, navigation: bool
) -> list[_UiElement]:
    """Use the whole window snapshot to find a uniquely addressable visible control."""
    wanted = fold_letters(label.strip())
    if not wanted:
        return []
    ending = {"у": "а", "ю": "я"}.get(wanted[-1]) if navigation else None
    inflected = wanted[:-1] + ending if ending is not None else ""
    compact = "".join(wanted.split())
    latin, cyrillic = cyr_to_lat(compact), lat_to_cyr(compact)
    ranked: list[list[_UiElement]] = [[], [], []]
    for row in rows:
        check_action_active()
        if not row.name or row.offscreen or not row.enabled or row.role not in _NAMED_CONTROL_ROLES:
            continue
        left, top, right, bottom = row.rect
        cx, cy = row.center
        inside = win.rect.left <= cx < win.rect.right and win.rect.top <= cy < win.rect.bottom
        if (
            left >= right
            or top >= bottom
            or (not row.surface_hwnd and not inside)
            or _is_window_titlebar_control(row, win)
        ):
            continue
        actual = fold_letters(row.name)
        if actual == wanted:
            ranked[0].append(row)
            continue
        compact_actual = "".join(actual.split())
        actual_cyrillic = lat_to_cyr(compact_actual)
        if (
            actual == inflected
            or compact_actual == compact
            or actual_cyrillic == cyrillic
            or cyr_to_lat(compact_actual) == latin
        ):
            ranked[1].append(row)
        elif (
            not row.surface_hwnd
            and min(len(actual_cyrillic), len(cyrillic)) >= 8
            and actual_cyrillic.isalpha()
            and cyrillic.isalpha()
            and levenshtein(cyrillic, actual_cyrillic, max_distance=1) == 1
        ):
            ranked[2].append(row)

    matches = next((group for group in ranked if group), [])
    controls = [row for row in matches if row.role != "text"]
    return [
        row
        for row in matches
        if row.role != "text"
        or not any(_inside_labelled_control(row, control) for control in controls)
    ]


def _find_matching_element(
    found: Any,
    win: WindowRecord,
    target_q: str,
    target_lat: str,
    target_cyr: str,
    synonym_set: set[str],
    *,
    element_id: str = "",
    control_type: str = "",
    context: str = "",
) -> tuple[Any, _UiElement | None]:
    candidates: dict[int, dict[tuple[str, tuple[int, int]], tuple[Any, _UiElement]]] = {
        0: {},
        1: {},
        2: {},
    }
    targets = {word for word in (target_q, target_lat, target_cyr) if word}

    for i in range(found.Length):
        check_action_active()
        try:
            item = found.GetElement(i)
            row = _observe_element(item, found, win, index=i, read_details=False)
        except Exception:
            continue
        if row.offscreen or not row.enabled:
            continue
        if element_id and row.element_id != element_id:
            continue
        if control_type and row.role != control_type.casefold():
            continue
        if context and context.casefold() not in row.context.casefold():
            continue
        name = row.name or row.automation_id or row.role
        name_l = name.lower()
        left, top, right, bottom = row.rect
        if right <= left or bottom <= top:
            continue

        center = row.center

        if element_id or name_l in targets:
            priority = 0
        elif any(word in name_l for word in targets):
            priority = 1
        elif synonym_set and any(syn in name_l for syn in synonym_set):
            priority = 2
        else:
            continue
        if _is_window_titlebar_control(row, win):
            continue
        candidates[priority][(name, center)] = (item, row)

    for matches in candidates.values():
        if len(matches) > 1:
            raise _target_error(
                "ambiguous",
                win,
                found,
                target_q,
                [row for _item, row in matches.values()],
                "Найдено несколько подходящих элементов. Нужен контекст для выбора.",
            )
        if matches:
            return next(iter(matches.values()))
    return None, None


class _UiWindowParams(ActionParams):
    hwnd: int = Field(default=0, ge=0, description="Handle of the observed window")
    pid: int = Field(default=0, ge=0, description="Process owning the observed window")

    @model_validator(mode="after")
    def _check_window_identity(self) -> _UiWindowParams:
        if bool(self.hwnd) != bool(self.pid):
            raise ValueError("hwnd и pid должны быть указаны вместе")
        return self

    def resolve_window(self, name: str) -> WindowRecord:
        if self.hwnd:
            current = _checked_window(get_window_backend(), self.hwnd, self.pid)
            if not current.visible:
                raise WindowNotFound("Window is hidden", user_message="Выбранное окно скрыто.")
            return current
        return _resolve_target_window(name)


@register
class UiInspect(Action):
    """Inspect accessibility tree and interactive elements of an application window."""

    meta: ClassVar = ActionMeta(
        name="UiInspect",
        category=ActionCategory.CAPTURE,
        title_ru="Исследовать элементы окна",
        description_ru="Получить список кнопок, ссылок, каналов и элементов интерфейса в окне",
        timeout_ms=15_000,
    )

    class Params(_UiWindowParams):
        window: str = Field(
            default="",
            max_length=200,
            title="Окно",
            description=(
                "Часть названия окна или программы (например 'Zabor', 'Discord', 'Telegram'); "
                "пусто — активное окно"
            ),
        )
        query: str = Field(
            default="",
            max_length=100,
            title="Фильтр",
            description=(
                "Слово для фильтрации элементов "
                "(например 'канал', 'завершить', 'звонок', 'войти')"
            ),
        )
        control_type: str = Field(
            default="",
            max_length=40,
            description="Observed role, e.g. edit, button, tabitem, listitem; empty — all roles",
        )
        context: str = Field(
            default="",
            max_length=200,
            description="Part of an observed parent section name",
        )
        offset: int = Field(default=0, ge=0, description="Start of the next page of elements")
        limit: int = Field(default=20, ge=1, le=35, description="Number of elements per page")
        target_name: str = Field(
            default="",
            max_length=200,
            description="Find a visible control by name across the window before pagination",
        )
        target_navigation: bool = Field(
            default=False,
            description="The target names a section in a navigation request, e.g. «в библиотеку»",
        )
        visual: bool = Field(
            default=False,
            description="Прочитать видимые подписи окна и его открытых меню через OCR",
        )

    def run(self, params: Params) -> ActionResult[str]:
        _require_windows()
        win = params.resolve_window(params.window)
        if params.visual:
            return self._inspect(params, win, _visual_rows(win, params.target_name))
        with _uia_apartment():
            rows = _observation(_uia_elements(win), win)
        return self._inspect(params, win, rows)

    def _inspect(
        self, params: Params, win: WindowRecord, rows: list[_UiElement]
    ) -> ActionResult[str]:
        filter_q = params.query.strip().lower()
        filter_lat = cyr_to_lat(filter_q)
        filter_cyr = lat_to_cyr(filter_q)
        snapshot: dict[str, object] = {
            "window": {"hwnd": win.hwnd, "pid": win.pid, "title": win.title},
            "snapshot": _snapshot_id(rows),
            "visual": params.visual,
            "selected_ids": [row.element_id for row in rows if row.selected and not row.offscreen],
            "actionable_total": sum(
                bool(row.name)
                and row.enabled
                and not row.offscreen
                and row.role in _NAMED_CONTROL_ROLES
                and not _is_window_titlebar_control(row, win)
                for row in rows
            ),
        }
        target_report = ""
        if params.target_name:
            matches = _named_targets(
                rows, win, params.target_name, navigation=params.target_navigation
            )
            exact = fold_letters(params.target_name.strip())
            snapshot.update(
                target_name=params.target_name,
                target_navigation=params.target_navigation,
                named_target=matches[0].as_data() if len(matches) == 1 else None,
                target_matches=len(matches),
                target_unavailable=any(
                    not row.enabled and not row.offscreen and fold_letters(row.name) == exact
                    for row in rows
                ),
            )
            label = json.dumps(params.target_name, ensure_ascii=False)
            if matches:
                target_report = (
                    f"Видимые совпадения по названию {label} ({len(matches)}):\n"
                    + "\n".join(row.render() for row in matches[:5])
                    + "\n"
                )
            else:
                target_report = f"Видимое совпадение по названию {label} не найдено.\n"
        elements: list[_UiElement] = []
        for row in rows:
            if params.control_type and row.role != params.control_type.casefold():
                continue
            if params.context and params.context.casefold() not in row.context.casefold():
                continue
            name_l = " ".join((row.name, row.automation_id, row.context, row.value)).casefold()
            if filter_q:
                matched = filter_q in name_l or filter_lat in name_l or filter_cyr in name_l
                if not matched:
                    continue
            elements.append(row)

        if not filter_q and not params.control_type:
            # Offscreen edit fields should not displace visible controls from the first page.
            elements.sort(key=lambda row: (row.offscreen, row.role not in {"edit", "combobox"}))

        state_rows = [
            row
            for row in rows
            if not row.offscreen and (row.role in {"edit", "combobox"} or row.selected is True)
        ]
        state_report = ""
        if state_rows and (filter_q or params.control_type or params.context):
            state_report = (
                "\nПоля и выбранные элементы окна (вне фильтра наблюдения):\n"
                + "\n".join(row.render() for row in state_rows[:5])
            )

        if not elements:
            msg = (
                f"В окне «{win.title}» не найдено подходящих элементов."
                if filter_q
                else f"В окне «{win.title}» нет интерактивных элементов."
            )
            return ActionResult.done(
                msg,
                value=target_report + msg + state_report,
                data={
                    **snapshot,
                    "elements": [],
                    "total": 0,
                },
            )

        page = elements[params.offset : params.offset + params.limit]
        next_offset = params.offset + len(page)
        report = (
            f"{target_report}В окне «{win.title}» найдены элементы интерфейса "
            f"({len(elements)} шт.):\n" + "\n".join(row.render() for row in page)
        )
        if next_offset < len(elements):
            report += f"\nПродолжение: UiInspect с offset={next_offset} и теми же фильтрами."
        report += state_report
        return ActionResult.done(
            f"Нашла {len(elements)} элементов в окне «{win.title}».",
            value=report,
            detail=f"found {len(elements)} elements",
            data={
                **snapshot,
                "elements": [row.as_data() for row in page],
                "total": len(elements),
                "next_offset": next_offset,
            },
        )


@register
class UiClick(Action):
    """Click an element in an application by its visible name or channel/button title."""

    meta: ClassVar = ActionMeta(
        name="UiClick",
        category=ActionCategory.CAPTURE,
        title_ru="Кликнуть по элементу окна",
        description_ru="Нажать кнопку, ссылку, канал или элемент интерфейса по названию",
        timeout_ms=15_000,
    )

    class Params(_UiWindowParams):
        name: str = Field(
            ...,
            min_length=1,
            max_length=200,
            title="Название элемента",
            description=(
                "Текст кнопки или элемента "
                "(например 'завершить', 'yyy', 'yt', 'Voice', 'Отключиться')"
            ),
        )
        window: str = Field(
            default="",
            max_length=200,
            title="Окно",
            description="Часть названия окна или программы; пусто — активное окно",
        )
        button: Literal["left", "right", "double"] = Field(
            default="left",
            title="Кнопка мыши",
            description="left, right или double",
        )
        element_id: str = Field(
            default="",
            max_length=32,
            description="Exact element_id from a fresh UiInspect or target-error observation",
        )
        control_type: str = Field(
            default="",
            max_length=40,
            description="Observed role, e.g. button, tabitem, edit",
        )
        context: str = Field(
            default="",
            max_length=200,
            description="Observed parent section, to distinguish duplicates",
        )

    def run(self, params: Params) -> ActionResult[bool]:
        target_q = params.name.strip().lower()
        if target_q in {
            "закрыть",
            "close",
            "закрыть окно",
            "close window",
            "закрыть приложение",
            "close app",
        }:
            raise ActionError(
                "Use CloseApp to close application windows",
                user_message="Для закрытия программы используйте CloseApp.",
            )
        _require_windows()
        win = params.resolve_window(params.window)
        if params.element_id.startswith(_VISUAL_ID_PREFIX):
            row = next(
                (
                    item
                    for item in _visual_rows(win, params.name)
                    if item.element_id == params.element_id and item.name.casefold() == target_q
                ),
                None,
            )
            if row is None:
                raise _target_error(
                    "stale",
                    win,
                    None,
                    params.name,
                    [],
                    "Подпись на экране сместилась или исчезла. Нужно снова прочитать окно.",
                )
            return self._send_click(params, win, row)
        with _uia_apartment():
            return self._click(params, win, target_q)

    def _click(self, params: Params, win: WindowRecord, target_q: str) -> ActionResult[bool]:
        target_lat = cyr_to_lat(target_q)
        target_cyr = lat_to_cyr(target_q)
        synonyms: set[str] = set()
        if any(word in target_q for word in _DISCONNECT_SYNONYMS):
            synonyms.update(_DISCONNECT_SYNONYMS)
        elif any(word in target_q for word in _VOICE_SYNONYMS):
            synonyms.update(_VOICE_SYNONYMS)

        retry_until = time.monotonic() + 0.6
        for attempt in range(4):
            found = _uia_elements(win)
            best_match, target = _find_matching_element(
                found,
                win,
                target_q,
                target_lat,
                target_cyr,
                synonyms,
                element_id=params.element_id,
                control_type=params.control_type,
                context=params.context,
            )
            remaining = retry_until - time.monotonic()
            if target is not None or params.element_id or remaining <= 0 or attempt == 3:
                break
            time.sleep(min(0.2, remaining))
        if target is None:
            raise _target_error(
                "stale" if params.element_id else "not_found",
                win,
                found,
                params.name,
                [],
                f"Не нашла элемент «{params.name}» в окне «{win.title}».",
            )

        # A late UIA response must never click after the caller has reported timeout.
        # The requested target is the only element we may activate: no guessed dismissals.
        expected_id = target.element_id
        check_action_active()
        _ensure_window_ready(win)
        try:
            current_row = _observe_element(best_match, found, win, read_details=False)
        except Exception:
            current_row = None
        check_action_active()
        if current_row is None or (
            current_row.element_id != expected_id
            or current_row.rect != target.rect
            or current_row.offscreen
            or not current_row.enabled
        ):
            raise _target_error(
                "stale",
                win,
                None,
                params.name,
                [],
                "Элемент окна изменился. Нужно снова прочитать интерфейс.",
            )
        return self._send_click(params, win, current_row)

    @staticmethod
    def _send_click(params: Params, win: WindowRecord, row: _UiElement) -> ActionResult[bool]:
        left, top, right, bottom = row.rect
        if right <= left or bottom <= top:
            raise ActionError(
                "Element is no longer visible", user_message="Элемент больше не виден."
            )
        cx, cy = row.center
        backend = get_window_backend()
        current = backend.describe(win.hwnd)
        inside = bool(
            current
            and current.rect.left <= cx < current.rect.right
            and current.rect.top <= cy < current.rect.bottom
        )
        if (
            current is None
            or current.pid != win.pid
            or not current.visible
            or _is_window_titlebar_control(row, current)
            or (not row.surface_hwnd and not inside)
        ):
            raise ActionError(
                "Element moved outside its window",
                user_message="Элемент окна переместился. Клик отменён.",
            )
        check_action_active()
        active = backend.foreground()
        if active != win.hwnd and not (
            row.surface_hwnd and winapi.window_is_owned_by(active, win.hwnd, win.pid)
        ):
            raise ActionError(
                "Window lost foreground", user_message="Окно потеряло фокус. Клик отменён."
            )
        result = MouseClick().run(
            MouseClick.Params(
                x=cx,
                y=cy,
                move=True,
                button=MouseButton.RIGHT if params.button == "right" else MouseButton.LEFT,
                clicks=2 if params.button == "double" else 1,
                expected_hwnd=win.hwnd if win.pid else 0,
                expected_pid=win.pid,
                surface_hwnd=row.surface_hwnd,
            )
        )
        if not result.ok:
            return ActionResult.failed(
                result.message_ru or "Не удалось нажать элемент.", value=False
            )
        name = row.name or row.automation_id or row.role
        return ActionResult.done(
            f"Нажала на «{name}» в окне «{win.title}».",
            value=True,
            detail="Click sent once; inspect the window to verify its resulting state",
            data={
                "element": name,
                "control_type": row.role,
                "x": cx,
                "y": cy,
                "clicked": True,
                "window": {"hwnd": win.hwnd, "pid": win.pid, "title": win.title},
                "element_id": row.element_id,
                "visual": bool(row.surface_hwnd),
            },
        )
