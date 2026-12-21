"""Автономный агент: цикл «модель → инструмент → результат → модель».

Это единственный новый кусок поверх уже готового вызова инструментов (задача 63):
обычный чат делает один шаг и останавливается, а агент продолжает — исполняет
вызванные моделью действия, возвращает их результат в диалог и спрашивает модель
снова, пока она не ответит словами или не кончится лимит шагов.

Модуль чистый: он не знает ни о реестре действий, ни о шине, ни о воркере. Модель
приходит замыканием ``complete``, исполнение действий — замыканием ``execute``, а
отмена и лог шагов — предикатом ``cancel`` и колбэками. Поэтому весь цикл
проверяется на подставных функциях, без сети, без Windows и без живой модели.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ayris.nlu.apps import cyr_to_lat
from ayris.nlu.llm.base import LlmMessage, LlmRole, LlmToolCall
from ayris.nlu.normalize import fold_letters

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayris.nlu.llm.base import LlmResponse, LlmTool
    from ayris.nlu.llm.tools import ActionReply

__all__ = [
    "AgentOutcome",
    "AgentStep",
    "UiGoal",
    "command_answer",
    "parse_ui_goals",
    "run_agent",
    "unresolved_failures",
    "unverified_action_claim",
]

#: Сколько символов результата кладём обратно в диалог — чтобы один вызов не съел
#: контекст модели.
_RESULT_CLIP: Final = 2000
_EXHAUSTED_MESSAGE: Final = "Не уложилась в отведённое число шагов."


@dataclass(frozen=True, slots=True)
class AgentStep:
    """Один исполненный шаг: какой инструмент, с чем, чем кончился."""

    tool: str
    arguments: Mapping[str, object]
    ok: bool
    result: str
    summary: str = ""
    window_hwnd: int = 0
    error_reason: str = ""
    element: str = ""
    control_type: str = ""


@dataclass(frozen=True, slots=True)
class AgentOutcome:
    """Итог хода агента: финальный ответ, пройденные шаги и причина остановки."""

    answer: str
    steps: tuple[AgentStep, ...]
    stop_reason: str
    remaining: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UiGoal:
    """Явный шаг составной команды и его адресуемая цель."""

    phrase: str
    action: str
    label: str = ""


_COMMAND_REQUEST: Final = re.compile(
    r"^(?:пожалуйста[,\s]+)?(?:(?:можешь|можете|могла бы ты)\s+)?"
    r"(?:открой|открыть|запусти|запустить|закрой|закрыть|включи|включить|"
    r"выключи|выключить|переключи|"
    r"поставь|останови|продолжи|сделай|создай|удали|перемести|скопируй|сохрани|"
    r"переименуй|запиши|найди|нажми|кликни|сверни|разверни|напиши|отправь|"
    r"установи|убери|добавь)\b",
    re.IGNORECASE,
)
_DETAIL_REQUEST: Final = re.compile(
    r"\b(?:расскажи|объясни|поясни|прочитай|прочти|сравни|проанализируй|"
    r"перескажи|переведи|посоветуй)\b|"
    r"^(?:(?:скажи|подскажи)[,\s]+)?(?:почему|как|какой|какая|какие|какое|"
    r"который|где|когда|сколько|зачем)\b",
    re.IGNORECASE,
)
_ACTION_CLAIM: Final = re.compile(
    r"^(?:(?:конечно|хорошо|сейчас)[,!\s]+)?(?:я\s+)?"
    r"(?:открываю|открыла|закрываю|закрыла|включаю|включила|"
    r"выключаю|выключила|удалила|переместила|скопировала|создала|отправила|"
    r"запустила|запускаю|сохранила|нажала|переименовала|готово)\b",
    re.IGNORECASE,
)
_ACTION_ONLY_TOOLS: Final = frozenset(
    {
        "RunApp",
        "CloseApp",
        "OpenURL",
        "SearchWeb",
        "FocusWindow",
        "WindowState",
        "CreateFolder",
        "OpenFolder",
        "MoveFile",
        "CopyFile",
        "WriteTextFile",
        "OpenTextFile",
        "DeleteFile",
        "SetVolume",
        "SetAppVolume",
        "MuteToggle",
        "SetBluetooth",
        "SetWifi",
        "YMWave",
        "YMSearch",
        "YMPlay",
        "YMPause",
        "YMToggle",
        "YMNext",
        "YMPrev",
        "YMLike",
        "SetTimer",
        "SetAlarm",
        "SetReminder",
        "MouseClick",
        "MouseMove",
        "TypeText",
        "KeyPress",
        "UiClick",
    }
)


_OBSERVATION_TOOLS: Final = frozenset(
    {"UiInspect", "OcrScreen", "ScreenshotWindow", "ListWindows", "ListDir", "FindFiles"}
)
_FOCUS_INPUT_TOOLS: Final = frozenset({"TypeText", "KeyPress", "MouseClick", "MouseMove"})
_EDIT_SELECTION_CHANGERS: Final = _FOCUS_INPUT_TOOLS | {
    "UiClick",
    "RunApp",
    "FocusWindow",
    "WindowState",
    "CloseApp",
}
_NO_DUPLICATE_TOOLS: Final = frozenset(
    {"UiClick", "RunApp", "OpenURL", "OpenTextFile", "OpenFolder"}
)
_UI_EFFECT_TOOLS: Final = frozenset({"UiClick", "MouseClick", "TypeText", "KeyPress"})
_TARGET_FAILURES: Final = frozenset({"ambiguous", "not_found", "stale"})
_INSPECTION_DEFAULTS: Final = {
    "window": "",
    "query": "",
    "control_type": "",
    "context": "",
    "offset": 0,
    "limit": 20,
}
_INFORMATION_TOOLS: Final = frozenset(
    {"ReadTextFile", "GetBluetoothState", "ListBluetooth", "ListWifi", "InstantAnswer"}
)
_CLARIFICATION: Final = re.compile(
    r"^(?:уточни(?:те)?|укажи(?:те)?|скажи(?:те)?|выбери(?:те)?|пришли(?:те)?)\b",
    re.IGNORECASE,
)
_SEQUENCE_CONNECTOR: Final = re.compile(
    r"(?:,\s*(?:а\s+)?(?:потом|затем|далее|после\s+(?:этого|чего))"
    r"|\s+(?:и\s+|а\s+)?(?:потом|затем|далее|после\s+(?:этого|чего)))\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT: Final = re.compile(
    r"\s*(?:;\s*|,\s*(?:а\s+)?(?:потом|затем|далее|после\s+(?:этого|чего))\b\s*"
    r"|\s+(?:и\s+|а\s+)?(?:потом|затем|далее|после\s+(?:этого|чего))\b\s*"
    r"|\s+(?:и|and|then)\s+|,\s*)",
    re.IGNORECASE,
)
_ACTION_VERB: Final = re.compile(
    r"\b(?:созда[йть]\w*|сдела[йть]\w*|откр[оы]\w*|закр[оы]\w*|запиш\w*|напиш\w*|впиш\w*"
    r"|добав\w*|удал\w*|убер\w*|сохран\w*|скопир\w*|перемест\w*|переимену\w*|назов\w*"
    r"|включ\w*|выключ\w*|отключ\w*|постав\w*|установ\w*|настро\w*|измен\w*|смен\w*"
    r"|увелич\w*|уменьш\w*|прибав\w*|убав\w*|запуст\w*|останов\w*|перезапуст\w*"
    r"|найд\w*|поищ\w*|провер\w*|покаж\w*|прочита\w*|отправ\w*|перевед\w*|нажм\w*"
    r"|кликн\w*|выбер\w*|введ\w*|напечата\w*|скача\w*|разархивир\w*|сверн\w*|разверн\w*"
    r"|create|make|open|close|write|save|copy|move|rename|delete|remove|enable|disable"
    r"|turn|set|start|stop|run|find|search|check|show|read|send|click|type|press)\b",
    re.IGNORECASE,
)


def _original_user_request(history: Sequence[LlmMessage]) -> str:
    """Вернуть текст последнего пользовательского запроса из исходной истории."""
    for message in reversed(history):
        if message.role == LlmRole.USER and message.content.strip():
            return message.content.strip()
    return ""


def _looks_multi_step(text: str) -> bool:
    """Определить, содержит ли запрос цепочку из нескольких действий."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if _SEQUENCE_CONNECTOR.search(cleaned):
        return True
    clauses = [part.strip() for part in _CLAUSE_SPLIT.split(cleaned) if part.strip()]
    if len(clauses) < 2:
        return False
    action_clauses = sum(1 for clause in clauses if _ACTION_VERB.search(clause))
    return action_clauses >= 2


_CONTENT_CREATION: Final = re.compile(
    r"^(?:создай|напиши|сочини|составь)\s+(?:мне\s+)?"
    r"(?:рассказ|историю|сказку|стихи|стихотворение|ответ|пример|план|текст)\b",
    re.IGNORECASE,
)
_NAVIGATE_TO: Final = re.compile(
    r"^(?:(?:зайди(?:те)?|зайти|перейди(?:те)?|перейти|войди(?:те)?|войти)\s+"
    r"(?:в|во|на)\s+(?:(?:вкладку|раздел|меню|страницу)\s+)?"
    r"|открой(?:те)?\s+(?:(?:вкладку|раздел|меню|страницу|игру)\s+)?)(.+)$",
    re.IGNORECASE,
)
_CLICK_ON: Final = re.compile(
    r"^(?:кликни(?:те)?|кликнуть|нажми(?:те)?|нажать|щ[её]лкни(?:те)?|"
    r"выбери(?:те)?|выбрать)\s+(?:(?:на|по)\s+)?"
    r"(?:(?:кнопк[уе]|вкладк[уе]|пункту?|элементу?|игр[уе]|строк[уе]|"
    r"ссылк[уе]|карточк[уе]|запис[ьи])\s+)?(.+)$",
    re.IGNORECASE,
)
_TYPE_TEXT: Final = re.compile(
    r"^(?:напиши(?:те)?|написать|введи(?:те)?|ввести|напечатай(?:те)?|напечатать)\s+(.+)$",
    re.IGNORECASE,
)
_CHAT_FIELD_PREFIX: Final = re.compile(
    r"^(?:(?:ему|ей|им|мне|нам)\s+)?в\s+(?:чат|личку)\s+", re.IGNORECASE
)
_RELATIVE_TARGET: Final = re.compile(
    r"\b(?:верхн\w*|нижн\w*|перв\w*|последн\w*|втор\w*|следующ\w*|"
    r"предыдущ\w*|любой|любую|слева|справа)\b",
    re.IGNORECASE,
)
_CREATE_IN_APP: Final = re.compile(
    r"^(?:создай(?:те)?|создать|добавь(?:те)?|добавить)\s+.*\b(?:там|в н[её]м|в ней)\b",
    re.IGNORECASE,
)


def parse_ui_goals(clauses: Sequence[str]) -> tuple[UiGoal, ...]:
    """Выделить явные действия, привязанные к открытому приложению."""
    goals: list[UiGoal] = []
    for position, phrase in enumerate(clauses):
        if match := _NAVIGATE_TO.fullmatch(phrase):
            action = "navigate"
        elif match := _CLICK_ON.fullmatch(phrase):
            action = "click"
        elif match := _TYPE_TEXT.fullmatch(phrase):
            if position != len(clauses) - 1 or _CONTENT_CREATION.match(phrase):
                return ()
            text = _CHAT_FIELD_PREFIX.sub("", match[1], count=1).strip()
            if text and (text[0], text[-1]) in {("«", "»"), ("“", "”"), ('"', '"')}:
                text = text[1:-1]
            elif re.search(
                r"^как\s|\b(?:что|чтобы|в поле|в строку|в документ)\b", text, re.IGNORECASE
            ):
                return ()
            if not text.strip():
                return ()
            goals.append(UiGoal(phrase, "type", text))
            continue
        elif _CREATE_IN_APP.match(phrase):
            goals.append(UiGoal(phrase, "verify"))
            continue
        else:
            return ()
        label = match[1].strip('«»“”" .,!?')
        if action == "navigate" and re.match(
            r"^(?:люб(?:ую|ой|ое)|игру|матч|сессию)\b", label, re.IGNORECASE
        ):
            action = "enter"
        if (
            action == "enter"
            or _RELATIVE_TARGET.search(label)
            or len(label.split()) > 6
            or len(label) > 200
        ):
            label = ""
        goals.append(UiGoal(phrase, action, label))
    return tuple(goals)


def _ui_label_matches(label: str, observed: str, *, navigation: bool) -> bool:
    wanted = fold_letters(label.strip())
    actual = fold_letters(observed.strip())
    if not wanted or not actual:
        return False
    if wanted == actual or cyr_to_lat(wanted) == cyr_to_lat(actual):
        return True
    ending = {"у": "а", "ю": "я"}.get(wanted[-1]) if navigation else None
    return ending is not None and actual == wanted[:-1] + ending


def _remaining_goals(
    goals: Sequence[UiGoal],
    steps: Sequence[AgentStep],
    observed_clicks: set[int],
    named_clicks: dict[int, UiGoal],
) -> Sequence[UiGoal]:
    remaining = goals
    target_hwnd = 0
    previous_element = ""
    for index, step in enumerate(steps, 1):
        if not remaining:
            break
        if not step.ok:
            continue
        if step.tool == "RunApp" and step.window_hwnd and not target_hwnd:
            target_hwnd = step.window_hwnd
        goal = remaining[0]
        if goal.action == "type":
            text = step.arguments.get("text")
            matched = (
                step.tool == "TypeText"
                and isinstance(text, str)
                and bool(text)
                and fold_letters(text.strip()) == fold_letters(goal.label)
                and (not target_hwnd or step.window_hwnd == target_hwnd)
            )
        elif goal.action in {"enter", "verify"}:
            # Открытие карточки или меню само по себе не подтверждает результат.
            matched = False
        else:
            element = step.element or str(step.arguments.get("name", ""))
            matched = (
                step.tool == "UiClick"
                and (not target_hwnd or step.window_hwnd == target_hwnd)
                and (
                    (
                        named_clicks.get(index) is goal
                        or _ui_label_matches(
                            goal.label, element, navigation=goal.action == "navigate"
                        )
                    )
                    if goal.label
                    else bool(
                        element and element != previous_element and step.control_type != "edit"
                    )
                )
                and (goal.action != "navigate" or index in observed_clicks)
            )
            if matched:
                previous_element = element
        if matched:
            remaining = remaining[1:]
    return remaining


def _launch_keys(arguments: Mapping[str, object], *aliases: str) -> set[tuple[str, str, str]]:
    return {
        (
            cyr_to_lat(fold_letters(name.strip())),
            str(arguments.get("arguments", "")).strip(),
            str(arguments.get("working_dir", "")).strip().casefold(),
        )
        for name in (str(arguments.get("app", "")), *aliases)
        if name.strip()
    }


def unverified_action_claim(utterance: str, outcome: AgentOutcome) -> bool:
    """Не считать слова модели подтверждением действия без успешного инструмента."""
    if outcome.stop_reason != "answered":
        return False
    if _DETAIL_REQUEST.search(utterance) and not _COMMAND_REQUEST.match(utterance.strip()):
        return False
    claim = _ACTION_CLAIM.match(outcome.answer.strip())
    if claim is None:
        return False
    # «Готово» и «создала» могут представлять перевод или рассказ прямо в чате.
    # Открытие приложения и переключение радио требуют успешного инструмента.
    if claim.group().split()[-1].casefold() in {"готово", "создала"} and (
        not _COMMAND_REQUEST.match(utterance.strip())
        or (
            _CONTENT_CREATION.match(utterance.strip())
            and not re.search(r"\b(?:файл\w*|сохрани\w*)\b", utterance, re.IGNORECASE)
        )
    ):
        return False
    return not any(
        step.ok and step.tool not in _OBSERVATION_TOOLS | _INFORMATION_TOOLS
        for step in outcome.steps
    )


def unresolved_failures(outcome: AgentOutcome) -> tuple[AgentStep, ...]:
    """Не красить весь ответ из-за исправленной ошибки поиска или повторной попытки.

    Ошибка изменения считается исправленной успешным повтором того же
    инструмента. Ошибку поиска UI-цели можно исправить уточнённым селектором
    той же цели в том же окне. Посторонний успешный шаг её не скрывает.
    """
    failures: list[AgentStep] = []
    for index, step in enumerate(outcome.steps):
        if step.ok:
            continue
        later = outcome.steps[index + 1 :]
        recovered = any(
            item.ok and item.tool == step.tool and item.arguments == step.arguments
            for item in later
        )
        if step.tool == "UiClick" and step.error_reason in _TARGET_FAILURES:
            recovered = recovered or any(
                item.ok
                and item.tool == "UiClick"
                and _same_ui_name(step.arguments, item.arguments)
                and _same_window(step.arguments, step.window_hwnd, item.arguments, item.window_hwnd)
                for item in later
            )
        if step.tool in {"UiInspect", "OcrScreen", "ScreenshotWindow", "ListWindows"}:
            recovered = recovered or any(
                item.ok
                and item.tool in {"UiInspect", "OcrScreen", "ScreenshotWindow"}
                and (
                    _window_target(item.arguments) == _window_target(step.arguments)
                    or (item.tool == "OcrScreen" and not _window_target(item.arguments))
                )
                for item in later
            )
        if step.tool == "FocusWindow":
            recovered = any(
                item.ok
                and item.tool == "FocusWindow"
                and _same_window(step.arguments, step.window_hwnd, item.arguments, item.window_hwnd)
                for item in later
            )
        if not recovered:
            failures.append(step)
    return tuple(failures)


def _same_ui_name(first: Mapping[str, object], second: Mapping[str, object]) -> bool:
    first_name = str(first.get("name", "")).strip().casefold()
    second_name = str(second.get("name", "")).strip().casefold()
    return bool(first_name and second_name and cyr_to_lat(first_name) == cyr_to_lat(second_name))


def _window_target(arguments: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """Сопоставить цель наблюдения/фокуса, а не любой последующий успех."""
    if arguments.get("hwnd") and arguments.get("pid"):
        return (("hwnd", str(arguments["hwnd"])), ("pid", str(arguments["pid"])))
    target: list[tuple[str, str]] = []
    for key in ("title", "window", "process", "hwnd"):
        value = str(arguments.get(key, "")).strip().casefold()
        if value:
            target.append(("title" if key == "window" else key, value))
    return tuple(sorted(target))


def _window_handle(data: Mapping[str, object]) -> int:
    window = data.get("window")
    hwnd = window.get("hwnd") if isinstance(window, Mapping) else None
    return hwnd if isinstance(hwnd, int) and not isinstance(hwnd, bool) and hwnd > 0 else 0


def _window_pid(data: Mapping[str, object]) -> int:
    window = data.get("window")
    pid = window.get("pid") if isinstance(window, Mapping) else None
    return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else 0


def _selected_element(data: Mapping[str, object], element_id: object) -> bool:
    if not isinstance(element_id, str) or not element_id:
        return False
    selected_ids = data.get("selected_ids")
    if isinstance(selected_ids, list):
        return element_id in selected_ids
    target = data.get("named_target")
    if isinstance(target, Mapping) and target.get("element_id") == element_id:
        return target.get("selected") is True
    rows = data.get("elements")
    return bool(
        isinstance(rows, list)
        and any(
            isinstance(row, Mapping)
            and row.get("element_id") == element_id
            and row.get("selected") is True
            for row in rows
        )
    )


def _same_inspection(arguments: Mapping[str, object], target: Mapping[str, object]) -> bool:
    if not target.get("window") or arguments.keys() - (_INSPECTION_DEFAULTS.keys() | target.keys()):
        return False
    expected = {**_INSPECTION_DEFAULTS, **target}
    for key, default in expected.items():
        value = arguments.get(key, default)
        if isinstance(value, str):
            value = value.strip().casefold()
        if isinstance(default, str):
            default = default.strip().casefold()
        if type(value) is not type(default) or value != default:
            return False
    return True


def _same_window(
    first: Mapping[str, object],
    first_hwnd: int,
    second: Mapping[str, object],
    second_hwnd: int,
) -> bool:
    if first_hwnd and second_hwnd:
        return first_hwnd == second_hwnd
    return _window_target(first) == _window_target(second)


def command_answer(utterance: str, outcome: AgentOutcome) -> str:
    """Краткое подтверждение команды по результатам реально вызванных действий.

    Содержимое файлов и других информационных инструментов остаётся модели.
    Вопросы, чтение, объяснения и составные просьбы о рассказе не сокращаются.
    """
    answer = outcome.answer.strip()
    if outcome.remaining:
        summaries = [
            step.summary.strip()
            for step in outcome.steps
            if step.ok and step.tool not in _OBSERVATION_TOOLS and step.summary.strip()
        ]
        if not summaries:
            summaries = [step.summary.strip() for step in unresolved_failures(outcome)]
        remaining = ", ".join(f"«{phrase}»" for phrase in outcome.remaining)
        message = f"Осталось выполнить {remaining}."
        if answer and outcome.stop_reason != "incomplete":
            message = f"{answer} {message}"
        elif answer and ("?" in answer or _CLARIFICATION.match(answer)):
            message = f"{message} {answer}"
        return " ".join((*dict.fromkeys(summaries), message))
    if unverified_action_claim(utterance, outcome):
        failure_messages = [
            step.summary.strip() for step in outcome.steps if not step.ok and step.summary
        ]
        return " ".join(dict.fromkeys(failure_messages)) or "Не удалось выполнить действие."
    if outcome.stop_reason != "answered" or (answer and _DETAIL_REQUEST.search(utterance)):
        return answer
    if not outcome.steps:
        return answer
    if any(step.tool not in _ACTION_ONLY_TOOLS | _OBSERVATION_TOOLS for step in outcome.steps):
        return answer
    failures = unresolved_failures(outcome)
    actions = [
        step
        for step in outcome.steps
        if step.tool not in _OBSERVATION_TOOLS and (step.ok or step in failures)
    ]
    if not actions:
        return answer
    parts = [
        step.summary.strip() or ("Готово." if step.ok else "Не удалось выполнить действие.")
        for step in actions
    ]
    # A completed first step must not hide the question needed for the next one.
    parts.extend(
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", answer)
        if "?" in sentence or _CLARIFICATION.match(sentence.strip())
    )
    return " ".join(dict.fromkeys(parts))


def run_agent(
    history: list[LlmMessage],
    tools: Sequence[LlmTool],
    *,
    complete: Callable[[Sequence[LlmMessage], Sequence[LlmTool]], LlmResponse],
    execute: Callable[[str, Mapping[str, object]], ActionReply],
    max_steps: int,
    cancel: Callable[[], bool] = lambda: False,
    on_step_start: Callable[[int, str, Mapping[str, object]], None] | None = None,
    on_step: Callable[[int, AgentStep], None] | None = None,
    app_open: Mapping[str, object] | None = None,
    app_alias: str = "",
    ui_goals: Sequence[UiGoal] = (),
    finish_after_launch: bool = False,
) -> AgentOutcome:
    """Крутить «вызов → исполнение → результат» до ответа словами или лимита.

    ``complete`` зовёт модель (замыкание над клиентом и параметрами), ``execute``
    исполняет действие через реестр (с правами и подтверждением опасных). ``cancel``
    проверяется перед каждым обращением к модели и каждым действием, поэтому «стоп»
    рвёт цикл на ближайшей границе. ``on_step_start``/``on_step`` — крючки лога
    шагов; маскировку аргументов делает вызывающая сторона.
    """
    convo = list(history)
    steps: list[AgentStep] = []
    failed_focus: tuple[tuple[str, str], ...] | None = None
    failed_focus_hwnd = 0
    blocked_inputs = 0
    attempts: dict[tuple[str, str, str], int] = {}
    snapshots: dict[tuple[tuple[str, str], ...], str] = {}
    inspections: dict[tuple[tuple[tuple[str, str], ...], bool], ActionReply] = {}
    recovery_reads: set[tuple[str, str, str]] = set()
    replanned: set[tuple[str, str, str]] = set()
    available = {tool.name for tool in tools}
    automatic_reads = 0
    post_click_target: Mapping[str, object] | None = None
    named_attempts: set[tuple[UiGoal, str, str]] = set()
    repeated_reads: dict[tuple[str, str], int] = {}
    observed_clicks: set[int] = set()
    named_clicks: dict[int, UiGoal] = {}
    launched: set[tuple[str, str, str]] = set()
    redirected_launches: set[tuple[str, str, str]] = set()
    asked_to_finish = False
    nudged_at_step = -1
    original_request = _original_user_request(history)
    multi_step = not ui_goals and _looks_multi_step(original_request)
    app_hwnd = 0
    app_pid = 0
    app_title = ""
    selected_edit: tuple[int, int] | None = None
    requires_draft = any(goal.action == "type" for goal in ui_goals)

    def pending_goals() -> Sequence[UiGoal]:
        return _remaining_goals(ui_goals, steps, observed_clicks, named_clicks)

    def goal_outcome(answer: str, reason: str) -> AgentOutcome:
        remaining = tuple(goal.phrase for goal in pending_goals())
        return AgentOutcome(answer, tuple(steps), reason, remaining)

    def app_target() -> dict[str, object]:
        target: dict[str, object] = {"window": app_title}
        if app_hwnd and app_pid:
            target.update(hwnd=app_hwnd, pid=app_pid)
        return target

    def invoke(
        name: str, arguments: Mapping[str, object], *, tool_call_id: str = ""
    ) -> ActionReply:
        nonlocal selected_edit, app_hwnd, app_pid, app_title
        if on_step_start is not None:
            on_step_start(len(steps) + 1, name, arguments)
        reply = execute(name, arguments)
        hwnd = _window_handle(reply.data)
        if (
            (app_open is not None or ui_goals)
            and name == "RunApp"
            and hwnd
            and not app_hwnd
            and reply.ok
        ):
            app_hwnd = hwnd
            app_pid = _window_pid(reply.data)
            app_title = str(reply.data.get("title", ""))
        if name in _EDIT_SELECTION_CHANGERS:
            selected_edit = None
            if (
                name == "UiClick"
                and reply.ok
                and reply.data.get("control_type") == "edit"
                and (pid := _window_pid(reply.data))
                and app_hwnd
                and hwnd == app_hwnd
            ):
                selected_edit = (hwnd, pid)
        if name == "UiInspect" and reply.ok and reply.data.get("snapshot"):
            inspections[_window_target(arguments), arguments.get("visual") is True] = reply
        if reply.data.get("snapshot") or (
            reply.ok and name in {"UiInspect", "OcrScreen", "ScreenshotWindow"}
        ):
            state = str(reply.data.get("snapshot") or reply.content or reply.for_agent)
            snapshots[_window_target(arguments)] = state
        reason = str(reply.data.get("reason", "")) if not reply.ok else ""
        step = AgentStep(
            tool=name,
            arguments=arguments,
            ok=reply.ok,
            result=reply.for_agent,
            summary=reply.spoken.strip() or ("Готово." if reply.ok else "Не удалось выполнить."),
            window_hwnd=hwnd,
            error_reason=reason,
            element=str(reply.data.get("element", "")),
            control_type=str(reply.data.get("control_type", "")),
        )
        steps.append(step)
        if on_step is not None:
            on_step(len(steps), step)
        model_result = step.result
        if name == "RunApp" and hwnd and reply.data.get("title"):
            model_result += f' Найдено окно «{reply.data["title"]}».'
        convo.append(_result_message(name, model_result, tool_call_id=tool_call_id))
        if name == "RunApp" and (
            (not reply.ok and reply.data.get("launch_requested"))
            or (ui_goals and (hwnd or reason == "window_ambiguous"))
        ):
            launched.update(
                _launch_keys(
                    arguments,
                    str(reply.data.get("app_id", "")),
                    str(reply.data.get("name", "")),
                    app_alias if arguments is app_open else "",
                )
            )
        return reply

    def inspect_window(
        arguments: Mapping[str, object], goal: UiGoal | None = None, *, visual: bool = False
    ) -> ActionReply | None:
        nonlocal automatic_reads
        if "UiInspect" not in available or automatic_reads >= max_steps or cancel():
            return None
        automatic_reads += 1
        selectors: dict[str, object] = {"window": str(arguments.get("window", "")), "query": ""}
        if arguments.get("hwnd") and arguments.get("pid"):
            selectors.update(hwnd=arguments["hwnd"], pid=arguments["pid"])
        if goal and goal.label and goal.action != "type":
            selectors.update(target_name=goal.label, target_navigation=goal.action == "navigate")
        if visual:
            selectors["visual"] = True
        return invoke("UiInspect", selectors)

    def observe_click(
        arguments: Mapping[str, object],
        reply: ActionReply,
        pending: Sequence[UiGoal],
        *,
        named: bool = False,
    ) -> ActionReply | None:
        nonlocal post_click_target
        click_index = len(steps)
        target: dict[str, object] = {"window": str(arguments.get("window", ""))}
        if app_hwnd and _window_handle(reply.data) == app_hwnd:
            target = app_target()
        elif not target["window"] and isinstance(window := reply.data.get("window"), Mapping):
            target["window"] = str(window.get("title", ""))
        current = pending[0] if pending else None
        clicked_name = steps[-1].element or str(arguments.get("name", ""))
        navigating = bool(
            current
            and current.action == "navigate"
            and (
                named
                or not current.label
                or _ui_label_matches(current.label, clicked_name, navigation=True)
            )
        )
        following = pending[1:] if navigating else pending_goals()
        next_goal = following[0] if following else None
        visual = reply.data.get("visual") is True
        previous = inspections.get((_window_target(target), visual))
        previous_snapshot = previous.data.get("snapshot") if previous else None
        element_id = reply.data.get("element_id")
        observed = inspect_window(target, next_goal, visual=visual)
        if (
            navigating
            and observed is not None
            and observed.ok
            and observed.data.get("snapshot") == previous_snapshot
            and not _selected_element(observed.data, element_id)
            and automatic_reads < max_steps
            and not cancel()
        ):
            time.sleep(0.16)
            observed = inspect_window(target, next_goal, visual=visual) or observed
        if (
            observed is not None
            and observed.ok
            and _same_observed_window(observed, _window_handle(reply.data), _window_pid(reply.data))
            and (snapshot := observed.data.get("snapshot"))
        ):
            changed = bool(
                previous
                and _same_observed_window(
                    previous, _window_handle(reply.data), _window_pid(reply.data)
                )
                and snapshot != previous_snapshot
            )
            if changed or _selected_element(observed.data, element_id):
                observed_clicks.add(click_index)
            if changed and not visual:
                post_click_target = target
        return observed

    def inspect_after_failure(arguments: Mapping[str, object]) -> ActionReply | None:
        observed = inspect_window(arguments)
        if (
            observed is not None
            and observed.ok
            and observed.data.get("actionable_total", observed.data.get("total")) == 0
        ):
            observed = inspect_window(arguments, visual=True) or observed
        if observed is None:
            return None
        convo.append(
            LlmMessage.user(
                "Предыдущая цель не выбрана, действие не выполнено. Перепланируй по наблюдению: "
                "проверь текущий раздел, поисковый запрос и фильтры. Можно изменить мешающий "
                "поиск или фильтр, если это нужно для просьбы пользователя; не удаляй содержимое "
                "документа или сообщения. Выбери адресуемый элемент или другой наблюдённый путь. "
                "После изменения интерфейса прочитай его снова. Не повторяй прежний селектор "
                "без изменения состояния. Не проси точное название, если мешает состояние окна."
            )
        )
        return observed

    def run_named_clicks(state: ActionReply | None = None) -> ActionReply | None:
        if not app_hwnd or not app_title or "UiClick" not in available:
            return None
        target = app_target()
        while (pending := pending_goals()) and not cancel():
            goal = pending[0]
            if not goal.label or goal.action == "type":
                if state is None:
                    observed = inspect_window(target)
                    if (
                        observed is not None
                        and not observed.timed_out
                        and observed.data.get("actionable_total", observed.data.get("total")) == 0
                    ):
                        observed = inspect_window(target, visual=True) or observed
                    if observed is not None and observed.timed_out:
                        return observed
                break
            observed = state
            if (
                observed is None
                or observed.data.get("target_name") != goal.label
                or observed.data.get("target_navigation") is not (goal.action == "navigate")
            ):
                observed = inspect_window(target, goal)
            if observed is None or cancel():
                break
            if observed.timed_out:
                return observed
            element = _named_click_target(observed, goal, app_hwnd, app_pid)
            if (
                element is None
                and observed.ok
                and observed.data.get("visual") is not True
                and observed.data.get("target_matches") == 0
                and observed.data.get("target_unavailable") is not True
            ):
                visual = inspect_window(target, goal, visual=True)
                if visual is not None:
                    if visual.timed_out:
                        return visual
                    observed = visual
                    element = _named_click_target(visual, goal, app_hwnd, app_pid)
            if element is None:
                break
            key = (goal, element[1], str(observed.data.get("snapshot", "")))
            if key in named_attempts or cancel():
                break
            named_attempts.add(key)
            reply = invoke("UiClick", {**target, "name": element[0], "element_id": element[1]})
            if reply.timed_out:
                return reply
            if cancel() or not _same_observed_window(reply, app_hwnd, app_pid):
                break
            named_clicks[len(steps)] = goal
            state = (
                observe_click(target, reply, pending, named=True)
                if goal.action == "navigate"
                else None
            )
            if state is not None and state.timed_out:
                return state
            if len(pending) == len(pending_goals()):
                break
        return None

    if app_open is not None and not cancel():
        opened = invoke("RunApp", app_open)
        if cancel():
            return AgentOutcome("", tuple(steps), "cancelled")
        if opened.timed_out:
            return goal_outcome(opened.spoken, "timeout")
        if not opened.ok and app_open.get("window_wait_ms"):
            return goal_outcome(opened.spoken if not ui_goals else "", "incomplete")
        if opened.ok and app_open.get("window_wait_ms") and not app_hwnd:
            return goal_outcome("Не удалось выбрать окно для следующих действий.", "stalled")
        if opened.ok:
            if failure := run_named_clicks():
                return goal_outcome(failure.spoken, "timeout")
            if cancel():
                return AgentOutcome("", tuple(steps), "cancelled")
            if (ui_goals and not pending_goals()) or finish_after_launch:
                return goal_outcome("", "answered")

    for _ in range(max(1, max_steps)):
        if cancel():
            return AgentOutcome("", tuple(steps), "cancelled")
        remaining = pending_goals()
        model_convo = convo
        if steps and remaining:
            checklist = "\n".join(f"- {goal.phrase}" for goal in remaining)
            model_convo = [
                *convo,
                LlmMessage.user(
                    f"Оставшиеся шаги исходной команды по проверенным действиям:\n{checklist}\n"
                    "Продолжай с первого оставшегося шага по наблюдению. "
                    "Завершай текстом, если все шаги подтверждены или нужно уточнение."
                ),
            ]
        elif steps and multi_step and nudged_at_step != len(steps):
            model_convo = [
                *convo,
                LlmMessage.user(
                    f"Сверься с исходным запросом пользователя: «{original_request}». "
                    "Если остались невыполненные шаги — вызови следующий инструмент. "
                    "Отвечай текстом только когда выполнены все части запроса или нужно уточнение."
                ),
            ]
        response = complete(model_convo, tools)
        if cancel():
            return AgentOutcome("", tuple(steps), "cancelled")
        if not response.has_tool_calls:
            answer = response.text.strip()
            if remaining:
                if (
                    steps
                    and not asked_to_finish
                    and "?" not in answer
                    and not _CLARIFICATION.match(answer)
                ):
                    asked_to_finish = True
                    convo.append(
                        LlmMessage.user(
                            "Текстовый ответ не подтверждает оставшиеся действия. "
                            "Продолжи по последнему наблюдению или явно укажи препятствие."
                        )
                    )
                    continue
                return goal_outcome(answer, "incomplete")
            ok_steps = sum(1 for step in steps if step.ok and step.tool not in _OBSERVATION_TOOLS)
            if (
                multi_step
                and ok_steps <= 1
                and nudged_at_step != len(steps)
                and "?" not in answer
                and not _CLARIFICATION.match(answer)
            ):
                nudged_at_step = len(steps)
                convo.append(
                    LlmMessage.user(
                        f"Выполнена не вся цепочка исходного запроса «{original_request}». "
                        "Учти результат предыдущего шага, условия и альтернативные ветки запроса "
                        "(например «если ..., то ...») и выполни оставшиеся действия через "
                        "инструменты. Если продолжить невозможно, коротко объясни причину."
                    )
                )
                continue
            return goal_outcome(answer, "answered")
        text = response.text.strip()
        calls = tuple(
            LlmToolCall(
                name=call.name,
                arguments=call.arguments,
                call_id=call.call_id or f"call_{len(steps)}_{idx}",
            )
            for idx, call in enumerate(response.tool_calls, 1)
        )
        convo.append(LlmMessage.assistant(text, tool_calls=calls))
        answered_ids: set[str] = set()

        def append_tool_result(
            call_obj: LlmToolCall, message: str, _answered: set[str] = answered_ids
        ) -> None:
            _answered.add(call_obj.call_id)
            convo.append(_result_message(call_obj.name, message, tool_call_id=call_obj.call_id))

        for position, call in enumerate(calls):
            if cancel():
                return AgentOutcome("", tuple(steps), "cancelled")
            arguments = dict(call.arguments)
            if app_open is not None and call.name not in available:
                append_tool_result(call, "Этот инструмент недоступен.")
                break
            if app_title and call.name in {"UiInspect", "UiClick"}:
                arguments.update(app_target())
            if app_hwnd and app_pid:
                if call.name == "FocusWindow":
                    arguments = {"hwnd": app_hwnd, "pid": app_pid}
                elif call.name in {"TypeText", "KeyPress"}:
                    arguments.update(expected_hwnd=app_hwnd, expected_pid=app_pid)
                elif call.name == "MouseClick":
                    arguments.update(expected_hwnd=app_hwnd, expected_pid=app_pid, surface_hwnd=0)
            if requires_draft and call.name == "KeyPress":
                combo = str(arguments.get("combo", "")).casefold()
                if re.search(r"\b(?:enter|return|ввод|энтер)\b", combo):
                    append_tool_result(call, "Для этой команды отправлять текст не нужно.")
                    break
            if requires_draft and call.name == "TypeText":
                pending = pending_goals()
                draft = pending[0].label if pending and pending[0].action == "type" else ""
                proposed = arguments.get("text")
                if (
                    selected_edit is None
                    or not draft
                    or "\r" in draft
                    or "\n" in draft
                    or not isinstance(proposed, str)
                    or fold_letters(proposed.strip()) != fold_letters(draft)
                ):
                    append_tool_result(
                        call, "Выбери поле ввода в запрошенном окне и передай исходный текст."
                    )
                    break
                arguments["text"] = draft
                arguments["expected_hwnd"], arguments["expected_pid"] = selected_edit
            launch_keys = _launch_keys(arguments) & launched if call.name == "RunApp" else set()
            if launch_keys:
                if launch_keys <= redirected_launches:
                    return goal_outcome("Запуск уже был запрошен.", "stalled")
                redirected_launches.update(launch_keys)
                append_tool_result(
                    call,
                    "Запуск или выбор этого приложения уже был запрошен. "
                    "Проверь текущее окно через ListWindows или UiInspect и продолжай с него.",
                )
                break
            recent_target, post_click_target = post_click_target, None
            if (
                call.name == "UiInspect"
                and recent_target is not None
                and _same_inspection(arguments, recent_target)
                and not (remaining and remaining[0].label)
            ):
                append_tool_result(
                    call,
                    "Последнее наблюдение этого окна уже приведено после клика. "
                    "Используй его для следующего шага. Если окно ещё загружается, "
                    "можно запросить новое чтение.",
                )
                continue
            pending = pending_goals()
            named_goal = (
                pending[0] if pending and pending[0].action in {"click", "navigate"} else None
            )
            if call.name == "UiInspect" and app_hwnd and named_goal and named_goal.label:
                arguments.update(
                    target_name=named_goal.label, target_navigation=named_goal.action == "navigate"
                )
            if failed_focus is not None and call.name in _FOCUS_INPUT_TOOLS:
                blocked_inputs += 1
                append_tool_result(
                    call,
                    "НЕ ВЫПОЛНЕНО: окно не получило фокус. Сначала успешно вызови "
                    "FocusWindow для нужного окна. Остальные вызовы этого хода не выполнены.",
                )
                if blocked_inputs >= 2:
                    return goal_outcome(
                        "Не удалось выбрать нужное окно. Ввод остановлен.", "stalled"
                    )
                break
            signature = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
            key = (
                call.name,
                signature,
                (
                    snapshots.get(_window_target(arguments), "")
                    if call.name in _UI_EFFECT_TOOLS
                    else ""
                ),
            )
            if attempts.get(key, 0) >= 2 and call.name not in _OBSERVATION_TOOLS:
                if "UiInspect" in available and key not in replanned:
                    replanned.add(key)
                    append_tool_result(
                        call,
                        "НЕ ВЫПОЛНЕНО: этот вызов уже повторялся без результата. "
                        "Остальные вызовы набора пропущены. Изучи состояние нужного окна "
                        "без фильтра по имени, проверь поиск/фильтры/раздел и выбери другой "
                        "наблюдённый путь. Продолжай только при фактическом прогрессе.",
                    )
                    break
                return goal_outcome(
                    "Действие повторяется без результата. Остановилась, чтобы не нажимать лишнее.",
                    "stalled",
                )
            answered_ids.add(call.call_id)
            reply = invoke(call.name, arguments, tool_call_id=call.call_id)
            if call.name == "FocusWindow":
                if not reply.ok:
                    failed_focus = _window_target(arguments)
                    failed_focus_hwnd = _window_handle(reply.data)
                elif (
                    failed_focus_hwnd == _window_handle(reply.data)
                    if failed_focus_hwnd and _window_handle(reply.data)
                    else failed_focus == _window_target(arguments)
                ):
                    failed_focus = None
                    failed_focus_hwnd = 0
                    blocked_inputs = 0
            if not reply.ok or call.name in _NO_DUPLICATE_TOOLS:
                attempts[key] = attempts.get(key, 0) + 1
            else:
                attempts.pop(key, None)
            if cancel():
                return AgentOutcome("", tuple(steps), "cancelled")
            if reply.timed_out:
                return goal_outcome(
                    reply.spoken or "Действие не ответило вовремя. Остановилась.",
                    "timeout",
                )
            observed: ActionReply | None = None
            if reply.ok and call.name == "UiClick" and reply.data.get("clicked"):
                element_id = reply.data.get("element_id")
                before = inspections.get(
                    (_window_target(arguments), reply.data.get("visual") is True)
                )
                if before is not None and pending and isinstance(element_id, str):
                    named_attempts.add(
                        (pending[0], element_id, str(before.data.get("snapshot", "")))
                    )
                observed = observe_click(arguments, reply, pending)
                if cancel():
                    return AgentOutcome("", tuple(steps), "cancelled")
                if observed is not None and observed.timed_out:
                    return goal_outcome(
                        observed.spoken or "Не удалось проверить состояние окна вовремя.",
                        "timeout",
                    )
            elif reply.ok and call.name == "UiInspect":
                observed = reply
            elif reply.ok and call.name in {"TypeText", "KeyPress"} and app_hwnd:
                pending = pending_goals()
                if pending and pending[0].action in {"click", "navigate"} and pending[0].label:
                    observed = inspect_window(app_target(), pending[0])
            if observed is not None and app_hwnd:
                if observed.timed_out:
                    return goal_outcome(observed.spoken, "timeout")
                if failure := run_named_clicks(observed):
                    return goal_outcome(failure.spoken, "timeout")
                if cancel():
                    return AgentOutcome("", tuple(steps), "cancelled")
                if len(pending_goals()) < len(pending) and position + 1 < len(response.tool_calls):
                    convo.append(
                        LlmMessage.user("Интерфейс изменился. Используй свежее наблюдение.")
                    )
                    if not pending_goals():
                        return goal_outcome("", "answered")
                    break
            if call.name == "UiInspect" and app_hwnd and reply.ok and reply.data.get("snapshot"):
                read_key = (signature, str(reply.data["snapshot"]))
                repeated_reads[read_key] = repeated_reads.get(read_key, 0) + 1
                if repeated_reads[read_key] >= 2:
                    convo.append(
                        LlmMessage.user(
                            "Повторное чтение вернуло тот же снимок. Выбери другой наблюдаемый "
                            "путь или сообщи, какая цель недоступна."
                        )
                    )
                if repeated_reads[read_key] >= 3:
                    return goal_outcome("Состояние окна не меняется.", "stalled")
            if not reply.ok:
                skipped = response.tool_calls[position + 1 :]
                if skipped:
                    convo.append(
                        LlmMessage.user(
                            "Из-за ошибки НЕ ВЫПОЛНЕНЫ: "
                            + ", ".join(item.name for item in skipped)
                            + ". Перепланируй по фактическому результату; "
                            "не считай их выполненными."
                        )
                    )
                if call.name in _UI_EFFECT_TOOLS and reply.data.get("reason") in _TARGET_FAILURES:
                    failed_state = snapshots.get(_window_target(arguments), "")
                    failed_key = (call.name, signature, failed_state)
                    attempts[failed_key] = 2
                    if failed_key not in recovery_reads:
                        recovery_reads.add(failed_key)
                        observed = inspect_after_failure(arguments)
                        if observed is not None and observed.timed_out:
                            return goal_outcome(
                                observed.spoken or "Не удалось прочитать окно вовремя.",
                                "timeout",
                            )
                break
            if ui_goals and not pending_goals():
                return goal_outcome("", "answered")
        for skipped_call in calls:
            if skipped_call.call_id not in answered_ids:
                append_tool_result(skipped_call, "Пропущено из-за остановки предыдущего шага.")
    return goal_outcome(_EXHAUSTED_MESSAGE, "max_steps")


def _same_observed_window(observed: ActionReply, hwnd: int, pid: int) -> bool:
    return (
        observed.ok
        and hwnd > 0
        and _window_handle(observed.data) == hwnd
        and (not pid or _window_pid(observed.data) == pid)
    )


def _named_click_target(
    observed: ActionReply, goal: UiGoal, hwnd: int, pid: int
) -> tuple[str, str] | None:
    if (
        not _same_observed_window(observed, hwnd, pid)
        or not observed.data.get("snapshot")
        or observed.data.get("target_name") != goal.label
        or observed.data.get("target_navigation") is not (goal.action == "navigate")
    ):
        return None
    target = observed.data.get("named_target")
    if not isinstance(target, Mapping):
        return None
    name, element_id = target.get("name"), target.get("element_id")
    if isinstance(name, str) and name and isinstance(element_id, str) and element_id:
        return name, element_id
    return None


def _result_message(tool: str, result: str, *, tool_call_id: str = "") -> LlmMessage:
    """Результат инструмента обратно в диалог.

    Если задан ``tool_call_id``, возвращает парное ``tool``-сообщение к
    ``assistant.tool_calls`` — иначе часть моделей начинает копировать текстовый
    шаблон «Выполняю: ...» вместо реальных вызовов инструментов. Для внутренних
    шагов без ``assistant.tool_calls`` остаётся ``user``-сообщение.
    """
    limit = 6000 if tool == "UiInspect" else _RESULT_CLIP
    clipped = result if len(result) <= limit else result[:limit] + "…"
    if tool_call_id:
        return LlmMessage.tool(clipped, tool_call_id=tool_call_id, name=tool)
    return LlmMessage(role=LlmRole.USER, content=f"[результат «{tool}»] {clipped}")
