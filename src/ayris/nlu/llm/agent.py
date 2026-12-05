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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ayris.nlu.llm.base import LlmMessage, LlmRole

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ayris.nlu.llm.base import LlmResponse, LlmTool
    from ayris.nlu.llm.tools import ActionReply

__all__ = [
    "AgentOutcome",
    "AgentStep",
    "command_answer",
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


@dataclass(frozen=True, slots=True)
class AgentOutcome:
    """Итог хода агента: финальный ответ, пройденные шаги и причина остановки."""

    answer: str
    steps: tuple[AgentStep, ...]
    stop_reason: str  # "answered" | "max_steps" | "cancelled" | "stalled" | "timeout"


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
_NO_DUPLICATE_TOOLS: Final = frozenset({"UiClick", "RunApp", "OpenURL", "OpenTextFile"})
_INFORMATION_TOOLS: Final = frozenset(
    {"ReadTextFile", "GetBluetoothState", "ListBluetooth", "ListWifi", "InstantAnswer"}
)
_CLARIFICATION: Final = re.compile(
    r"^(?:уточни(?:те)?|укажи(?:те)?|скажи(?:те)?|выбери(?:те)?|пришли(?:те)?)\b",
    re.IGNORECASE,
)
_CONTENT_CREATION: Final = re.compile(
    r"^(?:создай|напиши|сочини|составь)\s+(?:мне\s+)?"
    r"(?:рассказ|историю|сказку|стихи|стихотворение|ответ|пример|план|текст)\b",
    re.IGNORECASE,
)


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

    Ошибка изменения считается исправленной только успешным повтором того же
    инструмента с теми же параметрами. Посторонний успешный шаг её не скрывает.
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


def _window_target(arguments: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """Сопоставить цель наблюдения/фокуса, а не любой последующий успех."""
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
    if unverified_action_claim(utterance, outcome):
        failure_messages = [
            step.summary.strip() for step in outcome.steps if not step.ok and step.summary
        ]
        return " ".join(dict.fromkeys(failure_messages)) or "Не удалось выполнить действие."
    if outcome.stop_reason != "answered" or _DETAIL_REQUEST.search(utterance):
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
    observation = ""
    for _ in range(max(1, max_steps)):
        if cancel():
            return AgentOutcome("", tuple(steps), "cancelled")
        response = complete(convo, tools)
        if cancel():
            return AgentOutcome("", tuple(steps), "cancelled")
        if not response.has_tool_calls:
            return AgentOutcome(response.text.strip(), tuple(steps), "answered")
        text = response.text.strip()
        assistant_content = text or f"Выполняю: {', '.join(c.name for c in response.tool_calls)}"
        convo.append(LlmMessage.assistant(assistant_content))
        for position, call in enumerate(response.tool_calls):
            if cancel():
                return AgentOutcome("", tuple(steps), "cancelled")
            arguments = dict(call.arguments)
            if failed_focus is not None and call.name in _FOCUS_INPUT_TOOLS:
                blocked_inputs += 1
                convo.append(
                    _result_message(
                        call.name,
                        "НЕ ВЫПОЛНЕНО: окно не получило фокус. Сначала успешно вызови "
                        "FocusWindow для нужного окна. Остальные вызовы этого хода не выполнены.",
                    )
                )
                if blocked_inputs >= 2:
                    return AgentOutcome(
                        "Не удалось выбрать нужное окно. Ввод остановлен.", tuple(steps), "stalled"
                    )
                break
            signature = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
            key = (call.name, signature, observation if call.name == "UiClick" else "")
            if attempts.get(key, 0) >= 2 and call.name not in _OBSERVATION_TOOLS:
                return AgentOutcome(
                    "Действие повторяется без результата. Остановилась, чтобы не нажимать лишнее.",
                    tuple(steps),
                    "stalled",
                )
            index = len(steps) + 1
            if on_step_start is not None:
                on_step_start(index, call.name, arguments)
            reply = execute(call.name, arguments)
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
            if reply.ok and call.name in {"UiInspect", "OcrScreen", "ScreenshotWindow"}:
                observation = reply.content or reply.for_agent
            step = AgentStep(
                tool=call.name,
                arguments=arguments,
                ok=reply.ok,
                result=reply.for_agent,
                summary=reply.spoken.strip()
                or ("Готово." if reply.ok else "Не удалось выполнить."),
                window_hwnd=_window_handle(reply.data),
            )
            steps.append(step)
            if on_step is not None:
                on_step(index, step)
            convo.append(_result_message(call.name, step.result))
            if cancel():
                return AgentOutcome("", tuple(steps), "cancelled")
            if reply.timed_out:
                return AgentOutcome(
                    reply.spoken or "Действие не ответило вовремя. Остановилась.",
                    tuple(steps),
                    "timeout",
                )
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
                break
    return AgentOutcome(_EXHAUSTED_MESSAGE, tuple(steps), "max_steps")


def _result_message(tool: str, result: str) -> LlmMessage:
    """Результат инструмента обратно в диалог обычным ``user``-сообщением.

    Не ``tool``-ролью: шов :class:`LlmMessage` не несёт идентификатор вызова, а
    облачный API отвергает ``tool`` без парного ``assistant``-хода с ``tool_calls``.
    Для первого облачного агента текстовой обратной связи достаточно.
    """
    clipped = result if len(result) <= _RESULT_CLIP else result[:_RESULT_CLIP] + "…"
    return LlmMessage(role=LlmRole.USER, content=f"[результат «{tool}»] {clipped}")
