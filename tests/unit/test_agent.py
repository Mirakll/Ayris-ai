"""Цикл агента: шаги, финальный ответ, лимит и отмена — на подставных функциях.

Модель и исполнение действий приходят в :func:`run_agent` замыканиями, поэтому
весь цикл проверяется без сети, без Windows и без живой модели: сценарный клиент
отдаёт заготовленные ответы, рекордер пишет исполненные вызовы.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ayris.nlu.llm.agent import (
    AgentOutcome,
    AgentStep,
    command_answer,
    parse_ui_goals,
    run_agent,
    unresolved_failures,
    unverified_action_claim,
)
from ayris.nlu.llm.base import LlmMessage, LlmResponse, LlmRole, LlmTool, LlmToolCall
from ayris.nlu.llm.tools import ActionReply, parse_open_sequence

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

pytestmark = pytest.mark.unit


def _seed() -> list[LlmMessage]:
    return [LlmMessage(role=LlmRole.USER, content="сделай что-нибудь")]


def _tool(tool: str, **arguments: object) -> LlmResponse:
    return LlmResponse(tool_calls=(LlmToolCall(name=tool, arguments=dict(arguments)),))


class _Scripted:
    """Отдаёт заготовленные ответы по очереди; запоминает длину каждого диалога."""

    def __init__(self, *responses: LlmResponse) -> None:
        self._responses = list(responses)
        self.seen: list[int] = []

    def __call__(self, history: Sequence[LlmMessage], tools: Sequence[object]) -> LlmResponse:
        self.seen.append(len(history))
        return self._responses.pop(0)


class _Recorder:
    """Исполнение действий: пишет вызовы, отдаёт заданный ответ."""

    def __init__(self, reply: ActionReply | None = None) -> None:
        self.calls: list[tuple[str, Mapping[str, object]]] = []
        self._reply = reply if reply is not None else ActionReply(ok=True, spoken="готово")

    def __call__(self, name: str, arguments: Mapping[str, object]) -> ActionReply:
        self.calls.append((name, dict(arguments)))
        return self._reply


class TestLoop:
    def test_answers_without_tools(self) -> None:
        model = _Scripted(LlmResponse(text="Готово, сделала."))
        recorder = _Recorder()
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert outcome.stop_reason == "answered"
        assert outcome.answer == "Готово, сделала."
        assert outcome.steps == ()
        assert recorder.calls == []

    def test_runs_one_tool_then_answers(self) -> None:
        model = _Scripted(_tool("CreateFolder", path="C:/x"), LlmResponse(text="Создала папку."))
        recorder = _Recorder(ActionReply(ok=True, spoken="Создала папку x."))
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert outcome.stop_reason == "answered"
        assert outcome.answer == "Создала папку."
        assert [step.tool for step in outcome.steps] == ["CreateFolder"]
        assert recorder.calls == [("CreateFolder", {"path": "C:/x"})]

    def test_result_is_fed_back_to_the_model(self) -> None:
        model = _Scripted(_tool("ReadTextFile", path="C:/a.txt"), LlmResponse(text="ответ"))
        recorder = _Recorder(ActionReply(ok=True, spoken="Прочитала.", content="СЕКРЕТ-ТЕКСТ"))
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert outcome.steps[0].result == "Прочитала. СЕКРЕТ-ТЕКСТ"
        assert outcome.steps[0].summary == "Прочитала."
        # второй вызов модели увидел более длинный диалог — результат доехал
        assert model.seen == [1, 3]

    def test_stops_at_max_steps(self) -> None:
        model = _Scripted(*[_tool("ListDir", path="C:/x") for _ in range(10)])
        recorder = _Recorder()
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=3)
        assert outcome.stop_reason == "max_steps"
        assert len(outcome.steps) == 3
        assert "шаг" in outcome.answer.casefold()

    def test_cancel_stops_before_calling_the_model(self) -> None:
        model = _Scripted(LlmResponse(text="не должно прозвучать"))
        recorder = _Recorder()
        outcome = run_agent(
            _seed(), (), complete=model, execute=recorder, max_steps=5, cancel=lambda: True
        )
        assert outcome.stop_reason == "cancelled"
        assert outcome.steps == ()
        assert model.seen == []

    def test_failed_tool_is_fed_back(self) -> None:
        model = _Scripted(_tool("DeleteFile", path="C:/x"), LlmResponse(text="не вышло"))
        recorder = _Recorder(ActionReply(ok=False, spoken="Не нашла.", error="not found"))
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert outcome.steps[0].ok is False
        assert "ошибка" in outcome.steps[0].result
        assert outcome.answer == "не вышло"


class TestStepHooks:
    def test_callbacks_fire_per_step(self) -> None:
        model = _Scripted(_tool("ListDir", path="C:/x"), LlmResponse(text="вот"))
        recorder = _Recorder()
        starts: list[tuple[int, str, Mapping[str, object]]] = []
        steps: list[tuple[int, AgentStep]] = []
        run_agent(
            _seed(),
            (),
            complete=model,
            execute=recorder,
            max_steps=5,
            on_step_start=lambda index, tool, args: starts.append((index, tool, dict(args))),
            on_step=lambda index, step: steps.append((index, step)),
        )
        assert starts == [(1, "ListDir", {"path": "C:/x"})]
        assert [index for index, _ in steps] == [1]
        assert steps[0][1].tool == "ListDir"


class TestCommandRecovery:
    def test_failed_focus_skips_the_rest_of_the_batch(self) -> None:
        model = _Scripted(
            LlmResponse(
                tool_calls=(
                    LlmToolCall(name="FocusWindow", arguments={"title": "Steam"}),
                    LlmToolCall(name="TypeText", arguments={"text": "Portal"}),
                    LlmToolCall(name="KeyPress", arguments={"keys": "enter"}),
                )
            ),
            LlmResponse(text="Окно недоступно."),
        )
        recorder = _Recorder(ActionReply(ok=False, spoken="Окно не получило фокус."))
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert [name for name, _ in recorder.calls] == ["FocusWindow"]
        assert outcome.stop_reason == "answered"
        assert len(unresolved_failures(outcome)) == 1

    @pytest.mark.parametrize("recovered_hwnd", [101, 202])
    def test_focus_recovery_tracks_the_window_not_the_search_arguments(
        self, recovered_hwnd: int
    ) -> None:
        model = _Scripted(
            _tool("FocusWindow", title="Steam"),
            _tool("FocusWindow", process="steam.exe"),
            _tool("TypeText", text="Portal"),
            LlmResponse(text="Готово."),
        )
        replies = [
            ActionReply(ok=False, spoken="Не получила фокус.", data={"window": {"hwnd": 101}}),
            ActionReply(ok=True, spoken="Выбрала окно.", data={"window": {"hwnd": recovered_hwnd}}),
            ActionReply(ok=True, spoken="Ввела текст."),
        ]
        called: list[str] = []

        def execute(name: str, arguments: Mapping[str, object]) -> ActionReply:
            called.append(name)
            return replies.pop(0)

        outcome = run_agent(_seed(), (), complete=model, execute=execute, max_steps=5)
        assert ("TypeText" in called) is (recovered_hwnd == 101)
        assert bool(unresolved_failures(outcome)) is (recovered_hwnd != 101)

    def test_another_window_cannot_hide_failed_focus_with_the_same_title(self) -> None:
        failed = AgentStep("FocusWindow", {"title": "Steam"}, False, "ошибка", window_hwnd=101)
        recovered = AgentStep("FocusWindow", {"title": "Steam"}, True, "готово", window_hwnd=202)
        outcome = AgentOutcome("Готово.", (failed, recovered), "answered")
        assert unresolved_failures(outcome) == (failed,)

    @pytest.mark.parametrize("tool", ["YMNext", "KeyPress"])
    def test_successful_repeated_steps_can_be_intentional(self, tool: str) -> None:
        model = _Scripted(*[_tool(tool) for _ in range(4)], LlmResponse(text="Готово."))
        recorder = _Recorder()
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert outcome.stop_reason == "answered"
        assert len(recorder.calls) == 4

    @pytest.mark.parametrize("tool", ["UiClick", "RunApp", "OpenURL", "OpenTextFile"])
    def test_repeating_the_same_launch_or_click_stops_before_the_limit(self, tool: str) -> None:
        model = _Scripted(*[_tool(tool) for _ in range(5)])
        recorder = _Recorder()
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert outcome.stop_reason == "stalled"
        assert len(recorder.calls) == 2
        assert len(model.seen) == 3

    @pytest.mark.parametrize("cancel_after", ["model", "action"])
    def test_late_cancellation_stops_before_the_next_effect(self, cancel_after: str) -> None:
        cancelled = False
        called: list[str] = []

        def complete(history: Sequence[LlmMessage], tools: Sequence[object]) -> LlmResponse:
            nonlocal cancelled
            cancelled = cancel_after == "model"
            return LlmResponse(
                tool_calls=(
                    LlmToolCall(name="RunApp", arguments={}),
                    LlmToolCall(name="TypeText", arguments={"text": "текст"}),
                )
            )

        def execute(name: str, arguments: Mapping[str, object]) -> ActionReply:
            nonlocal cancelled
            called.append(name)
            cancelled = True
            return ActionReply(ok=True, spoken="Готово.")

        outcome = run_agent(
            _seed(),
            (),
            complete=complete,
            execute=execute,
            max_steps=5,
            cancel=lambda: cancelled,
        )
        assert outcome.stop_reason == "cancelled"
        assert called == ([] if cancel_after == "model" else ["RunApp"])

    def test_timeout_stops_tools_and_model_immediately(self) -> None:
        model = _Scripted(
            LlmResponse(
                tool_calls=(
                    LlmToolCall(name="RunApp", arguments={"name": "Steam"}),
                    LlmToolCall(name="TypeText", arguments={"text": "Portal"}),
                )
            )
        )
        recorder = _Recorder(
            ActionReply(ok=False, spoken="Приложение не ответило.", timed_out=True)
        )
        outcome = run_agent(_seed(), (), complete=model, execute=recorder, max_steps=5)
        assert outcome.stop_reason == "timeout"
        assert outcome.answer == "Приложение не ответило."
        assert [name for name, _ in recorder.calls] == ["RunApp"]
        assert len(model.seen) == 1


class TestAppNavigation:
    def test_launch_waiting_for_window_is_not_resubmitted_with_another_alias(self) -> None:
        model = _Scripted(
            _tool("RunApp", app="Редактор"),
            _tool("RunApp", app="editor", arguments=""),
            _tool("UiInspect", window="Редактор"),
            LlmResponse(text="Окно видно."),
        )
        calls: list[str] = []

        def execute(name: str, arguments: Mapping[str, object]) -> ActionReply:
            calls.append(name)
            if name == "RunApp":
                return ActionReply(
                    ok=False,
                    data={"launch_requested": True, "name": "Editor", "app_id": "editor"},
                )
            return ActionReply(ok=True)

        run_agent(_seed(), (), complete=model, execute=execute, max_steps=4)
        assert calls == ["RunApp", "UiInspect"]

    def test_a_pair_of_exact_clicks_needs_no_model_calls(self) -> None:
        goals = parse_ui_goals(("зайди в библиотеку", "кликни Рисование"))
        model = _Scripted()
        window = {"hwnd": 101, "pid": 201, "title": "Demo"}
        calls: list[tuple[str, Mapping[str, object]]] = []
        clicked: list[str] = []

        def execute(name: str, args: Mapping[str, object]) -> ActionReply:
            calls.append((name, args))
            if name == "RunApp":
                return ActionReply(ok=True, data={"title": "Demo", "window": window})
            if name == "UiClick":
                element = str(args["name"])
                clicked.append(element)
                return ActionReply(ok=True, data={"element": element, "window": window})
            label = "Рисование" if clicked else "Библиотека"
            row = {"name": label, "element_id": label}
            return ActionReply(
                ok=True,
                data={
                    "window": window,
                    "snapshot": "after" if clicked else "before",
                    "total": 1,
                    "elements": [row],
                    "target_name": args.get("target_name", ""),
                    "target_navigation": args.get("target_navigation", False),
                    "named_target": row,
                },
            )

        outcome = run_agent(
            _seed(),
            [LlmTool("UiInspect"), LlmTool("UiClick")],
            complete=model,
            execute=execute,
            max_steps=4,
            app_open={"app": "Demo"},
            ui_goals=goals,
        )
        assert outcome.stop_reason == "answered" and not outcome.remaining
        assert clicked == ["Библиотека", "Рисование"]
        assert model.seen == []
        assert all(args.get("window") == "Demo" for _, args in calls[1:])

    @pytest.mark.parametrize("finish", [True, False])
    def test_upper_row_and_text_are_checked_before_reporting_success(self, finish: bool) -> None:
        request = (
            "открой чат зайди во вкладку друзья кликни верхнего друга и напиши ему в чат привет"
        )
        opening = parse_open_sequence(request)
        assert opening is not None
        goals = parse_ui_goals(opening[2])
        window = {"hwnd": 105, "pid": 11, "title": "Подставной чат"}
        responses = (
            (
                _tool("UiClick", name="Учебный контакт", element_id="friend"),
                LlmResponse(
                    tool_calls=(
                        LlmToolCall("UiClick", {"name": "Текст сообщения", "element_id": "edit"}),
                        LlmToolCall("TypeText", {"text": "привет"}),
                        LlmToolCall("KeyPress", {"combo": "enter"}),
                    )
                ),
            )
            if finish
            else (LlmResponse(text="Готово."), LlmResponse(text="Открыла друзей."))
        )
        model = _Scripted(*responses)
        clicks: list[str] = []
        typed: list[str] = []

        def execute(name: str, args: Mapping[str, object]) -> ActionReply:
            data: dict[str, object] = {"window": window}
            if name == "RunApp":
                return ActionReply(
                    ok=True, spoken="Открыла чат.", data={**data, "title": window["title"]}
                )
            if name == "UiClick":
                label = str(args["name"])
                clicks.append(label)
                data.update(
                    clicked=True,
                    element=label,
                    control_type="edit" if args["element_id"] == "edit" else "button",
                )
                return ActionReply(ok=True, spoken=f"Нажала «{label}».", data=data)
            if name == "UiInspect":
                row = {"name": "друзья", "element_id": "tab"}
                data.update(
                    snapshot=str(len(clicks)),
                    total=1,
                    elements=[row],
                    target_name=args.get("target_name", ""),
                    target_navigation=args.get("target_navigation", False),
                )
                if args.get("target_name") == "друзья":
                    data["named_target"] = row
                return ActionReply(ok=True, data=data)
            assert name == "TypeText"
            assert (args["expected_hwnd"], args["expected_pid"]) == (105, 11)
            typed.append(str(args["text"]))
            return ActionReply(ok=True, spoken="Ввела текст.", data=data)

        outcome = run_agent(
            [LlmMessage.user(request)],
            [LlmTool(name) for name in ("UiInspect", "UiClick", "TypeText", "KeyPress")],
            complete=model,
            execute=execute,
            max_steps=5,
            app_open={"app": "chat"},
            ui_goals=goals,
        )
        if finish:
            assert outcome.stop_reason == "answered"
            assert clicks == ["друзья", "Учебный контакт", "Текст сообщения"]
            assert typed == ["привет"]
            assert outcome.remaining == ()
        else:
            assert outcome.stop_reason == "incomplete"
            assert clicks == ["друзья"] and not typed
            assert outcome.remaining == ("кликни верхнего друга", "напиши ему в чат привет")
            assert "Осталось выполнить" in command_answer(request, outcome)
        assert len(model.seen) == 2


class TestCommandAnswer:
    @pytest.mark.parametrize(
        "utterance,answer",
        [
            ("открой настройки", "Открываю настройки Bluetooth."),
            ("можешь открыть настройки", "Хорошо, открываю настройки."),
            ("сохрани файл как отчет.txt", "Сохранила файл."),
            ("е", "Открываю настройки Bluetooth."),
            ("открой настройки и объясни дальше", "Готово."),
        ],
    )
    @pytest.mark.parametrize("observed", [False, True])
    def test_success_needs_an_action(self, utterance: str, answer: str, observed: bool) -> None:
        steps = (
            (AgentStep("UiInspect", {}, True, "window details", "Прочитала экран."),)
            if observed
            else ()
        )
        outcome = AgentOutcome(answer, steps, "answered")
        assert unverified_action_claim(utterance, outcome)
        assert command_answer(utterance, outcome) == "Не удалось выполнить действие."

    @pytest.mark.parametrize("lookup", ["UiInspect", "OcrScreen", "ListDir", "FindFiles"])
    def test_search_then_action_uses_only_its_short_confirmation(self, lookup: str) -> None:
        steps = (
            AgentStep(lookup, {}, True, "technical listing", "Найден файл."),
            AgentStep("MoveFile", {}, True, "C:/%D0%BF/...", "Файл перемещён."),
        )
        outcome = AgentOutcome("Готово. Длинное объяснение на три абзаца.", steps, "answered")
        assert command_answer("можешь переместить мой файл", outcome) == "Файл перемещён."
        assert not unverified_action_claim("перемести файл", outcome)

    def test_a_refused_action_cannot_be_reported_as_success(self) -> None:
        outcome = AgentOutcome(
            "Удалила файл.",
            (AgentStep("DeleteFile", {}, False, "permission error", "Нет доступа к этой папке."),),
            "answered",
        )
        assert command_answer("удали файл", outcome) == "Нет доступа к этой папке."
        assert unverified_action_claim("удали файл", outcome)

    @pytest.mark.parametrize(
        "utterance,answer",
        [
            ("расскажи историю", "Готово. Однажды..."),
            ("переведи I opened the window", "Открыла окно."),
            ("создай рассказ о космосе", "Создала рассказ: ..."),
            ("как открыть настройки", "Нажмите Win+I."),
            ("скажи какой сегодня день", "Сегодня вторник."),
        ],
    )
    def test_content_and_instructions_are_preserved(self, utterance: str, answer: str) -> None:
        outcome = AgentOutcome(answer, (), "answered")
        assert command_answer(utterance, outcome) == answer

    def test_clarification_after_the_first_action_is_kept(self) -> None:
        outcome = AgentOutcome(
            "Открыла. Как назвать файл?",
            (AgentStep("RunApp", {}, True, "process 123", "Блокнот открыт."),),
            "answered",
        )
        assert command_answer("открой блокнот и сохрани файл", outcome) == (
            "Блокнот открыт. Как назвать файл?"
        )

    def test_requested_explanation_and_read_file_content_are_not_truncated(self) -> None:
        for utterance, tool in [
            ("открой браузер и расскажи о его возможностях", "RunApp"),
            ("прочитай мой файл", "ReadTextFile"),
        ]:
            outcome = AgentOutcome(
                "Полезный ответ на несколько предложений.",
                (AgentStep(tool, {}, True, "content", "Краткое подтверждение."),),
                "answered",
            )
            assert command_answer(utterance, outcome) == outcome.answer
