"""Задача 63: три режима NLU, LLM-разбор, история и tool calling — на моках.

Модель здесь никогда не настоящая: каждый клиент отдаёт заранее записанные
ответы (в том числе заведомо кривой JSON), поэтому тест детерминирован и ничего
не отправляет в сеть. Проверяется ровно то, что обещает файл задачи:

* матрица трёх режимов (COMMANDS / HYBRID / AI) на совпавшей и на незнакомой
  фразе — кто побеждает и доходит ли дело до модели;
* промах NLU (``{"command": null}``) уводит фразу в свободный чат;
* невалидный JSON даёт ровно один переспрос, после чего — честное «не нашла», а
  не случайное действие; кривой-затем-верный ответ доводит команду до запуска;
* переполнение окна истории сворачивается в резюме и переживает перезапуск, а
  само резюме вкладывается в системный промпт чата;
* и tool call, и мгновенный ответ ходят к действиям ТОЛЬКО через реестр, где
  живут проверки прав и подтверждение опасных команд (задачи 39, 40).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import ClassVar

import pytest

from ayris.actions.base import Action, ActionCategory, ActionMeta, ActionParams
from ayris.actions.registry import (
    ActionRegistry,
    ConfirmationCheck,
    ConfirmationRequest,
    ConfirmationVerdict,
)
from ayris.actions.result import ActionResult
from ayris.core.config import Settings
from ayris.core.database import Database
from ayris.core.events import AgentStepFinished, AgentTurnFinished, EventBus
from ayris.core.models import ExecutionResult
from ayris.core.pipeline import (
    NOT_MATCHED_MESSAGE,
    ActionOutcome,
    ActionRequest,
    HistorySink,
    Pipeline,
    inline_runner,
)
from ayris.core.pipeline_states import ManualScheduler
from ayris.core.repositories import Repositories
from ayris.nlu.llm.base import (
    FinishReason,
    LlmClient,
    LlmMessage,
    LlmResponse,
    LlmTool,
    LlmToolCall,
)
from ayris.nlu.llm.memory import DialogMemory, InMemoryStore, MemoryState, is_reset
from ayris.nlu.llm.tools import (
    ActionReply,
    CommandCard,
    RegistryGateway,
    SlotSpec,
    is_bluetooth_control_request,
    parse_bluetooth_request,
)
from ayris.nlu.matcher import Matcher, Trigger, TriggerKind

pytestmark = pytest.mark.unit


# --- действия для реестра (исполняются ТОЛЬКО через шлюз) -------------------
#: Куда действия отмечаются, что их запустили, — так тест видит, дошло ли дело
#: до тела. Чистится перед каждым тестом фикстурой ``_clear_ran``.
_RAN: list[str] = []


@pytest.fixture(autouse=True)
def _clear_ran() -> Iterator[None]:
    _RAN.clear()
    yield
    _RAN.clear()


class EchoPing(Action):
    """Безопасное действие: подтверждения не требует, просто отвечает."""

    meta: ClassVar[ActionMeta] = ActionMeta(
        name="EchoPing", category=ActionCategory.SYSTEM, title_ru="Пинг"
    )

    class Params(ActionParams):
        pass

    def run(self, params: EchoPing.Params) -> ActionResult[None]:
        _RAN.append("EchoPing")
        return ActionResult.done("Понг.")


class WipeDisk(Action):
    """Опасное действие: без подтверждения (задача 40) до тела дойти не должно."""

    meta: ClassVar[ActionMeta] = ActionMeta(
        name="WipeDisk",
        category=ActionCategory.SYSTEM,
        title_ru="Стереть диск",
        is_dangerous=True,
    )

    class Params(ActionParams):
        pass

    def run(self, params: WipeDisk.Params) -> ActionResult[None]:
        _RAN.append("WipeDisk")
        return ActionResult.done("Диск стёрт.")


class TimeReading(Action):
    """Мгновенный ответ (задача 25): срабатывает по детектору до модели."""

    meta: ClassVar[ActionMeta] = ActionMeta(
        name="TimeReading", category=ActionCategory.SYSTEM, title_ru="Сколько времени"
    )

    class Params(ActionParams):
        query: str = ""
        kind: str = ""

    def run(self, params: TimeReading.Params) -> ActionResult[None]:
        _RAN.append("TimeReading")
        return ActionResult.done("Сейчас 14:30.")


# --- модель на записанных ответах ------------------------------------------


class ScriptedLlm(LlmClient):
    """Клиент, отдающий подготовленные ответы по очереди и всё про себя помнящий.

    Ничего не считает и никуда не ходит: последний ответ повторяется, если
    вызовов больше, чем заготовок. ``prompts`` и ``tools`` копят всё, что уходило
    бы в сеть, — по ним тест проверяет и текст промпта, и предложенные инструменты.
    """

    name: ClassVar[str] = "scripted"

    def __init__(self, *responses: LlmResponse) -> None:
        self._responses = list(responses) or [_text("Готово.")]
        self.prompts: list[tuple[LlmMessage, ...]] = []
        self.tools: list[tuple[LlmTool, ...]] = []
        self.calls = 0

    def complete(
        self,
        messages: Sequence[LlmMessage],
        tools: Sequence[LlmTool] = (),
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> LlmResponse:
        self.prompts.append(tuple(messages))
        self.tools.append(tuple(tools))
        response = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return response

    @property
    def last_prompt(self) -> tuple[LlmMessage, ...]:
        return self.prompts[-1]


class ToolLlm(ScriptedLlm):
    """То же, но с tool calling — иначе пайплайн не предложит инструменты."""

    supports_tools: ClassVar[bool] = True


def _text(text: str) -> LlmResponse:
    return LlmResponse(text=text, engine="scripted", finish_reason=FinishReason.STOP)


def _tool_reply(*calls: LlmToolCall) -> LlmResponse:
    return LlmResponse(tool_calls=calls, engine="scripted", finish_reason=FinishReason.TOOL_CALLS)


# --- окружение пайплайна ----------------------------------------------------


class Handle:
    """Заглушка вывода с отменой в точке ожидания озвучки."""

    def __init__(self, on_wait: Callable[[], None] | None = None) -> None:
        self.on_wait = on_wait

    def wait(self, timeout: float | None = None) -> bool:
        if self.on_wait is not None:
            self.on_wait()
        return True

    def cancel(self) -> bool:
        return True


class FakeTts:
    """Копит всё сказанное, чтобы тест сверил реплику."""

    def __init__(self) -> None:
        self.said: list[str] = []
        self.on_wait: Callable[[], None] | None = None

    def say(self, text: str) -> Handle:
        self.said.append(text)
        return Handle(self.on_wait)

    @property
    def last(self) -> str:
        return self.said[-1] if self.said else ""


class FakeActions:
    """Исполнитель совпавшей команды: запоминает запрос, но ничего не делает."""

    def __init__(self) -> None:
        self.seen: list[ActionRequest] = []

    def __call__(self, request: ActionRequest) -> ActionOutcome:
        self.seen.append(request)
        return ActionOutcome(speak="Готово.")

    @property
    def calls(self) -> int:
        return len(self.seen)

    @property
    def last(self) -> ActionRequest:
        return self.seen[-1]


def _cards() -> list[CommandCard]:
    """Каталог из двух команд: «Громкость» со слотом value и «Открыть браузер»."""
    return [
        CommandCard(
            command_id=7,
            name="Громкость",
            description="громкость звука",
            phrases=("громкость 50",),
            slots=(SlotSpec(name="value", type="int"),),
        ),
        CommandCard(command_id=8, name="Открыть браузер", phrases=("открой браузер",)),
    ]


def _library() -> Matcher:
    """Матчер под те же два command_id, что и каталог, — для режима команд."""
    return Matcher.from_triggers(
        [
            Trigger(
                id=1,
                command_id=7,
                pattern="громкость {value:volume}",
                kind=TriggerKind.TEMPLATE,
            ),
            Trigger(id=2, command_id=8, pattern="открой браузер"),
        ]
    )


def _settings(**ai: object) -> Settings:
    return Settings.model_validate({"ai": ai})


def _commands() -> Settings:
    return _settings(fallback_to_llm=False)


def _hybrid_fallback() -> Settings:
    return _settings(fallback_to_llm=True)


def _hybrid_understanding() -> Settings:
    return _settings(llm_understanding=True, fallback_to_llm=False)


def _hybrid_both() -> Settings:
    return _settings(llm_understanding=True, fallback_to_llm=True)


def _ai() -> Settings:
    return _settings(free_chat=True)


def _build(
    *,
    settings: Settings,
    llm: LlmClient | None = None,
    catalog: Callable[[], Sequence[CommandCard]] | None = None,
    gateway: RegistryGateway | None = None,
    memory: DialogMemory | None = None,
    bus: EventBus | None = None,
    history: HistorySink | None = None,
) -> tuple[Pipeline, FakeTts, FakeActions]:
    """Собрать пайплайн задачи 18 с моками и включённым LLM-швом задачи 63."""
    tts = FakeTts()
    actions = FakeActions()
    pipeline = Pipeline(
        bus if bus is not None else EventBus(),
        matcher=_library(),
        tts=tts,
        actions=actions,
        llm=llm,
        settings=settings,
        scheduler=ManualScheduler(),
        runner=inline_runner,
        catalog=catalog,
        gateway=gateway,
        memory=memory,
        history=history,
    )
    return pipeline, tts, actions


@pytest.fixture
def make_gateway() -> Iterator[Callable[..., RegistryGateway]]:
    """Фабрика шлюзов над настоящим реестром; пулы воркеров глушим в конце."""
    registries: list[ActionRegistry] = []

    def build(
        *actions: type[Action],
        confirm: ConfirmationCheck | None = None,
        detect: Callable[[str], str] | None = None,
        instant_action: str = "InstantAnswer",
    ) -> RegistryGateway:
        registry = ActionRegistry(
            is_elevated=lambda: True, audit_enabled=lambda: False, confirm=confirm
        )
        for action_cls in actions:
            registry.add(action_cls)
        registries.append(registry)
        return RegistryGateway(registry, detect=detect, instant_action=instant_action)

    try:
        yield build
    finally:
        for registry in registries:
            registry.shutdown()


# --- матрица режимов на совпавшей фразе -------------------------------------


@pytest.mark.parametrize(
    "settings", [_commands(), _hybrid_fallback(), _ai()], ids=["commands", "hybrid", "ai"]
)
def test_matched_phrase_runs_command_without_model(settings: Settings) -> None:
    """Явное пользовательское назначение побеждает модель во всех режимах."""
    llm = ScriptedLlm(_text("Модель не должна отвечать."))
    pipeline, _tts, actions = _build(settings=settings, llm=llm)
    result = pipeline.run_text("громкость 50")
    assert actions.calls == 1
    assert actions.last.command_id == 7
    assert llm.calls == 0
    assert result.command_id == 7


# --- матрица режимов на незнакомой фразе ------------------------------------


def test_unknown_phrase_in_commands_mode_is_honest_miss() -> None:
    """«Только команды»: незнакомую фразу честно не нашли, модель не звали."""
    llm = ScriptedLlm(_text("Модель не должна отвечать."))
    pipeline, _tts, actions = _build(settings=_commands(), llm=llm)
    result = pipeline.run_text("расскажи про черепах")
    assert result.outcome is ExecutionResult.UNMATCHED
    assert result.spoken == NOT_MATCHED_MESSAGE
    assert llm.calls == 0
    assert actions.calls == 0


@pytest.mark.parametrize("settings", [_hybrid_fallback(), _ai()], ids=["hybrid", "ai"])
def test_unknown_phrase_falls_through_to_chat(settings: Settings) -> None:
    """Гибрид с фоллбеком и «только ИИ» уводят незнакомую фразу в свободный чат."""
    llm = ScriptedLlm(_text("Черепахи живут долго."))
    pipeline, _tts, actions = _build(settings=settings, llm=llm)
    result = pipeline.run_text("расскажи про черепах")
    assert llm.calls == 1
    assert result.spoken == "Черепахи живут долго."
    assert result.outcome is ExecutionResult.OK
    assert actions.calls == 0


# --- NLU-разбор: промах, кривой JSON, восстановление ------------------------


def test_nlu_miss_falls_through_to_chat() -> None:
    """Честный ``{"command": null}`` — не команда: фраза уходит в свободный чат."""
    llm = ScriptedLlm(_text('{"command": null}'), _text("Не команда, но вот вам факт."))
    pipeline, _tts, actions = _build(settings=_hybrid_both(), llm=llm, catalog=_cards)
    result = pipeline.run_text("посоветуй фильм")
    assert llm.calls == 2
    assert result.spoken == "Не команда, но вот вам факт."
    assert result.outcome is ExecutionResult.OK
    assert actions.calls == 0


def test_invalid_json_retries_once_then_honestly_misses() -> None:
    """Кривой JSON даёт один переспрос (строгий ретрай), затем честное «не нашла»."""
    llm = ScriptedLlm(_text("совсем не json"), _text("и снова не json"))
    pipeline, _tts, actions = _build(settings=_hybrid_understanding(), llm=llm, catalog=_cards)
    result = pipeline.run_text("посоветуй фильм")
    assert llm.calls == 2
    assert "строго одним JSON" in llm.prompts[1][-1].content
    assert result.outcome is ExecutionResult.UNMATCHED
    assert result.spoken == NOT_MATCHED_MESSAGE
    assert actions.calls == 0


def test_invalid_json_then_valid_routes_command() -> None:
    """Кривой-затем-верный ответ доводит команду до запуска — без случайных действий."""
    good = _text('{"command": "Громкость", "params": {"value": 30}, "confidence": 0.9}')
    llm = ScriptedLlm(_text("мусор"), good)
    pipeline, _tts, actions = _build(settings=_hybrid_understanding(), llm=llm, catalog=_cards)
    result = pipeline.run_text("сделай погромче на тридцать")
    assert llm.calls == 2
    assert actions.calls == 1
    assert actions.last.command_id == 7
    assert actions.last.slots == {"value": 30}
    assert actions.last.confirmed is False
    assert result.command_id == 7


# --- tool calling и мгновенные ответы через реестр --------------------------


def test_command_tool_call_routes_like_a_match() -> None:
    """Tool call ``cmd_<id>`` едет тем же путём, что и совпадение матчера."""
    llm = ToolLlm(_tool_reply(LlmToolCall(name="cmd_7", arguments={"value": 40})))
    pipeline, _tts, actions = _build(settings=_ai(), llm=llm, catalog=_cards)
    result = pipeline.run_text("сделай громче")
    assert actions.calls == 1
    assert actions.last.command_id == 7
    assert actions.last.slots == {"value": 40}
    assert actions.last.confirmed is False
    assert any(tool.name == "cmd_7" for tool in llm.tools[-1])
    assert result.command_id == 7


def test_builtin_action_tool_runs_through_registry(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    """Встроенное действие исполняется ТОЛЬКО реестром и озвучивает свой итог."""
    gateway = make_gateway(EchoPing)
    llm = ToolLlm(_tool_reply(LlmToolCall(name="EchoPing", arguments={})))
    pipeline, _tts, actions = _build(settings=_ai(), llm=llm, gateway=gateway)
    result = pipeline.run_text("пингани сервер")
    assert _RAN == ["EchoPing"]
    assert result.spoken == "Понг."
    assert result.outcome is ExecutionResult.OK
    assert actions.calls == 0


@pytest.mark.parametrize("route", ["bluetooth", "open", "instant", "tool", "agent"])
@pytest.mark.parametrize("succeeded", [True, False], ids=["completed", "failed"])
def test_speech_interruption_preserves_gateway_result_in_history_and_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, succeeded: bool
) -> None:
    """Отменяется настоящий проход с реестром и SQLite, но без внешнего эффекта."""
    names = {
        "bluetooth": "SetBluetooth",
        "open": "OpenURL",
        "instant": "InstantAnswer",
        "tool": "EchoPing",
        "agent": "SetBluetooth",
    }
    phrases = {
        "bluetooth": "включи блютуз",
        "open": "открой сайт example.invalid",
        "instant": "сколько времени",
        "tool": "пингани сервер",
        "agent": "сделай изменения",
    }
    expected = ExecutionResult.OK if succeeded else ExecutionResult.ERROR
    name = names[route]

    class RecordedAction(Action):
        meta: ClassVar[ActionMeta] = ActionMeta(
            name=name, category=ActionCategory.SYSTEM, title_ru="Тестовое действие"
        )

        class Params(ActionParams):
            mode: str = ""
            url: str = ""
            query: str = ""

        def run(self, params: RecordedAction.Params) -> ActionResult[None]:
            _RAN.append(name)
            return (
                ActionResult.done("Действие выполнено.")
                if succeeded
                else ActionResult.failed("Действие не выполнено.")
            )

    monkeypatch.setattr(
        "ayris.nlu.llm.tools.resolve_web_url", lambda _target: "https://example.invalid"
    )
    database = Database.open(tmp_path / "history.db")
    repos = Repositories(database)
    registry = ActionRegistry(audit=repos.audit, audit_enabled=lambda: True)
    registry.add(RecordedAction)
    llm = ToolLlm(
        _tool_reply(LlmToolCall(name=name, arguments={})),
        _text("Действие выполнено." if succeeded else "Действие не выполнено."),
    )
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=route == "agent", provider="gemini"),
        llm=llm,
        gateway=RegistryGateway(registry),
        history=repos.history,
    )
    tts.on_wait = lambda: pipeline.cancel(reason="barge_in")
    try:
        result = pipeline.run_text(phrases[route])
        assert [name] == _RAN
        assert result.outcome is ExecutionResult.CANCELLED
        row = repos.history.recent(1)[0]
        assert row.result is expected
        assert row.params["action_outcome"] == expected.value
        assert row.params["response_interrupted"] is True
        assert row.params["dialogue_outcome"] == "cancelled"
        assert row.params["spoken_fragments"] == []
        audit = repos.audit.recent(1)[0]
        assert audit.result is expected
        assert audit.request_id == result.session_id
        assert audit.command_name == name
    finally:
        pipeline.close()
        registry.shutdown()
        database.close()


@pytest.mark.parametrize("agent", [False, True], ids=["tools", "agent"])
def test_interrupted_answer_keeps_a_failed_step_after_successful_action(
    make_gateway: Callable[..., RegistryGateway], agent: bool
) -> None:
    class Failure(EchoPing):
        meta: ClassVar[ActionMeta] = ActionMeta(
            name="Failure", category=ActionCategory.SYSTEM, title_ru="Неудачный шаг"
        )

        def run(self, params: EchoPing.Params) -> ActionResult[None]:
            _RAN.append("Failure")
            return ActionResult.failed("Не удалось выполнить второй шаг.")

    calls = _tool_reply(
        LlmToolCall(call_id="one", name="EchoPing", arguments={}),
        LlmToolCall(call_id="two", name="Failure", arguments={}),
    )
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=agent, provider="gemini"),
        llm=ToolLlm(calls, _text("Проверка завершена.")),
        gateway=make_gateway(EchoPing, Failure),
    )
    tts.on_wait = lambda: pipeline.cancel(reason="barge_in")
    try:
        result = pipeline.run_text("проверь оба шага")
        assert _RAN == ["EchoPing", "Failure"]
        assert result.outcome is ExecutionResult.CANCELLED
        assert result.trace is not None
        assert result.trace.payload["action_outcome"] == "error"
        assert result.trace.payload["action_steps"] == [
            {"action": "EchoPing", "result": "ok"},
            {"action": "Failure", "result": "error"},
        ]
    finally:
        pipeline.close()


def test_agent_limit_keeps_successful_action_when_the_answer_is_interrupted(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    """Лимит агента прерывает диалог, но не отменяет исполненное действие."""
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini", agent_max_steps=1),
        llm=ToolLlm(_tool_reply(LlmToolCall(name="EchoPing", arguments={}))),
        gateway=make_gateway(EchoPing),
    )
    tts.on_wait = lambda: pipeline.cancel(reason="barge_in")
    try:
        result = pipeline.run_text("пингани сервер")
        assert _RAN == ["EchoPing"]
        assert result.outcome is ExecutionResult.CANCELLED
        assert result.trace is not None
        assert result.trace.payload["action_outcome"] == "ok"
        assert result.trace.payload["action_steps"] == [{"action": "EchoPing", "result": "ok"}]
        assert result.trace.payload["dialogue_outcome"] == "cancelled"
        assert result.trace.payload["response_interrupted"] is True
    finally:
        pipeline.close()


def test_dangerous_action_tool_is_refused_without_confirmation(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    """Опасное действие без подтверждения (задача 40) до тела не доходит."""

    def refuse(request: ConfirmationRequest) -> ConfirmationVerdict:
        return ConfirmationVerdict.no("нет подтверждения", user_message="Не стираю без спроса.")

    gateway = make_gateway(WipeDisk, confirm=refuse)
    llm = ToolLlm(_tool_reply(LlmToolCall(name="WipeDisk", arguments={})))
    pipeline, _tts, _actions = _build(settings=_ai(), llm=llm, gateway=gateway)
    result = pipeline.run_text("сотри диск")
    assert _RAN == []
    assert result.spoken == "Не стираю без спроса."
    assert result.outcome is ExecutionResult.ERROR


@pytest.mark.parametrize("agent", [False, True])
def test_a_claim_without_execution_is_an_error_in_chat_and_agent(
    make_gateway: Callable[..., RegistryGateway], agent: bool
) -> None:
    bus = EventBus()
    finished: list[AgentTurnFinished] = []
    bus.subscribe(AgentTurnFinished, finished.append, weak=False)
    memory = DialogMemory()
    llm = ToolLlm(_text("Открываю настройки Bluetooth."))
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=agent, provider="gemini"),
        llm=llm,
        gateway=make_gateway(EchoPing),
        memory=memory,
        bus=bus,
    )
    result = pipeline.run_text("е")
    assert result.outcome is ExecutionResult.ERROR
    assert result.spoken == "Не удалось выполнить действие."
    assert tts.said == [result.spoken]
    assert memory.messages()[-1].content == result.spoken
    assert _RAN == []
    assert [event.answer for event in finished] == ([result.spoken] if agent else [])


def test_agent_observing_a_window_does_not_confirm_an_action(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    class InspectWindow(EchoPing):
        meta: ClassVar[ActionMeta] = ActionMeta(
            name="UiInspect", category=ActionCategory.SYSTEM, title_ru="Прочитать окно"
        )

    llm = ToolLlm(
        _tool_reply(LlmToolCall(name="UiInspect", arguments={})),
        _text("Готово, настройки открыты."),
    )
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini"),
        llm=llm,
        gateway=make_gateway(InspectWindow),
    )
    result = pipeline.run_text("сделай настройки доступными")
    assert llm.calls == 2
    assert result.outcome is ExecutionResult.ERROR
    assert tts.said == ["Не удалось выполнить действие."]


def test_agent_uses_the_same_short_action_result_in_voice_history_and_events(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    class OpenSettings(Action):
        meta: ClassVar[ActionMeta] = ActionMeta(
            name="RunApp", category=ActionCategory.SYSTEM, title_ru="Открыть настройки"
        )

        def run(self, params: ActionParams) -> ActionResult[str]:
            _RAN.append("RunApp")
            return ActionResult.done("Настройки открыты.", value="file:///%D0%BF")

    bus = EventBus()
    steps: list[AgentStepFinished] = []
    turns: list[AgentTurnFinished] = []
    bus.subscribe(AgentStepFinished, steps.append, weak=False)
    bus.subscribe(AgentTurnFinished, turns.append, weak=False)
    memory = DialogMemory()
    llm = ToolLlm(
        _tool_reply(LlmToolCall(name="RunApp", arguments={})),
        _text("Готово. Открыла настройки. Теперь вы можете найти там нужный раздел."),
    )
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini"),
        llm=llm,
        gateway=make_gateway(OpenSettings),
        memory=memory,
        bus=bus,
    )
    result = pipeline.run_text("сделай настройки доступными")
    assert result.outcome is ExecutionResult.OK
    assert _RAN == ["RunApp"]
    assert result.spoken == "Настройки открыты."
    assert tts.said == [result.spoken]
    assert memory.messages()[-1].content == result.spoken
    assert [event.answer for event in turns] == [result.spoken]
    assert [event.result_preview for event in steps] == [result.spoken]
    assert "%D0%BF" in llm.last_prompt[-1].content


def test_agent_does_not_replace_a_refusal_with_a_model_success(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    gateway = make_gateway(
        WipeDisk,
        confirm=lambda _request: ConfirmationVerdict.no(
            "нет подтверждения", user_message="Не стираю без спроса."
        ),
    )
    llm = ToolLlm(
        _tool_reply(LlmToolCall(name="WipeDisk", arguments={})),
        _text("Удалила всё."),
    )
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini"),
        llm=llm,
        gateway=gateway,
    )
    result = pipeline.run_text("удали данные")
    assert _RAN == []
    assert result.outcome is ExecutionResult.ERROR
    assert result.spoken == "Не стираю без спроса."
    assert tts.said == [result.spoken]


@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("Включи Bluetooth!", ("SetBluetooth", {"mode": "on"})),
        ("можешь выключить блютуз", ("SetBluetooth", {"mode": "off"})),
        ("пожалуйста, переключи блютус", ("SetBluetooth", {"mode": "toggle"})),
        ("включён ли блютуз?", ("GetBluetoothState", {})),
        ("состояние bluetooth", ("GetBluetoothState", {})),
        (
            "открой настройки блютуса",
            ("RunApp", {"app": "проводник", "arguments": "ms-settings:bluetooth"}),
        ),
    ],
)
def test_explicit_bluetooth_requests(utterance: str, expected: object) -> None:
    assert parse_bluetooth_request(utterance) == expected


@pytest.mark.parametrize(
    "utterance",
    [
        "не включай блютуз",
        "не выключи Bluetooth",
        "включи песню Bluetooth",
        "включи Bluetooth любовь",
        "расскажи про Bluetooth",
        "е",
        "включи Bluetooth и найди наушники",
    ],
)
def test_bluetooth_does_not_guess_actions_from_other_requests(utterance: str) -> None:
    assert parse_bluetooth_request(utterance) is None


def test_compound_bluetooth_request_skips_music_search() -> None:
    assert is_bluetooth_control_request("включи Bluetooth и найди наушники")
    assert not is_bluetooth_control_request("включи песню Bluetooth")


@pytest.mark.parametrize(
    "utterance,expected_state,switched",
    [
        ("включи блютуз", "on", True),
        ("выключи блютуз", "off", False),
        ("переключи Bluetooth", "on", True),
        ("включён ли Bluetooth?", "off", False),
    ],
)
def test_bluetooth_runs_through_registry_before_music_or_llm(
    make_gateway: Callable[..., RegistryGateway],
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    expected_state: str,
    switched: bool,
) -> None:
    from ayris.actions.system import network

    radio = network.RecordingRadio(states={network.RadioKind.BLUETOOTH: network.RadioState.OFF})
    monkeypatch.setattr(network, "get_radio", lambda: radio)
    monkeypatch.setattr(
        "ayris.actions.media.ym_player.parse_music_command",
        lambda *_args, **_kwargs: pytest.fail("Bluetooth попал в поиск музыки"),
    )
    llm = ToolLlm(_text("Модель не должна отвечать."))
    pipeline, tts, _actions = _build(
        settings=_ai(),
        llm=llm,
        gateway=make_gateway(network.SetBluetooth, network.GetBluetoothState),
    )
    result = pipeline.run_text(utterance)
    assert result.outcome is ExecutionResult.OK
    assert result.intent == "bluetooth"
    assert radio.state(network.RadioKind.BLUETOOTH).value == expected_state
    assert bool(radio.switches) is switched
    assert tts.said == [result.spoken]
    assert llm.calls == 0


def test_bluetooth_settings_execute_an_action_before_answering(
    make_gateway: Callable[..., RegistryGateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, str]] = []

    class OpenSettings(Action):
        meta: ClassVar[ActionMeta] = ActionMeta(
            name="RunApp", category=ActionCategory.SYSTEM, title_ru="Открыть настройки"
        )

        class Params(ActionParams):
            app: str
            arguments: str

        def run(self, params: OpenSettings.Params) -> ActionResult[None]:
            calls.append(params.model_dump())
            return ActionResult.done("Настройки Bluetooth открыты.")

    monkeypatch.setattr(
        "ayris.actions.media.ym_player.parse_music_command",
        lambda *_args, **_kwargs: pytest.fail("Настройки попали в поиск музыки"),
    )
    llm = ToolLlm(_text("Модель не должна отвечать."))
    pipeline, tts, _actions = _build(settings=_ai(), llm=llm, gateway=make_gateway(OpenSettings))
    result = pipeline.run_text("открой настройки Bluetooth")
    assert result.outcome is ExecutionResult.OK
    assert result.trace is not None and result.trace.action == "RunApp"
    assert calls == [{"app": "проводник", "arguments": "ms-settings:bluetooth"}]
    assert tts.said == ["Настройки Bluetooth открыты."]
    assert llm.calls == 0


def test_instant_answer_intercepts_before_model(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    """«Сколько времени» перехватывает действие-провайдер — модель не зовём."""

    def detect(utterance: str) -> str:
        return "time" if "врем" in utterance else ""

    gateway = make_gateway(TimeReading, detect=detect, instant_action="TimeReading")
    llm = ScriptedLlm(_text("Модель не должна отвечать."))
    pipeline, _tts, _actions = _build(settings=_ai(), llm=llm, gateway=gateway)
    result = pipeline.run_text("сколько времени")
    assert _RAN == ["TimeReading"]
    assert result.spoken == "Сейчас 14:30."
    assert llm.calls == 0


def test_weather_failure_is_reported_without_asking_model_to_invent_a_forecast(
    make_gateway: Callable[..., RegistryGateway],
) -> None:
    class WeatherFailure(TimeReading):
        def run(self, params: TimeReading.Params) -> ActionResult[None]:
            _RAN.append("weather")
            return ActionResult.failed("Сервис погоды недоступен.")

    gateway = make_gateway(WeatherFailure, instant_action="TimeReading")
    llm = ToolLlm(_text("На улице плюс 15 градусов."))
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini"),
        llm=llm,
        gateway=gateway,
    )
    result = pipeline.run_text("какая погода в Питере сегодня вечером")
    assert result.outcome is ExecutionResult.ERROR
    assert result.spoken == "Сервис погоды недоступен."
    assert _RAN == ["weather"]
    assert tts.said == [result.spoken]
    assert llm.calls == 0


@pytest.mark.parametrize(
    "utterance",
    [
        "открой калькулятор и посчитай два плюс два",
        "открой стим и запусти Portal",
        "открой браузер и напиши привет",
        "открой приложение забор зайди во вкладку друзья найди человека",
        "открой приложение забор зайди во вкладку друзья найди человека и напиши привет",
    ],
)
def test_compound_command_reaches_agent_whole(
    make_gateway: Callable[..., RegistryGateway],
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
) -> None:
    gateway = make_gateway(EchoPing)
    monkeypatch.setattr(
        gateway, "open_target", lambda *_a, **_kw: pytest.fail("Составная команда обрезана")
    )
    llm = ToolLlm(_text("Уточни действие."))
    pipeline, _tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini"),
        llm=llm,
        gateway=gateway,
    )
    pipeline.run_text(utterance)
    assert llm.calls == 1
    assert any(message.content == utterance for message in llm.last_prompt)


def test_timed_out_launch_is_not_retried_by_the_agent(
    make_gateway: Callable[..., RegistryGateway],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = make_gateway(EchoPing)
    calls: list[str] = []

    def open_target(utterance: str, **kwargs: object) -> ActionReply:
        calls.append(utterance)
        return ActionReply(ok=False, spoken="Приложение не ответило.", timed_out=True)

    monkeypatch.setattr(gateway, "open_target", open_target)
    llm = ToolLlm(_text("Готово."))
    pipeline, tts, _actions = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini"),
        llm=llm,
        gateway=gateway,
    )
    result = pipeline.run_text("открой стим")
    assert result.outcome is ExecutionResult.ERROR
    assert result.spoken == "Приложение не ответило."
    assert calls == ["открой стим"]
    assert tts.said == [result.spoken]
    assert llm.calls == 0


def test_compound_navigation_uses_registry_before_the_model(
    make_gateway: Callable[..., RegistryGateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayris.actions.system.apps import RunApp
    from ayris.actions.system.ui_tree import UiClick, UiInspect

    window = {"hwnd": 101, "pid": 201, "title": "Демо"}
    clicks: list[str] = []

    class OpenDemo(RunApp):
        def run(self, params: RunApp.Params) -> ActionResult[int]:
            assert params.app == "Демо" and params.reuse_existing
            return ActionResult.done("Открыла окно.", data={"title": "Демо", "window": window})

    class InspectDemo(UiInspect):
        def run(self, params: UiInspect.Params) -> ActionResult[str]:
            assert params.window == "Демо"
            label = "Настройки" if not clicks else "Звук"
            row = {
                "name": label,
                "control_type": "tabitem",
                "element_id": label,
                "offscreen": False,
                "enabled": True,
            }
            data: dict[str, object] = {
                "window": window,
                "snapshot": label,
                "total": 1,
                "elements": [row],
            }
            if params.target_name:
                data.update(
                    target_name=params.target_name,
                    target_navigation=params.target_navigation,
                    named_target=row,
                    target_matches=1,
                    target_unavailable=False,
                )
            return ActionResult.done("Нашла элемент.", data=data)

    class ClickDemo(UiClick):
        def run(self, params: UiClick.Params) -> ActionResult[bool]:
            assert params.window == "Демо" and params.name == params.element_id
            clicks.append(params.name)
            return ActionResult.done(
                f"Нажала «{params.name}».", data={"window": window, "element": params.name}
            )

    gateway = make_gateway(OpenDemo, InspectDemo, ClickDemo)
    monkeypatch.setattr(
        gateway, "agent_app_params", lambda _mode, name: {"app": name, "reuse_existing": True}
    )
    llm = ToolLlm(_text("Модель не должна вызываться."))
    with_pipeline, _, _ = _build(
        settings=_settings(free_chat=True, agent_mode=True, provider="gemini"),
        llm=llm,
        gateway=gateway,
    )
    try:
        result = with_pipeline.run_text("открой Демо зайди в настройки и нажми Звук")
        assert result.outcome is ExecutionResult.OK
        assert result.spoken == "Открыла окно. Нажала «Настройки». Нажала «Звук»."
        assert clicks == ["Настройки", "Звук"] and llm.calls == 0
    finally:
        with_pipeline.close()


# --- история диалога: окно, суммаризация, персистентность -------------------


def test_memory_overflow_summarizes_and_survives_restart() -> None:
    """Вытесненные реплики сворачиваются в резюме, а окно и резюме переживают рестарт."""
    seen: list[int] = []

    def summarize(messages: Sequence[LlmMessage]) -> str:
        seen.append(len(messages))
        return f"Резюме №{len(seen)}"

    store = InMemoryStore()
    memory = DialogMemory(
        store=store, summarizer=summarize, max_turns=4, summarize_after=2, profile_id=1
    )
    memory.remember("привет", "здравствуй")
    memory.remember("как дела", "хорошо")
    memory.remember("а погода", "ясно")

    window = [message.content for message in memory.messages()]
    assert len(window) == 4
    assert "привет" not in window
    assert memory.summary == "Резюме №1"
    assert len(seen) == 1

    reborn = DialogMemory(store=store, profile_id=1)
    assert reborn.summary == "Резюме №1"
    assert [message.content for message in reborn.messages()] == window


def test_summary_is_folded_into_chat_system_prompt() -> None:
    """Бегущее резюме уходит одним system-сообщением как «Ранее в разговоре: …»."""
    store = InMemoryStore()
    store.save(None, MemoryState(summary="Обсуждали поездку в Париж."))
    memory = DialogMemory(store=store)
    llm = ScriptedLlm(_text("Париж прекрасен весной."))
    pipeline, _tts, _actions = _build(settings=_ai(), llm=llm, memory=memory)
    result = pipeline.run_text("что там дальше")
    system = llm.last_prompt[0]
    assert system.role.value == "system"
    assert "Ранее в разговоре: Обсуждали поездку в Париж." in system.content
    assert result.spoken == "Париж прекрасен весной."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Айрис, забудь всё!", True),
        ("забудь", True),
        ("Начни сначала.", True),
        ("новый разговор", True),
        ("включи музыку", False),
        ("расскажи, что было раньше", False),
        ("", False),
    ],
)
def test_reset_phrases_are_detected_on_normalized_text(text: str, expected: bool) -> None:
    """Просьба забыть разговор ловится по нормализованной форме, а обычная речь — нет."""
    assert is_reset(text) is expected


def test_dialog_memory_configure_updates_window() -> None:
    """Изменение лимита на лету подрезает окно памяти."""
    memory = DialogMemory(max_turns=10)
    memory.remember("Раз", "Ответ 1")
    memory.remember("Два", "Ответ 2")
    assert len(memory.messages()) == 4
    memory.configure(max_turns=2)
    assert len(memory.messages()) == 2
    assert memory.messages()[0].content == "Два"
    assert memory.messages()[1].content == "Ответ 2"


def test_pipeline_retains_dialog_memory_and_updates_on_settings() -> None:
    """Пайплайн накапливает историю в памяти и передаёт её модели."""
    memory = DialogMemory(max_turns=10)
    llm = ScriptedLlm(_text("Привет!"), _text("Тебя зовут Артём."))
    pipeline, _tts, _actions = _build(settings=_ai(), llm=llm, memory=memory)

    pipeline.run_text("Меня зовут Артём")
    assert len(memory.messages()) == 2

    pipeline.run_text("Как меня зовут?")
    assert len(llm.last_prompt) >= 4
    roles = [m.role.value for m in llm.last_prompt]
    assert roles[-3:] == ["user", "assistant", "user"]
    assert llm.last_prompt[-3].content == "Меня зовут Артём"
    assert llm.last_prompt[-2].content == "Привет!"
    assert llm.last_prompt[-1].content == "Как меня зовут?"

    # Обновление настроек с меньшим history_turns подрезает окно памяти
    new_settings = _settings(free_chat=True, history_turns=2)
    pipeline.apply_settings(new_settings)
    assert len(memory.messages()) == 2
