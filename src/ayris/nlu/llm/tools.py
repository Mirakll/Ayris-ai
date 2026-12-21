"""Реестр действий и библиотека команд как инструменты для модели.

Три поставки для LLM-режима NLU (задача 63), собранные из того, что уже описано
типами в других местах, без нового источника правды:

* :class:`CommandCard` — компактная карточка команды пользователя (имя, о чём она,
  пара характерных фраз, слоты и их типы). Из карточек собирается блок для
  промпта (:func:`render_catalog`) с отбором по релевантности и бюджетом
  (:func:`select_cards`), чтобы список не раздувался до всего контекста;
* :func:`command_tools` / :func:`action_tools` — те же команды и встроенные
  действия в виде :class:`~ayris.nlu.llm.base.LlmTool` для провайдеров с
  tool calling. Имя инструмента команды — ``cmd_<id>``: имена команд бывают
  кириллические и с пробелами, а контракт функций OpenAI требует ``[A-Za-z0-9_-]``;
* :class:`RegistryGateway` — исполнение того, что выбрала модель, ТОЛЬКО через
  :class:`~ayris.actions.registry.ActionRegistry`: те же проверки прав и
  подтверждения опасных команд (задачи 39, 40), что и у остального приложения.
  Модель не получает прямого доступа к действиям в обход реестра.

Мгновенные ответы (погода, курс, время — задача 25) перехватываются здесь же, до
обращения к модели: :meth:`RegistryGateway.instant_answer` спрашивает переданный
детектор, claim ли какой-нибудь провайдер эту фразу, и лишь тогда запускает
действие. Голая фраза-вопрос без явного провайдера уходит дальше, к модели.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from ayris.core.models import ExecutionResult
from ayris.core.pipeline_trace import timing_span
from ayris.nlu.llm.base import LlmTool
from ayris.nlu.numbers import parse_number, tokenize
from ayris.nlu.timeparse import parse_duration

if TYPE_CHECKING:
    from ayris.actions.base import ActionSchema
    from ayris.actions.registry import ActionRegistry

__all__ = [
    "TOOL_PREFIX",
    "ActionReply",
    "CommandCard",
    "InstantDetector",
    "RegistryGateway",
    "SlotSpec",
    "action_tools",
    "command_tool_name",
    "command_tools",
    "is_bluetooth_control_request",
    "is_compound_action",
    "is_local_open_request",
    "parse_app_wait",
    "parse_bluetooth_request",
    "parse_command_tool",
    "parse_open_folder",
    "parse_open_sequence",
    "parse_open_target",
    "render_catalog",
    "resolve_web_url",
    "select_cards",
]

_log = logging.getLogger("ayris.nlu.llm.tools")

#: Префикс имени инструмента, за которым прячется команда пользователя.
TOOL_PREFIX: Final = "cmd_"

#: Сколько команд и сколько символов их блока попадают в промпт по умолчанию.
_DEFAULT_LIMIT: Final = 12
_DEFAULT_BUDGET_CHARS: Final = 1600

_WORD = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)

#: Кто решает, claim ли какой-нибудь мгновенный провайдер эту фразу. Возвращает
#: вид ответа (``weather`` / ``rates`` / ``time`` / ``fact`` …) или пустую строку.
InstantDetector = Callable[[str], str]


@dataclass(frozen=True, slots=True)
class SlotSpec:
    """Один слот команды: имя, тип и обязателен ли он — для промпта и схемы."""

    name: str
    type: str = "string"
    required: bool = False
    description: str = ""

    def as_property(self) -> dict[str, Any]:
        """JSON-schema-описание слота для параметров инструмента."""
        prop: dict[str, Any] = {"type": _json_type(self.type)}
        if self.description:
            prop["description"] = self.description
        return prop


@dataclass(frozen=True, slots=True)
class CommandCard:
    """Команда пользователя в том виде, в каком её показывают модели."""

    command_id: int
    name: str
    description: str = ""
    phrases: tuple[str, ...] = ()
    slots: tuple[SlotSpec, ...] = ()

    def render(self) -> str:
        """Одна строка списка команд для NLU-промпта."""
        parts = [f"- {self.name}"]
        if self.description:
            parts.append(f": {self.description}")
        if self.phrases:
            sample = "; ".join(self.phrases[:3])
            parts.append(f" (например: {sample})")
        if self.slots:
            slots = ", ".join(f"{slot.name}:{slot.type}" for slot in self.slots)
            parts.append(f" [слоты: {slots}]")
        return "".join(parts)

    def tokens(self) -> set[str]:
        """Слова имени и фраз — по ним карточка ранжируется под фразу пользователя."""
        haystack = " ".join((self.name, self.description, *self.phrases))
        return _tokens(haystack)


def _tokens(text: str) -> set[str]:
    return {match.group(0).casefold() for match in _WORD.finditer(text)}


def _json_type(slot_type: str) -> str:
    mapping = {
        "int": "integer",
        "integer": "integer",
        "number": "number",
        "float": "number",
        "bool": "boolean",
        "boolean": "boolean",
    }
    return mapping.get(slot_type.casefold(), "string")


def select_cards(
    cards: Sequence[CommandCard],
    utterance: str,
    *,
    limit: int = _DEFAULT_LIMIT,
    budget_chars: int = _DEFAULT_BUDGET_CHARS,
) -> list[CommandCard]:
    """Самые близкие к фразе команды, обрезанные по числу и по бюджету символов.

    Отбор — по доле общих слов фразы и карточки. Команды без единого общего слова
    остаются в хвосте: они попадут в список, только если под бюджет влезли все
    более релевантные, — так модель видит и точные попадания, и запас, но не весь
    справочник целиком.
    """
    wanted = _tokens(utterance)

    def score(card: CommandCard) -> tuple[int, int]:
        overlap = len(wanted & card.tokens())
        # Второй ключ — стабильность: одинаковый вход даёт одинаковый порядок.
        return (overlap, -card.command_id)

    ranked = sorted(cards, key=score, reverse=True)
    chosen: list[CommandCard] = []
    spent = 0
    for card in ranked[: max(limit, 0)]:
        line = card.render()
        spent += len(line) + 1
        if chosen and spent > budget_chars:
            break
        chosen.append(card)
    return chosen


def render_catalog(
    cards: Sequence[CommandCard],
    utterance: str = "",
    *,
    limit: int = _DEFAULT_LIMIT,
    budget_chars: int = _DEFAULT_BUDGET_CHARS,
) -> str:
    """Готовый блок списка команд для подстановки в NLU-промпт."""
    selected = select_cards(cards, utterance, limit=limit, budget_chars=budget_chars)
    return "\n".join(card.render() for card in selected)


def command_tool_name(command_id: int) -> str:
    """Имя инструмента для команды с этим идентификатором."""
    return f"{TOOL_PREFIX}{command_id}"


def parse_command_tool(name: str) -> int | None:
    """Идентификатор команды из имени инструмента, или ``None`` для чужого имени."""
    if not name.startswith(TOOL_PREFIX):
        return None
    try:
        return int(name[len(TOOL_PREFIX) :])
    except ValueError:
        return None


def command_tools(cards: Sequence[CommandCard]) -> list[LlmTool]:
    """Команды пользователя в виде инструментов для провайдеров с tool calling."""
    tools: list[LlmTool] = []
    for card in cards:
        properties = {slot.name: slot.as_property() for slot in card.slots}
        required = [slot.name for slot in card.slots if slot.required]
        parameters: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            parameters["required"] = required
        description = card.description or card.name
        if card.phrases:
            description = f"{description}. Например: {card.phrases[0]}"
        tools.append(
            LlmTool(
                name=command_tool_name(card.command_id),
                description=description,
                parameters=parameters,
            )
        )
    return tools


def action_tools(schemas: Sequence[ActionSchema]) -> list[LlmTool]:
    """Встроенные действия (задача 19) в виде инструментов модели."""
    tools: list[LlmTool] = []
    for schema in schemas:
        tools.append(
            LlmTool(
                name=schema.name,
                description=schema.description_ru or schema.name,
                parameters=dict(schema.json_schema),
            )
        )
    return tools


@dataclass(frozen=True, slots=True)
class ActionReply:
    """Итог исполнения действия, пригодный и для озвучки, и для возврата модели."""

    ok: bool
    spoken: str = ""
    detail: str = ""
    error: str = ""
    dangerous: bool = False
    content: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)
    timed_out: bool = False
    outcome: ExecutionResult | None = None

    @property
    def execution(self) -> ExecutionResult:
        """Сохранить отказ и отмену реестра без превращения в общую ошибку."""
        return self.outcome or (ExecutionResult.OK if self.ok else ExecutionResult.ERROR)

    @property
    def as_tool_result(self) -> str:
        """Что вернуть модели как результат tool call, чтобы она это озвучила."""
        return self.spoken or self.detail or ("ошибка: " + self.error if self.error else "готово")

    @property
    def for_agent(self) -> str:
        """Результат для цикла агента: озвучка плюс содержимое и причина сбоя.

        Озвучка говорит, ЧТО сделано; агенту нужно и СОДЕРЖИМОЕ (прочитанный
        текст, найденные пути) из :attr:`content`, иначе он не сможет построить
        следующий шаг на результате предыдущего.
        """
        parts: list[str] = []
        if self.spoken.strip():
            parts.append(self.spoken.strip())
        if self.content:
            parts.append(self.content)
        if not self.ok and self.detail and self.detail not in parts:
            parts.append(self.detail)
        if not self.ok and self.error:
            parts.append(f"ошибка: {self.error}")
        return " ".join(parts).strip() or ("готово" if self.ok else "ошибка")


def _render_value(value: Any, *, limit: int = 2000) -> str:
    """Компактно показать типизированный результат действия агенту.

    Строку отдаём как есть, последовательность записей — через их ``as_data`` или ``as_dict``,
    сложные объекты (OCR, окна, снимки) — в структурированном виде для вызова следующих шагов;
    результат обрезаем, чтобы один вызов не съел контекст модели.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value[:limit]
    if isinstance(value, list | tuple):
        rendered: list[str] = []
        for item in list(value)[:50]:
            as_data = getattr(item, "as_data", None)
            if callable(as_data):
                rendered.append(str(as_data()))
                continue
            as_dict = getattr(item, "as_dict", None)
            if callable(as_dict):
                try:
                    d = as_dict()
                    if isinstance(d, dict) and "title" in d and "rect" in d:
                        t = d.get("title") or d.get("process")
                        rendered.append(f"«{t}» (pid={d.get('pid')}, rect={d.get('rect')})")
                    else:
                        rendered.append(str(d))
                    continue
                except Exception:
                    pass
            rendered.append(str(item))
        return "; ".join(rendered)[:limit]
    as_data = getattr(value, "as_data", None)
    if callable(as_data):
        return str(as_data())[:limit]
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        try:
            d = as_dict()
            if isinstance(d, dict):
                if "text" in d and "blocks" in d:
                    block_strs = []
                    for b in d.get("blocks", [])[:30]:
                        if isinstance(b, dict):
                            t = str(b.get("text", "")).strip()
                            r = b.get("rect")
                            if t and isinstance(r, dict):
                                left = r.get("left", 0)
                                top = r.get("top", 0)
                                width = r.get("width")
                                height = r.get("height")
                                right = (
                                    r.get("right")
                                    if "right" in r
                                    else (left + width if width is not None else left)
                                )
                                bottom = (
                                    r.get("bottom")
                                    if "bottom" in r
                                    else (top + height if height is not None else top)
                                )
                                cx = (left + right) // 2
                                cy = (top + bottom) // 2
                                block_strs.append(f"«{t}» center=({cx}, {cy})")
                    text_preview = str(d.get("text", "")).strip()
                    lines = [f"Текст:\n{text_preview}"]
                    if block_strs:
                        lines.append("Координаты элементов: " + "; ".join(block_strs))
                    return "\n".join(lines)[:limit]
                return str(d)[:limit]
        except Exception:
            pass
    return str(value)[:limit]


_HESITATION_WORDS: Final = r"[эеа]+(?:-[эеа]+)*|[эеа]мм*|мм+|типа|как\s+его|это\s+самое"

_HESITATION_RE: Final = re.compile(
    rf"\b(?:{_HESITATION_WORDS})\b",
    re.IGNORECASE,
)

_OPEN_PREFIX_RE: Final = re.compile(
    rf"^(?:(?:привет|здравствуй(?:те)?|слушай|айрис|пожалуйста|эй|плиз|ну(?:-?\s*ка)?|{_HESITATION_WORDS})\s+)*"
    r"(?:[ао]ткр[оы][йеюи][а-я]*(?:-?ка)?(?:те)?|"
    r"запу[сщ]ь?[тщ][иье][а-я]*(?:-?ка)?(?:те)?|"
    r"вкл[юи]ч[а-я]*(?:-?ка)?(?:те)?|"
    r"вруб[а-я]*(?:-?ка)?(?:те)?|"
    r"старт[а-я]*(?:-?ка)?(?:те)?|"
    r"(?:по|па)каж[а-я]*(?:-?ка)?(?:те)?)\s*"
    r"(?:\s+ка)?"
    rf"(?:\s+(?:мне|нам|пожалуйста|плиз|быстро|поскорее|сейчас|ка|{_HESITATION_WORDS}))*"
    r"\s+",
    re.IGNORECASE,
)
_ENTER_APP_RE: Final = re.compile(
    r"^(?:(?:айрис|пожалуйста)\s+)*(?:зайди(?:те)?|перейди(?:те)?|войди(?:те)?)\s+"
    r"(?:в|во)\s+(?=(?:приложение|программу|прогу)\s+)",
    re.IGNORECASE,
)
_EXPLICIT_APP_RE: Final = re.compile(
    r"^(?:приложение|приложения|программу|программа|прогу|проге|игру|игре|софт|"
    r"ярлык|ярлычок)\s+",
    re.IGNORECASE,
)
_EXPLICIT_SITE_RE: Final = re.compile(
    r"^(?:сайт|сайте|страницу|страничку|ссылку|веб-сайт|вебсайт)\s+",
    re.IGNORECASE,
)
_DESKTOP_LOCATION_RE: Final = re.compile(
    r"(?:^|\s)(?:на\s+(?:мо[её]м\s+)?рабочем\s+столе|"
    r"с\s+(?:моего\s+)?рабочего\s+стола)(?=\s|[,.!?]|$)",
    re.IGNORECASE,
)
_STEAM_LIBRARY_RE: Final = re.compile(
    r"(?:(?:в\s+)?библиотеку\s+(?:(?:в\s+)?steam|стим(?:а)?|в\s+стиме)"
    r"|(?:steam|стим)(?:\s*,\s*|\s+(?:и|затем|потом)\s+)"
    r"(?:зайди|перейди|открой|покажи)\s+(?:в\s+)?библиотеку)",
    re.IGNORECASE,
)


def is_steam_library_request(utterance: str) -> bool:
    text = utterance.strip().rstrip(".!?")
    opening = _OPEN_PREFIX_RE.match(text) or re.match(r"^(?:зайди|перейди)\s+", text, re.IGNORECASE)
    return opening is not None and _STEAM_LIBRARY_RE.fullmatch(text[opening.end() :]) is not None


_TARGET_FILLERS: Final = frozenset(
    {
        "мой",
        "моя",
        "мое",
        "моё",
        "любимый",
        "любимая",
        "любимое",
        "этот",
        "эта",
        "это",
        "наш",
        "наша",
        "наше",
        "свой",
        "своя",
        "свое",
        "своё",
    }
)

_QUESTION_STARTERS: Final = frozenset(
    {
        "кто",
        "что",
        "где",
        "когда",
        "куда",
        "откуда",
        "почему",
        "зачем",
        "как",
        "сколько",
        "какой",
        "какая",
        "какое",
        "какие",
        "каком",
        "какую",
        "каких",
        "чей",
        "чья",
        "чье",
        "чьи",
        "расскажи",
        "объясни",
        "подскажи",
        "посоветуй",
        "напомни",
        "помоги",
        "напиши",
        "привет",
        "здравствуй",
        "здравствуйте",
        "пока",
        "спасибо",
    }
)

_NON_WEB_WORDS: Final = frozenset(
    {
        "окно",
        "окна",
        "окне",
        "дверь",
        "двери",
        "дверцу",
        "форточка",
        "форточку",
        "глаза",
        "глаз",
        "рот",
        "секрет",
        "тайну",
        "тайна",
        "пакет",
        "коробка",
        "коробку",
        "бутылка",
        "бутылку",
        "банка",
        "банку",
        "холодильник",
        "занавеска",
        "занавеску",
        "штора",
        "шторы",
        "жалюзи",
        "сундук",
        "чемодан",
        "сумка",
        "сумку",
        "карман",
        "кран",
        "вода",
        "воду",
        "газ",
        "шкаф",
        "книга",
        "книгу",
        "парашют",
        "погода",
        "погоду",
        "погоде",
        "время",
        "времени",
        "курс",
        "курсы",
        "дела",
        "новость",
        "новости",
    }
)


_OPEN_VERBS_SINGLE: Final = frozenset(
    {
        "открой",
        "аткрой",
        "откройте",
        "запусти",
        "запустите",
        "запусьти",
        "включи",
        "включите",
        "вруби",
        "врубите",
        "старт",
        "покажи",
        "покажите",
        "пакажи",
    }
)


_FOLLOWUP_VERBS: Final = r"""
    (?:
        зайди|зайдите|зайти|перейди|перейдите|перейти|войди|войдите|войти
        |подожди|подождите|подождать|жди|ждите
        |кликни|кликните|кликнуть|нажми|нажмите|нажать|щёлкни|щелкни|щелкните|тыкни|тыркни
        |напиши|напишите|написать|введи|введите|ввести|напечатай|напечатайте|напечатать
        |найди|найдите|найти|поищи|поищите|поискать
        |сделай|сделайте|сделать|выполни|выполните|выполнить
        |выбери|выберите|выбрать
        |перенеси|перенесите|перенести|перемести|переместите|переместить
        |скопируй|скопируйте|скопировать|скопируй-ка
        |удали|удалите|удалить|сотри|сотрите
        |создай|создайте|создать|создай-ка
        |сохрани|сохраните|сохранить
        |посмотри|посмотрите|посмотреть|проверь|проверьте|проверить|глянь|гляньте|взгляни|взгляните
        |включи|включите|включить|выключи|выключите|выключить|вруби|врубите|врубить|выруби|вырубите
        |поставь|поставьте|поставить|установи|установите|установить
        |убавь|убавьте|убавить|прибавь|прибавьте|прибавить
        |сверни|сверните|свернуть|разверни|разверните|развернуть
        |закрой|закройте|закрыть
        |открой|откройте|открыть|запусти|запустите|запустить
        |заскринь|заскриньте|сфоткай|сфоткайте|прочитай|прочитайте|переименуй|переименуйте|отправь|отправьте
        |поиграй|поиграйте|сыграй|сыграйте
        |посчитай|посчитайте|подсчитай|подсчитайте|вычисли|вычислите
    )\b
"""

_COMPOUND_ACTION_RE: Final = re.compile(
    rf"""(?xi)
    (?:\s*(?:,\s*|\s+)(?:и|а\s+затем|затем|после\s+чего|потом|дальше|далее)\s+|\s*,\s*)
    {_FOLLOWUP_VERBS}
    """
)

# STT may leave consecutive instructions without punctuation or a conjunction.
_OPEN_FOLLOWUP_RE: Final = re.compile(rf"(?xi)\s+{_FOLLOWUP_VERBS}")
_FOLLOWUP_START_RE: Final = re.compile(rf"(?xi){_FOLLOWUP_VERBS}")
_QUOTED_TEXT_RE: Final = re.compile(r'«[^»]*»|“[^”]*”|"[^"]*"')
_FOLDER_NAME_RE: Final = re.compile(
    r"^папку\s+(?:(?:с\s+названием|под\s+названием)\s+)?(.+)$", re.I
)
_NEW_TEXT_FILE_RE: Final = re.compile(
    r"^создай(?:те)?\s+(?:(?:в\s+ней|там)\s+)?(?:пустой\s+)?текстовый\s+файл\s+"
    r"(?:(?:с\s+названием|под\s+названием)\s+)?(.+)$",
    re.I,
)


def _outside_quotes(text: str) -> str:
    return _QUOTED_TEXT_RE.sub(lambda match: "·" * len(match[0]), text)


def _strip_fillers(text: str) -> str:
    cleaned = _HESITATION_RE.sub(" ", text).strip()
    words = cleaned.split()
    while words and words[0].lower() in _TARGET_FILLERS:
        words.pop(0)
    res = " ".join(words).strip()
    return _HESITATION_RE.sub(" ", res).strip()


def _parse_open_request(utterance: str) -> tuple[str | None, str, str] | None:
    text = utterance.strip()
    match = _OPEN_PREFIX_RE.match(text) or _ENTER_APP_RE.match(text)
    if not match:
        return None
    rest = text[match.end() :].lstrip()
    searchable = _outside_quotes(rest)
    followups = (_COMPOUND_ACTION_RE.search(searchable), _OPEN_FOLLOWUP_RE.search(searchable))
    boundary = min((step.start() for step in followups if step), default=len(rest))
    raw_target = rest[:boundary]
    if boundary < len(rest):
        raw_target = re.sub(
            r"\s+(?:и\s+)?(?:там|в\s+н[её]м|в\s+ней)\s*$", "", raw_target, flags=re.IGNORECASE
        )
    target = _strip_fillers(raw_target)
    mode = None
    m_app = _EXPLICIT_APP_RE.match(target)
    m_site = _EXPLICIT_SITE_RE.match(target)
    if m_app:
        mode, target = "app", _strip_fillers(target[m_app.end() :])
    elif m_site:
        mode, target = "site", _strip_fillers(target[m_site.end() :])
    browser_context = re.search(r"\bв\s+браузере\b", target, re.IGNORECASE)
    if browser_context:
        target = (target[: browser_context.start()] + target[browser_context.end() :]).strip()
        if mode is None and (site_prefix := _EXPLICIT_SITE_RE.match(target)):
            target = _strip_fillers(target[site_prefix.end() :])
        mode = "site"
    location = _DESKTOP_LOCATION_RE.search(target) if mode != "site" else None
    if location:
        target = f"{target[:location.start()]} {target[location.end():]}".strip(" ,.!?")
        mode = "desktop"
        app_prefix = _EXPLICIT_APP_RE.match(target)
        if app_prefix:
            target = target[app_prefix.end() :]
        target = _strip_fillers(target)
    return (mode, target, rest[boundary:]) if target else None


def is_compound_action(utterance: str) -> bool:
    if _COMPOUND_ACTION_RE.search(_outside_quotes(utterance)):
        return True
    request = _parse_open_request(utterance)
    return request is not None and bool(request[2])


def parse_open_sequence(utterance: str) -> tuple[str | None, str, tuple[str, ...]] | None:
    """Выделить открытие приложения и явно произнесённые следующие действия."""
    text = utterance.strip()
    opening = _OPEN_PREFIX_RE.match(text)
    if (
        opening is None
        or not re.search(r"\b(?:открой(?:те)?|запусти(?:те)?)\b", opening[0], re.IGNORECASE)
    ) and not _ENTER_APP_RE.match(text):
        return None
    request = _parse_open_request(utterance)
    if request is None or not request[2]:
        return None
    mode, target, tail = request
    searchable = _outside_quotes(tail)
    # Союз или запятая имеют приоритет перед той же границей без разделителя.
    by_verb = {match.end(): match.start() for match in _OPEN_FOLLOWUP_RE.finditer(searchable)}
    by_verb.update(
        (match.end(), match.start()) for match in _COMPOUND_ACTION_RE.finditer(searchable)
    )
    clauses: list[str] = []
    boundaries = sorted(by_verb.items())
    for index, (end, start) in enumerate(boundaries):
        verb = _FOLLOWUP_START_RE.search(searchable, start, end)
        if verb is not None:
            stop = boundaries[index + 1][1] if index + 1 < len(boundaries) else len(tail)
            clause = tail[verb.start() : stop]
            if index + 1 < len(boundaries):
                clause = re.sub(r"\s+и\s+это\s*$", "", clause, flags=re.I)
            clauses.append(clause.strip() if index + 1 == len(boundaries) else clause.strip(" ,"))
    return (mode, target.strip('«»“”"'), tuple(clauses)) if clauses else None


def parse_open_folder(utterance: str) -> tuple[str, str | None] | None:
    """Открыть указанную папку и при необходимости создать в ней пустой файл."""
    if not re.match(r"^(?:айрис\s*,?\s+)?открой(?:те)?\s+", utterance.strip(), re.I):
        return None
    request = _parse_open_request(utterance)
    if request is None:
        return None
    mode, target, tail = request
    folder = _FOLDER_NAME_RE.fullmatch(target.strip(" ,!?"))
    if folder is None or mode in {"site", "app"}:
        return None
    path = folder[1].strip().strip('«»“”"')
    if not path:
        return None
    if mode == "desktop" and not re.match(r"^(?:[a-z]:[/\\]|[/\\]|~[/\\])", path, re.I):
        if any(char in path for char in ':/\\<>"|?*') or path in {".", ".."}:
            return None
        path = f"Desktop/{path}"
    elif not re.match(
        r"^(?:[a-z]:[/\\]|[/\\]|~[/\\]|(?:desktop|документы|загрузки|рабочий стол)[/\\]|"
        r"(?:desktop|документы|загрузки|рабочий стол)$)",
        path,
        re.I,
    ):
        return None
    if not tail.strip():
        return path, None
    sequence = parse_open_sequence(utterance)
    if sequence is None or len(sequence[2]) != 1:
        return None
    file = _NEW_TEXT_FILE_RE.fullmatch(sequence[2][0].strip(" .!?"))
    if file is None:
        return None
    name = file[1].strip().strip('«»“”"')
    if not name or any(char in name for char in ':/\\<>"|?*') or name.endswith((".", " ")):
        return None
    if re.fullmatch(r"(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])", name.split(".")[0], re.I):
        return None
    return path, name if name.casefold().endswith(".txt") else f"{name}.txt"


def parse_app_wait(clause: str) -> tuple[int, int] | None:
    """Предел ожидания окна и минимальная пауза для явно заданной длительности."""
    match = re.fullmatch(
        r"(?:подожди(?:те)?|подождать|жди(?:те)?)\s+(.+)", clause.strip(" ,.!?"), re.IGNORECASE
    )
    if match is None:
        return None
    phrase = match[1]
    tokens = tokenize(phrase)
    if re.search(r"\bпока\b.*\b(?:загруз|прогруз|откро|появ|запуст)\w*", phrase, re.I):
        mentioned_seconds = any(token.startswith("секунд") for token in tokens)
        seconds = [
            number.value
            for word in tokens
            if mentioned_seconds and (number := parse_number(word)) is not None and number.value > 0
        ]
        return int(min(10, max(seconds, default=10)) * 1000), 0
    duration = parse_duration(phrase)
    if duration is None or duration.words != len(tokens):
        return None
    milliseconds = int(duration.value.total_seconds() * 1000)
    return (10_000, milliseconds) if 0 < milliseconds <= 10_000 else None


def parse_open_target(utterance: str) -> tuple[str | None, str] | None:
    text = utterance.strip()
    if _OPEN_PREFIX_RE.match(text) or _ENTER_APP_RE.match(text):
        request = _parse_open_request(text)
        return (request[0], request[1]) if request is not None else None

    cleaned = _strip_fillers(text)
    if not cleaned or any(p in cleaned for p in "?!;,"):
        return None
    words = cleaned.split()
    if len(words) > 4:
        return None
    first_lower = words[0].lower()
    if first_lower in _QUESTION_STARTERS or first_lower in _OPEN_VERBS_SINGLE:
        return None
    if cleaned.lower() in _NON_WEB_WORDS:
        return None
    if _COMPOUND_ACTION_RE.search(cleaned):
        return None
    return None, cleaned


def is_local_open_request(utterance: str) -> bool:
    if is_steam_library_request(utterance):
        return True
    parsed = parse_open_target(utterance)
    return parsed is not None and parsed[0] in {"desktop", "app"}


def parse_image_search(utterance: str) -> str | None:
    """Разобрать просьбу показать картинки, сохранив приложение «Фотографии»."""
    text = utterance.strip()
    opening = _OPEN_PREFIX_RE.match(text) or re.match(
        r"^(?:(?:а|ну|пожалуйста)\s+)*(?:найди|найдите|поищи)\s+", text, re.IGNORECASE
    )
    if opening is None or is_compound_action(text):
        return None
    rest = _strip_fillers(text[opening.end() :])
    if _EXPLICIT_APP_RE.match(rest):
        return None
    rest = re.sub(r"\bв\s+(?:браузере|интернете)\b", "", rest, flags=re.IGNORECASE).strip()
    found = re.fullmatch(
        r"(?:фотографии|фотографию|фото|картинки|картинку|изображения|изображение)\s+(.+)",
        rest,
        re.IGNORECASE,
    )
    if found is None:
        return None
    return found.group(1).strip(" .,!?…") or None


def detect_instant_question(utterance: str) -> str:
    """Только прямые вопросы с данными; поиск и составные команды остаются агенту."""
    if is_compound_action(utterance):
        return ""
    text = " ".join(utterance.casefold().replace("ё", "е").split()).strip(" .,!?…")
    text = re.sub(r"^(?:(?:а|ну|скажи|подскажи|пожалуйста|мне)\b[,\s]*)+", "", text)
    if re.match(
        r"^(?:(?:какая|какой|как|что|сколько|сейчас|сегодня|завтра|послезавтра|"
        r"будет|там|у нас|с)\s+)*"
        r"(?:погод[ауыей]|прогноз(?:\s+погоды)?|температура)\b",
        text,
    ):
        return "weather"
    if re.match(r"^(?:сколько\s+(?:сейчас\s+)?времени|который\s+час|время\b)", text):
        return "time"
    if re.match(
        r"^(?:курс\s+(?:доллара|евро|юаня|рубля)|сколько\s+стоит\s+(?:доллар|евро|юань))\b", text
    ):
        return "rates"
    return ""


def resolve_web_url(target: str, *, timeout: float = 0.5) -> str | None:
    """Универсальное динамическое разрешение имени или запроса в веб-адрес."""
    from ayris.actions.system.browser import normalize_url

    try:
        return normalize_url(target)
    except Exception:
        pass

    try:
        import json
        import urllib.parse
        import urllib.request

        q = urllib.parse.quote(target.strip())
        suggest_url = f"https://suggestqueries.google.com/complete/search?client=chrome&q={q}"
        req = urllib.request.Request(suggest_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if len(data) > 1 and isinstance(data[1], list):
                types = (
                    data[4].get("google:suggesttype", [])
                    if len(data) > 4 and isinstance(data[4], dict)
                    else []
                )
                for item, stype in zip(data[1], types, strict=False):
                    if not isinstance(item, str):
                        continue
                    if (
                        stype == "NAVIGATION"
                        or item.startswith("http://")
                        or item.startswith("https://")
                    ):
                        return item
                    if re.match(r"^(?:www\.)?[\w-]+\.[a-z]{2,}(?:/.*)?$", item, re.IGNORECASE):
                        return f"https://{item}"
    except Exception:
        pass

    return None


_BLUETOOTH_NAME: Final = r"(?:bluetooth|блюту[зс](?:а|у|ом|е)?)"
_BLUETOOTH_CONTROL: Final = re.compile(
    rf"(?:(?P<on>включи(?:ть|те)?|вруби(?:ть|те)?|активируй)|"
    rf"(?P<off>выключи(?:ть|те)?|выруби(?:ть|те)?|отключи(?:ть|те)?)|"
    rf"(?P<toggle>переключи(?:ть|те)?))\s+(?:мне\s+)?{_BLUETOOTH_NAME}\b",
    re.IGNORECASE,
)


def parse_bluetooth_request(utterance: str) -> tuple[str, dict[str, str]] | None:
    """Resolve an explicit Bluetooth request without guessing from song titles."""
    text = " ".join(utterance.casefold().replace("ё", "е").split()).strip(" .,!?…")
    text = re.sub(r"^пожалуйста[,\s]+|[,\s]+пожалуйста$", "", text)
    text = re.sub(r"^(?:можешь|можете)\s+", "", text)
    control = _BLUETOOTH_CONTROL.fullmatch(text)
    if control:
        mode = "on" if control.group("on") else "off" if control.group("off") else "toggle"
        return "SetBluetooth", {"mode": mode}
    status = (
        rf"(?:{_BLUETOOTH_NAME}|(?:статус|состояние)\s+{_BLUETOOTH_NAME}|"
        rf"(?:включен|выключен|работает)\s+ли\s+{_BLUETOOTH_NAME}|"
        rf"{_BLUETOOTH_NAME}\s+(?:включен|выключен|работает)|"
        rf"проверь\s+(?:(?:состояние|статус)\s+)?{_BLUETOOTH_NAME})"
    )
    if re.fullmatch(status, text):
        return "GetBluetoothState", {}
    if re.fullmatch(rf"открой(?:те)?\s+(?:настройки|параметры)\s+{_BLUETOOTH_NAME}", text):
        return "RunApp", {"app": "проводник", "arguments": "ms-settings:bluetooth"}
    return None


def is_bluetooth_control_request(utterance: str) -> bool:
    """Keep compound radio commands out of the music search fast path."""
    text = re.sub(r"^(?:пожалуйста[,\s]+)?(?:можешь\s+)?", "", utterance.strip().casefold())
    return _BLUETOOTH_CONTROL.match(text) is not None


class RegistryGateway:
    """Исполнение выбора модели через реестр действий — единственная дверь к нему.

    И мгновенные ответы, и tool call ходят только сюда, а отсюда — только в
    :meth:`~ayris.actions.registry.ActionRegistry.execute`, где уже сидят проверки
    прав и подтверждение опасных команд (задачи 39, 40). Модель не получает
    отдельного пути к действиям, поэтому ужесточать защиту в двух местах не надо.
    """

    def __init__(
        self,
        registry: ActionRegistry,
        *,
        detect: InstantDetector | None = None,
        instant_action: str = "InstantAnswer",
    ) -> None:
        self._registry = registry
        self._detect = detect if detect is not None else detect_instant_question
        self._instant_action = instant_action

    def instant_answer(
        self, utterance: str, *, request_id: str = "", cancel: Callable[[], bool] | None = None
    ) -> str | None:
        """Мгновенный ответ на фразу, если её claim какой-нибудь провайдер.

        Вопрос без явного провайдера (просто «расскажи что-нибудь») не перехватыва-
        ется здесь: детектор возвращает пустой вид, и фраза уходит к модели. Так
        числа и даты не выдумываются, а болтовня остаётся болтовнёй.
        """
        reply = self.instant_reply(utterance, request_id=request_id, cancel=cancel)
        return reply.spoken if reply is not None else None

    def instant_reply(
        self, utterance: str, *, request_id: str = "", cancel: Callable[[], bool] | None = None
    ) -> ActionReply | None:
        """Сохранить статус источника: ошибка сервиса не является успешным ответом."""
        kind = self._detect(utterance)
        if not kind:
            return None
        if not self._registry.has(self._instant_action):
            return None
        params = {"query": utterance}
        if self._instant_action != "InstantAnswer":
            params["kind"] = kind
        return self.run_action(
            self._instant_action,
            params,
            request_id=request_id,
            cancel=cancel,
        )

    def agent_app_params(self, mode: str | None, name: str) -> dict[str, Any] | None:
        """Выбрать однозначно установленное приложение для начала UI-команды."""
        if not self._registry.has("RunApp"):
            return None
        from ayris.actions.system.app_index import AppAmbiguous, AppNotFound, get_app_index

        index = get_app_index()
        desktop = mode == "desktop"
        try:
            candidate = index.resolve_desktop(name) if desktop else index.resolve(name)
        except AppAmbiguous:
            return {"app": name, "desktop_only": desktop, "reuse_existing": True}
        except AppNotFound:
            return None
        if not candidate.installed or candidate.confidence < 1.0:
            return None
        return {
            "app": name if desktop else candidate.app_id,
            "desktop_only": desktop,
            "expected_app_id": candidate.app_id,
            "expected_target": candidate.target.strip(),
            "reuse_existing": True,
        }

    def has_action(self, name: str) -> bool:
        return self._registry.has(name)

    def open_target(
        self, utterance: str, *, request_id: str = "", cancel: Callable[[], bool] | None = None
    ) -> ActionReply | None:
        if is_steam_library_request(utterance):
            return self.run_action("OpenSteamLibrary", {}, request_id=request_id, cancel=cancel)
        parsed = parse_open_target(utterance)
        image_query = None if parsed and parsed[0] == "desktop" else parse_image_search(utterance)
        if image_query:
            return self.run_action(
                "SearchWeb",
                {"query": image_query, "mode": "images"},
                request_id=request_id,
                cancel=cancel,
            )
        if not parsed:
            return None
        mode, target = parsed
        text = utterance.strip()
        has_open_verb = bool(_OPEN_PREFIX_RE.match(text) or _ENTER_APP_RE.match(text))
        has_compound = is_compound_action(utterance)
        is_explicit_url = bool(
            re.search(r"^(?:https?://|www\.)|(?:\.[\w-]{2,}(?:/.*)?)$", target, re.IGNORECASE)
        )
        # The same intent gate applies to installed apps and websites. In
        # particular, a misheard address must not resolve to the Ayris app.
        if not has_open_verb and mode != "site" and not is_explicit_url:
            return None
        from ayris.actions.system.app_index import (
            AppAmbiguous,
            AppCandidate,
            AppNotFound,
            get_app_index,
        )

        def _wrap(rep: ActionReply | None) -> ActionReply | None:
            if rep is not None and rep.ok and has_compound:
                extra = "К действию внутри программы перейдите в приложении."
                spk = rep.spoken.rstrip()
                if spk and not spk.endswith("."):
                    spk += "."
                return replace(rep, spoken=f"{spk} {extra}" if spk else extra)
            return rep

        if mode == "desktop":
            return _wrap(
                self.run_action(
                    "RunApp",
                    {"app": target, "desktop_only": True},
                    request_id=request_id,
                    cancel=cancel,
                )
            )

        target_lower = target.casefold().strip()
        if target_lower in _NON_WEB_WORDS and mode != "app":
            if mode == "site":
                return ActionReply(
                    ok=False,
                    spoken=f"«{target}» не похоже на адрес сайта.",
                    error="not an address",
                )
            return None

        # 1. Local installed apps have priority (unless user explicitly said "сайт <target>")
        index = get_app_index()
        uninstalled_candidate: AppCandidate | None = None
        if mode != "site":
            try:
                resolved_candidate = index.resolve(target)
                if resolved_candidate.installed:
                    return _wrap(
                        self.run_action(
                            "RunApp",
                            {"app": resolved_candidate.app_id},
                            request_id=request_id,
                            cancel=cancel,
                        )
                    )
                uninstalled_candidate = resolved_candidate
            except AppAmbiguous as exc:
                return ActionReply(ok=False, spoken=exc.user_message, error=exc.technical)
            except AppNotFound as exc:
                if mode == "app":
                    return ActionReply(ok=False, spoken=exc.user_message, error=exc.technical)

        if mode == "app":
            if uninstalled_candidate is not None:
                return _wrap(
                    self.run_action(
                        "RunApp",
                        {"app": uninstalled_candidate.app_id},
                        request_id=request_id,
                        cancel=cancel,
                    )
                )
            return ActionReply(
                ok=False,
                spoken=f"Приложение «{target}» не найдено на этом компьютере.",
                error="app not found",
            )

        # 2. Universal web resolution (aliases, suggest navigation, transliteration + DNS)
        web_url = resolve_web_url(target)
        if web_url:
            return _wrap(
                self.run_action("OpenURL", {"url": web_url}, request_id=request_id, cancel=cancel)
            )

        # 3. Uninstalled app notification
        if uninstalled_candidate is not None:
            return _wrap(
                self.run_action(
                    "RunApp",
                    {"app": uninstalled_candidate.app_id},
                    request_id=request_id,
                    cancel=cancel,
                )
            )

        # 4. Fallback for explicit open commands: open browser web search
        # "включи", "вруби", "сыграй" are media/device commands, never browser searches.
        if (has_open_verb or mode == "site") and not re.search(
            r"\b(?:вкл[юи]ч|вруб|сыграй|поиграй)\w*", utterance, re.IGNORECASE
        ):
            if self._registry.has("SearchWeb"):
                return _wrap(
                    self.run_action(
                        "SearchWeb", {"query": target}, request_id=request_id, cancel=cancel
                    )
                )
            return ActionReply(
                ok=False,
                spoken=f"«{target}» не похоже на адрес сайта.",
                error="not an address",
            )

        return None

    @timing_span("action_dispatch")
    def run_action(
        self,
        name: str,
        params: Mapping[str, Any] | None = None,
        *,
        request_id: str = "",
        command_id: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> ActionReply:
        """Выполнить действие и свести его итог к пригодной для озвучки реплике."""
        from ayris.core.errors import (
            ActionError,
            ActionNotConfirmed,
            ActionRequiresAdmin,
            ActionTargetError,
            ActionTimeout,
        )

        try:
            dangerous = self._registry.get(name).meta.is_dangerous
            if cancel is None:
                result = self._registry.execute(
                    name, params, request_id=request_id, command_id=command_id
                )
            else:
                result = self._registry.execute(
                    name, params, request_id=request_id, command_id=command_id, cancel=cancel
                )
        except ActionNotConfirmed as exc:
            return ActionReply(
                ok=False,
                spoken=exc.user_message,
                error=exc.technical,
                dangerous=True,
                outcome=ExecutionResult.CANCELLED,
            )
        except ActionRequiresAdmin as exc:
            return ActionReply(
                ok=False,
                spoken=exc.user_message,
                error=exc.technical,
                outcome=ExecutionResult.DENIED,
            )
        except ActionTimeout as exc:
            return ActionReply(
                ok=False, spoken=exc.user_message, error=exc.technical, timed_out=True
            )
        except ActionTargetError as exc:
            diagnostics = "\n".join(
                str(exc.data.get(key, "")) for key in ("observation", "recovery")
            ).strip()
            return ActionReply(
                ok=False,
                spoken=exc.user_message,
                error=exc.technical,
                content=diagnostics,
                data=exc.data,
                outcome=ExecutionResult.CANCELLED if cancel is not None and cancel() else None,
            )
        except ActionError as exc:
            _log.info("действие %s не выполнено: %s", name, exc.technical)
            hint = _outside_allowed_roots_hint(exc.technical)
            return ActionReply(
                ok=False,
                spoken=exc.user_message,
                error=exc.technical,
                content=hint,
                outcome=ExecutionResult.CANCELLED if cancel is not None and cancel() else None,
            )
        return ActionReply(
            ok=bool(result.ok),
            spoken=result.message_ru,
            detail=result.detail,
            content=_render_value(result.value, limit=6000 if name == "UiInspect" else 2000),
            data=dict(result.data),
            dangerous=dangerous,
        )

    def action_tools(self) -> list[LlmTool]:
        """Все зарегистрированные действия как инструменты модели."""
        return action_tools(self._registry.describe_all())


def _outside_allowed_roots_hint(technical: str) -> str:
    """Подсказать модели разрешённые корни при ошибке выхода за allowed_dirs."""
    if not technical.startswith("path outside allowed roots:"):
        return ""
    try:
        from ayris.core.config import get_settings

        allowed = tuple(get_settings().actions.files.allowed_dirs)
    except Exception:
        return ""
    if not allowed:
        return ""
    roots = ", ".join(allowed)
    return (
        f"Разрешённые папки: {roots}. "
        "Используй путь через ~/Desktop/имя, ~/Documents/имя или ~/Downloads/имя "
        "вместо выдуманного имени пользователя (например Public)."
    )
