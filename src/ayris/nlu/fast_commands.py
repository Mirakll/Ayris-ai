"""Локальный каталог команд поверх Matcher. Здесь нет исполнения действий.

Цель выбирается из наблюдений провайдера, сохраняется целиком и ещё раз
проверяется самим действием в ActionRegistry. Уточнение никогда не запускает
повторный поиск по отображаемому имени.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Protocol

from ayris.audio.music_commands import NEXT, PAUSE, PREV, RESUME, parse_music_volume
from ayris.nlu.context import (
    ContextObject,
    ContextSnapshot,
    ObjectKind,
    PendingKind,
    PendingRequest,
)
from ayris.nlu.matcher import Matcher, Trigger, TriggerKind
from ayris.nlu.slot_types import RelativeValue, SlotContext, default_registry


class TargetProvider(Protocol):
    """Только чтение; вызывается в рабочем потоке после совпадения фразы."""

    def targets(
        self, kind: str, query: str, snapshot: ContextSnapshot
    ) -> tuple[ContextObject, ...]: ...

    def slot_context(self, snapshot: ContextSnapshot) -> SlotContext: ...


@dataclass(frozen=True, slots=True)
class FastMatch:
    kind: str
    phrase: str
    groups: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FastPlan:
    action: str = ""
    params: Mapping[str, Any] = field(default_factory=dict)
    target: ContextObject | None = None
    pending: PendingRequest | None = None
    message: str = ""
    phrase: str = ""
    speak_aloud: bool = True
    source_request_id: str = ""
    fallback: bool = False


# Регулярные выражения — обычные Trigger, обязательно на всю фразу. Нечёткое
# совпадение здесь выключено: «дальше расскажи» не означает следующий трек.
_NUMBER = r"\d{1,3}(?:\s*(?:%|процент(?:а|ов)?))?"
_COUNT = r"(?:\d+|полтора|полторы)(?: с половиной)?"
_UNIT = r"(?:секунд[ауы]?|минут[ауы]?|час(?:а|ов)?|день|дня|дней)"
_DURATION_PART = rf"(?:{_COUNT}\s*{_UNIT}|секунда|секунду|минута|минуту|час|день|полчаса|полминуты)"
_DURATION = rf"{_DURATION_PART}(?:\s+{_DURATION_PART}){{0,2}}"
# normalize() стирает знаки чисел и кавычки. Не превращаем «-5» в «5»,
# цитируемую команду — в приказ, а составное открытие — в один запуск.
_SIGNED_NUMBER = re.compile(r"(?<!\w)[+−–-]\s*\d")
_QUOTED_COMMAND = re.compile(
    r'(?:^|[\s,:;])[«"“„`]\s*(?:закрой|открой|запусти|поставь|установи|дальше|назад|пауза|'
    r"сведения (?:о выбранном|об этом) файле|размер выбранного файла|что это за файл)\b",
    re.IGNORECASE,
)
_COMPOUND_OPEN = re.compile(r"\b(?:и|затем|потом)\s+\S")
_RULES: tuple[tuple[str, str], ...] = (
    (
        "volume_down",
        r"^(?:(?:убавь|уменьши|снизь) громкость|сделай громкость ниже)$",
    ),
    (
        "volume_up",
        r"^(?:(?:прибавь|увеличь) громкость|сделай громкость выше)$",
    ),
    ("volume", rf"^(?:сделай )?(?P<volume>(?:тише|потише|громче|погромче) на {_NUMBER})$"),
    ("volume", rf"^(?:сделай )?(?P<volume>на {_NUMBER} (?:тише|потише|громче|погромче))$"),
    ("volume", rf"^(?:(?:поставь|установи|сделай) )?громкость(?: на)? (?P<volume>{_NUMBER})$"),
    ("volume_more", r"^(?:еще немного|еще чуть чуть|еще чуть-чуть)$"),
    (
        "pause",
        r"^(?:пауза|паузу|на паузу|поставь (?:музыку )?на паузу|"
        r"останови (?:музыку|воспроизведение)|выключи музыку)$",
    ),
    (
        "resume",
        r"^(?:продолжи|продолжай|играй|возобнови|сними с паузы|"
        r"(?:продолжи|продолжить|возобнови|возобновить) (?:музыку|воспроизведение))$",
    ),
    (
        "next",
        r"^(?:дальше|следующий|следующая|следующий трек|следующую песню|"
        r"скип|скипни|пропусти(?: трек| песню)?)$",
    ),
    (
        "previous",
        r"^(?:назад|предыдущий|предыдущая|предыдущий трек|предыдущую песню|"
        r"верни (?:трек|песню|прошлый)|прошлый трек|прошлая песня)$",
    ),
    ("open", r"^(?:открой|запусти)(?: приложение| программу)? (?P<query>.+)$"),
    ("focus", r"^(?:покажи окно|переключись на(?: окно)?) (?P<query>.+)$"),
    ("close_current", r"^закрой (?:это|текущее|активное) окно$"),
    ("close_context", r"^закрой (?:это|его|ее)$"),
    ("close", r"^закрой (?:окно )?(?P<query>.+)$"),
    (
        "timer",
        rf"^(?:поставь|установи|запусти) таймер(?: на)? (?P<duration>{_DURATION})"
        r"(?: (?:с названием|под названием) (?P<label>.+))?$",
    ),
    ("timer", rf"^таймер на (?P<duration>{_DURATION})$"),
    ("timer_missing", r"^(?:поставь|установи|запусти) таймер$"),
    ("timer_last", r"^(?:отмени|удали|останови) последний таймер$"),
    ("timer_cancel", r"^(?:отмени|удали|останови) таймер(?: (?P<query>.+))?$"),
    (
        "timer_list",
        r"^(?:покажи таймеры|список таймеров|какие таймеры|сколько осталось на таймере)$",
    ),
)

_FILE_INFO_PHRASES = (
    "сведения о выбранном файле",
    "размер выбранного файла",
    "что это за файл",
    "сведения об этом файле",
)

_MEDIA = {"pause": "YMPause", "resume": "YMPlay", "next": "YMNext", "previous": "YMPrev"}
_TRANSPORT_PHRASES = (("next", NEXT), ("previous", PREV), ("pause", PAUSE), ("resume", RESUME))


class FastCommands:
    def __init__(self, provider: TargetProvider) -> None:
        self.provider = provider
        self.slot_types = default_registry()
        rules = [(kind, pattern, TriggerKind.REGEX) for kind, pattern in _RULES]
        rules.extend(("file_info", phrase, TriggerKind.PHRASE) for phrase in _FILE_INFO_PHRASES)
        rules.extend(
            (kind, phrase, TriggerKind.PHRASE)
            for kind, phrases in _TRANSPORT_PHRASES
            for phrase in sorted(phrases)
        )
        self._kinds = tuple(kind for kind, _, _ in rules)
        self.matcher = Matcher.from_triggers(
            Trigger(
                id=i,
                command_id=i,
                kind=trigger_kind,
                pattern=pattern,
                fuzzy=False,
                # Специальная команда всегда старше общего «открой/закрой X»;
                # длина regex не должна выбирать значение местоимения.
                priority=0 if kind in {"open", "close"} else 20,
            )
            for i, (kind, pattern, trigger_kind) in enumerate(rules, 1)
        )

    def match(self, text: str) -> FastMatch | None:
        if text.lstrip().startswith(('"', "'", "«", "“", "„", "`")) or _QUOTED_COMMAND.search(text):
            return None
        music_volume = parse_music_volume(text)
        if music_volume is not None:
            if music_volume.kind in {"up", "down"}:
                return FastMatch(f"volume_{music_volume.kind}", text, {"contextual": "music"})
            return FastMatch("music_volume", text)
        if _SIGNED_NUMBER.search(text):
            return None
        result = self.matcher.match(text)
        if result is None:
            return None
        return FastMatch(self._kinds[result.command_id - 1], text, result.raw_groups)

    def plan(
        self,
        match: FastMatch,
        snapshot: ContextSnapshot,
        request_id: str,
        *,
        music_active: bool = False,
    ) -> FastPlan:
        kind = match.kind
        groups = match.groups
        phrase = match.phrase
        if kind == "music_volume" or (music_active and groups.get("contextual") == "music"):
            return FastPlan(
                action="MusicCommand", params={"phrase": phrase}, phrase=phrase, speak_aloud=False
            )
        if kind == "volume_more":
            command = snapshot.command
            if (
                command is None
                or command.action != "AdjustVolume"
                or command.target is None
                or not snapshot.follow_up_active
                or not snapshot.target_is_current(command.target)
            ):
                return FastPlan(message="Сначала скажи, сделать громче или тише.", phrase=phrase)
            more_params = dict(command.slots)
            more_params["amount"] = max(1, self.provider.slot_context(snapshot).step // 2)
            return FastPlan(
                action="AdjustVolume", params=more_params, target=command.target, phrase=phrase
            )
        if kind.startswith("volume"):
            action = "AdjustVolume"
            params: dict[str, Any] = {}
            if kind in ("volume_up", "volume_down"):
                params["direction"] = "up" if kind == "volume_up" else "down"
            else:
                slot_type = self.slot_types.get("volume")
                value = slot_type.safe_parse(groups["volume"], SlotContext()) if slot_type else None
                if isinstance(value, int):
                    action, params = "SetVolume", {"level": value}
                elif isinstance(value, RelativeValue) and (
                    value.amount is None or (1 <= value.amount <= 100 and value.amount % 1 == 0)
                ):
                    params = {
                        "direction": value.direction.value,
                        "amount": int(value.amount) if value.amount is not None else None,
                    }
                else:
                    return FastPlan(message="Укажи громкость от 0 до 100 процентов.", phrase=phrase)
            return self._choose(
                action,
                params,
                self.provider.targets("audio", "", snapshot),
                match,
                snapshot,
                request_id,
                "Какое устройство?",
                "Не вижу доступного устройства вывода звука.",
            )
        if kind in _MEDIA:
            targets = self.provider.targets("player", kind, snapshot)
            if music_active and len(targets) > 1:
                builtin = tuple(item for item in targets if item.source == "builtin:ym")
                if len(builtin) == 1:
                    targets = builtin
            return self._choose(
                _MEDIA[kind],
                {},
                targets,
                match,
                snapshot,
                request_id,
                "В каком плеере?",
                "Не вижу подходящего плеера. Открой его и повтори команду.",
            )
        if kind == "file_info":
            # Даже местоимение означает текущий наблюдённый выбор Проводника.
            # Упоминание пути в разговоре не даёт право прочитать этот файл.
            targets = tuple(
                item
                for item in self.provider.targets("file", "", snapshot)
                if item.kind is ObjectKind.FILE and item.window_identity is not None
            )
            return self._choose(
                "FileInfo",
                {},
                targets,
                match,
                snapshot,
                request_id,
                "О каком выбранном файле рассказать?",
                "Выдели файл в Проводнике и повтори команду.",
            )
        if kind == "open":
            query = groups["query"]
            if _COMPOUND_OPEN.search(query):
                return FastPlan(
                    message="Назови одно приложение, которое нужно открыть.",
                    phrase=phrase,
                    fallback=True,
                )
            targets = self.provider.targets("app", query, snapshot)
            if not any(snapshot.target_is_current(target) for target in targets):
                return FastPlan(
                    message="Не нашла это приложение среди установленных.",
                    phrase=phrase,
                    fallback=True,
                )
            return self._choose(
                "RunApp",
                {},
                targets,
                match,
                snapshot,
                request_id,
                "Какое приложение открыть?",
                "Не нашла это приложение среди установленных.",
            )
        if kind in ("focus", "close", "close_current", "close_context"):
            query = groups.get("query", "")
            source = "window"
            if kind == "close_current":
                source = "foreground"
            elif kind == "close_context":
                remembered = tuple(
                    item
                    for item in snapshot.objects
                    if item.kind is ObjectKind.WINDOW and snapshot.target_is_current(item)
                )
                if len(remembered) == 1:
                    identity = remembered[0].window_identity
                    if identity is None:
                        return FastPlan(
                            message="Контекст окна недоступен. Назови окно заново.", phrase=phrase
                        )
                    return self._choose(
                        "CloseWindow",
                        {
                            "expected_foreground_hwnd": identity[0],
                            "expected_foreground_pid": identity[1],
                        },
                        remembered,
                        match,
                        snapshot,
                        request_id,
                        "Какое окно закрыть?",
                        "",
                    )
                # «Это» без надёжной ссылки — вопрос даже при одном окне.
                return self._choose(
                    "CloseWindow",
                    {},
                    self.provider.targets("window", "", snapshot),
                    match,
                    snapshot,
                    request_id,
                    "Какое окно закрыть?",
                    "Не вижу окна, которое можно закрыть. Назови его.",
                    force_question=True,
                )
            return self._choose(
                "FocusWindow" if kind == "focus" else "CloseWindow",
                {},
                self.provider.targets(source, query, snapshot),
                match,
                snapshot,
                request_id,
                "Какое окно выбрать?",
                "Не нашла такое открытое окно.",
            )
        if kind in ("timer", "timer_missing"):
            if kind == "timer_missing":
                pending = PendingRequest(
                    kind=PendingKind.SLOT,
                    question="На сколько поставить таймер?",
                    slot="duration",
                    slot_type="duration",
                    action="SetTimer",
                    phrase=phrase,
                    request_id=request_id,
                    profile_id=snapshot.profile_id,
                )
                return FastPlan(pending=pending, phrase=phrase)
            slot_type = self.slot_types.get("duration")
            value = (
                slot_type.safe_parse(groups["duration"], SlotContext(now=snapshot.at))
                if slot_type
                else None
            )
            return self.timer_plan(value, groups.get("label", ""), phrase)
        if kind == "timer_list":
            return FastPlan(action="ListTimers", phrase=phrase)
        if kind == "timer_last":
            target = next(
                (
                    item
                    for item in snapshot.objects
                    if item.kind is ObjectKind.TIMER and snapshot.target_is_current(item)
                ),
                None,
            )
            if target is None:
                return FastPlan(
                    message="Не помню последний таймер в этом профиле. Скажи «покажи таймеры».",
                    phrase=phrase,
                )
            return FastPlan(
                action="CancelTimer", params=dict(target.params), target=target, phrase=phrase
            )
        return self._choose(
            "CancelTimer",
            {},
            self.provider.targets("timer", groups.get("query", ""), snapshot),
            match,
            snapshot,
            request_id,
            "Какой таймер отменить?",
            "Не нашла такого активного таймера.",
        )

    @staticmethod
    def timer_plan(value: object, label: str, phrase: str) -> FastPlan:
        if (
            not isinstance(value, timedelta)
            or not 1 <= value.total_seconds() <= 86400 * 30
            or value.total_seconds() % 1
        ):
            return FastPlan(
                message="Укажи длительность таймера от секунды до 30 дней.", phrase=phrase
            )
        return FastPlan(
            action="SetTimer",
            params={"seconds": int(value.total_seconds()), "label": label},
            phrase=phrase,
        )

    @staticmethod
    def _choose(
        action: str,
        params: Mapping[str, Any],
        targets: tuple[ContextObject, ...],
        match: FastMatch,
        snapshot: ContextSnapshot,
        request_id: str,
        question: str,
        missing: str,
        *,
        force_question: bool = False,
    ) -> FastPlan:
        targets = tuple(item for item in targets if snapshot.target_is_current(item))
        if not targets:
            return FastPlan(message=missing, phrase=match.phrase)
        if len(targets) == 1 and not force_question:
            target = targets[0]
            return FastPlan(
                action=action,
                params={**params, **target.params},
                target=target,
                phrase=match.phrase,
                speak_aloud=action not in _MEDIA.values(),
            )
        if len(targets) > 8:
            return FastPlan(
                message=(
                    "Выделено больше восьми файлов. Оставь выбранным нужный файл."
                    if action == "FileInfo"
                    else "Подходит больше восьми целей. Назови приложение или заголовок точнее."
                ),
                phrase=match.phrase,
            )
        options = "; ".join(f"{i} — {item.name[:120]}" for i, item in enumerate(targets, 1))
        pending = PendingRequest(
            kind=PendingKind.CHOICE,
            question=f"{question} {options}.",
            action=action,
            phrase=match.phrase,
            request_id=request_id,
            profile_id=snapshot.profile_id,
            known=dict(params),
            choices=targets,
            window_identity=(
                snapshot.window.identity
                if snapshot.window
                and any(
                    item.kind is ObjectKind.WINDOW
                    or (item.kind is ObjectKind.FILE and item.window_identity is not None)
                    for item in targets
                )
                else None
            ),
        )
        return FastPlan(pending=pending, phrase=match.phrase)
