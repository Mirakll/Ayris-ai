"""Локальные фразы, строгие границы и выбор только наблюдавшихся целей."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from ayris.audio.music_commands import NEXT, PAUSE, PREV, RESUME
from ayris.nlu.context import (
    ContextObject,
    ContextSnapshot,
    ContextTtl,
    DialogContext,
    LastCommand,
    ObjectKind,
    PendingKind,
    WindowInfo,
)
from ayris.nlu.fast_commands import FastCommands
from ayris.nlu.followup import AnswerStatus, answer_pending
from ayris.nlu.matcher import MatchKind
from ayris.nlu.slot_types import SlotContext

pytestmark = pytest.mark.unit

NOW = datetime(2026, 11, 10, 12, tzinfo=UTC)
WINDOW = WindowInfo(title="Заметки", process="notes.exe", pid=42, hwnd=101)
FILE_PHRASES = (
    "сведения о выбранном файле",
    "размер выбранного файла",
    "что это за файл",
    "сведения об этом файле",
)


class Provider:
    def __init__(self, targets: tuple[ContextObject, ...] = (), *, step: int = 10) -> None:
        self.items = targets
        self.calls: list[tuple[str, str]] = []
        self.step = step
        self.slot_calls = 0

    def targets(self, kind, query, snapshot):
        self.calls.append((kind, query))
        return self.items

    def slot_context(self, snapshot):
        self.slot_calls += 1
        return SlotContext(now=snapshot.at, step=self.step)


def observed(kind=ObjectKind.WINDOW, *, name="Заметки", value="101:42", **kwargs: object):
    return ContextObject(
        kind=kind,
        name=name,
        value=value,
        source="test-provider",
        verified=True,
        at=NOW,
        profile_id=1,
        params={"hwnd": 101, "pid": 42},
        **kwargs,
    )


def snapshot(**kwargs: object):
    return ContextSnapshot(at=NOW, profile_id=1, window=WINDOW, **kwargs)


def planned(phrase, provider=None, state=None):
    provider = provider or Provider()
    catalog = FastCommands(provider)
    match = catalog.match(phrase)
    assert match is not None, phrase
    return catalog.plan(match, state or snapshot(), "request-1")


@pytest.mark.parametrize(
    ("phrase", "kind"),
    [
        ("закрой это окно", "close_current"),
        ("закрой текущее окно", "close_current"),
        ("закрой это", "close_context"),
        ("закрой его", "close_context"),
        ("закрой её", "close_context"),
        ("закрой окно блокнот", "close"),
        ("закрой блокнот", "close"),
        ("запусти таймер", "timer_missing"),
        ("запусти таймер на пять минут", "timer"),
        ("запусти блокнот", "open"),
        ("покажи окно блокнот", "focus"),
        ("переключись на блокнот", "focus"),
        ("отмени последний таймер", "timer_last"),
        ("отмени таймер чай", "timer_cancel"),
        ("покажи таймеры", "timer_list"),
    ],
)
def test_specific_command_wins_over_generic_open_and_close(phrase, kind):
    provider = Provider()
    match = FastCommands(provider).match(phrase)
    assert match is not None
    assert match.kind == kind
    assert provider.calls == []
    assert provider.slot_calls == 0


@pytest.mark.parametrize(
    ("kind", "phrases"),
    [("next", NEXT), ("previous", PREV), ("pause", PAUSE), ("resume", RESUME)],
)
def test_every_shared_transport_phrase_is_an_exact_trigger(kind, phrases):
    catalog = FastCommands(Provider())
    for phrase in phrases:
        match = catalog.match(phrase)
        assert match is not None, phrase
        assert match.kind == kind
        result = catalog.matcher.match(phrase)
        assert result is not None and result.kind is MatchKind.EXACT


@pytest.mark.parametrize(
    "phrase",
    [
        "дальше расскажи про музыку",
        "назад в прошлое",
        "продолжи рассказ",
        "пауза между словами",
        "не закрывай окно",
        "не закрой это",
        "если закрой это окно",
        "скажи открой браузер",
        "что означает поставь на паузу",
        "ты можешь сказать громче",
        "«дальше»",
        "Айрис, «закрой это окно»",
        "громкость -5",
        "громкость −5",
        "громкость 1010",
        "громкость пять и открой браузер",
        "таймер на -5 минут",
        "таймер на минус пять минут",
        "таймер на пять минут и открой браузер",
        "таймер на 5 10 минут",
        "таймер на пять минут потом",
        "таймер на полтора часа назад",
        "скажи сведения о выбранном файле",
        "что это за файл и запусти его",
        "прочитай выбранный файл",
        "измени выбранный файл",
        "покажи содержимое выбранного файла",
        "«размер выбранного файла»",
        "Айрис, «что это за файл»",
    ],
)
def test_unrelated_negative_and_quoted_phrases_do_not_match(phrase):
    provider = Provider()
    assert FastCommands(provider).match(phrase) is None
    assert provider.calls == []


@pytest.mark.parametrize(
    ("phrase", "seconds"),
    [
        ("поставь таймер на пять минут", 300),
        ("запусти таймер на полтора часа", 5400),
        ("таймер на два с половиной часа", 9000),
        ("таймер на полчаса", 1800),
        ("таймер на минуту", 60),
        ("таймер на час тридцать минут", 5400),
        ("таймер на две минуты тридцать секунд", 150),
        ("таймер на один день", 86400),
    ],
)
def test_russian_durations_use_typed_parser(phrase, seconds):
    plan = planned(phrase)
    assert plan.action == "SetTimer"
    assert plan.params == {"seconds": seconds, "label": ""}
    assert plan.target is None


def test_timer_label_and_missing_duration():
    plan = planned("поставь таймер на пять минут с названием чай")
    assert plan.params == {"seconds": 300, "label": "чай"}
    missing = planned("запусти таймер")
    assert missing.action == ""
    assert missing.pending is not None
    assert missing.pending.kind is PendingKind.SLOT
    assert missing.pending.action == "SetTimer"
    assert missing.pending.slot_type == "duration"
    assert missing.pending.request_id == "request-1"
    assert missing.pending.profile_id == 1


@pytest.mark.parametrize("seconds", [0, -1, 0.5, 30 * 86400 + 1])
def test_invalid_timer_range_is_never_executed(seconds):
    plan = FastCommands.timer_plan(timedelta(seconds=seconds), "", "таймер")
    assert not plan.action and plan.message


@pytest.mark.parametrize(
    ("phrase", "action", "params"),
    [
        ("потише", "AdjustVolume", {"direction": "down"}),
        ("сделай громче", "AdjustVolume", {"direction": "up"}),
        ("громкость пятьдесят", "SetVolume", {"level": 50}),
        ("сделай на десять процентов тише", "AdjustVolume", {"direction": "down", "amount": 10}),
        ("погромче на двадцать", "AdjustVolume", {"direction": "up", "amount": 20}),
    ],
)
def test_volume_commands_keep_the_verified_device(phrase, action, params):
    target = replace(
        observed(ObjectKind.DEVICE, value="speakers"), params={"device_id": "speakers"}
    )
    provider = Provider((target,))
    plan = planned(phrase, provider)
    assert plan.action == action
    assert plan.target is target
    assert plan.params == {**params, "device_id": "speakers"}
    assert provider.calls == [("audio", "")]


def test_more_reuses_direction_device_and_half_the_configured_step():
    target = replace(
        observed(ObjectKind.DEVICE, value="speakers"), params={"device_id": "speakers"}
    )
    command = LastCommand(
        action="AdjustVolume",
        slots={"direction": "down", "amount": 20, "device_id": "speakers"},
        target=target,
        at=NOW,
    )
    provider = Provider(step=6)
    plan = planned("ещё немного", provider, snapshot(command=command, touched_at=NOW))
    assert plan.action == "AdjustVolume"
    assert plan.target is target
    assert plan.params == {"direction": "down", "amount": 3, "device_id": "speakers"}
    assert provider.calls == []
    assert provider.slot_calls == 1


@pytest.mark.parametrize("change", ["expired", "unverified", "wrong_profile", "missing"])
def test_more_cannot_reconstruct_a_target(change):
    target = observed(ObjectKind.DEVICE)
    if change == "expired":
        target = replace(target, at=NOW - timedelta(days=1))
    elif change == "unverified":
        target = replace(target, verified=False)
    elif change == "wrong_profile":
        target = replace(target, profile_id=2)
    command = LastCommand(action="AdjustVolume", target=None if change == "missing" else target)
    provider = Provider((observed(ObjectKind.DEVICE),))
    plan = planned("ещё немного", provider, snapshot(command=command, touched_at=NOW))
    assert not plan.action and plan.message
    assert provider.calls == []


def test_close_this_without_context_asks_even_for_one_open_window():
    target = observed()
    provider = Provider((target,))
    plan = planned("закрой это", provider)
    assert not plan.action
    assert plan.pending is not None
    assert plan.pending.choices == (target,)
    assert plan.pending.action == "CloseWindow"
    assert provider.calls == [("window", "")]


def test_close_this_uses_verified_reference_without_new_search():
    target = observed(window_identity=WINDOW.identity)
    provider = Provider()
    plan = planned("закрой его", provider, snapshot(objects=(target,)))
    assert plan.action == "CloseWindow"
    assert plan.target is target
    assert provider.calls == []


def test_close_current_requests_the_observed_foreground():
    provider = Provider((observed(),))
    plan = planned("закрой это окно", provider)
    assert plan.action == "CloseWindow"
    assert provider.calls == [("foreground", "")]


@pytest.mark.parametrize(
    "updates",
    [
        {"verified": False},
        {"source": "mention"},
        {"value": ""},
        {"at": NOW - timedelta(days=1)},
        {"at": NOW + timedelta(seconds=1)},
        {"profile_id": 2},
        {"window_identity": (999, 42)},
    ],
)
def test_an_invalid_observation_never_becomes_an_action(updates):
    provider = Provider((replace(observed(), **updates),))
    plan = planned("закрой блокнот", provider)
    assert not plan.action and plan.pending is None
    assert plan.message


def test_target_ttl_zero_disables_contextual_actions():
    plan = planned("закрой блокнот", Provider((observed(),)), snapshot(ttl=ContextTtl(objects=0)))
    assert not plan.action and plan.pending is None


def test_ambiguous_target_is_a_stable_numbered_choice():
    first = observed(name="Заметки — работа")
    second = replace(first, name="Заметки — дом", value="102:43", params={"hwnd": 102, "pid": 43})
    plan = planned("закрой заметки", Provider((first, second)))
    assert not plan.action and plan.pending is not None
    pending = plan.pending
    assert pending.choices == (first, second)
    assert pending.window_identity == WINDOW.identity
    assert pending.request_id == "request-1"
    assert "1 — Заметки — работа" in pending.question
    assert "2 — Заметки — дом" in pending.question
    assert second.params == {"hwnd": 102, "pid": 43}
    assert second.window_identity is None


@pytest.mark.parametrize(
    ("kind", "phrase"),
    [
        (ObjectKind.APP, "открой заметки"),
        (ObjectKind.DEVICE, "потише"),
        (ObjectKind.PLAYER, "поставь на паузу"),
        (ObjectKind.TIMER, "отмени таймер заметки"),
    ],
)
def test_non_window_choice_survives_a_foreground_switch(kind, phrase):
    foreground = [WINDOW]
    context = DialogContext(
        clock=lambda: NOW, window_probe=lambda: foreground[0], profile_id=1, autosave=False
    )
    first = replace(observed(kind), params={"target": "first"}, value="first")
    second = replace(first, name="Другая цель", params={"target": "second"}, value="second")
    plan = planned(phrase, Provider((first, second)), context.snapshot())
    assert plan.pending is not None and plan.pending.window_identity is None
    pending = context.set_pending(plan.pending)

    foreground[0] = WindowInfo(title="Браузер", process="browser.exe", pid=77, hwnd=202)
    current = context.snapshot()
    assert current.pending is pending
    result = answer_pending(current.pending, "второе")
    assert result.status is AnswerStatus.FILLED
    assert result.value is second
    assert result.slots == {**pending.known, "target": "second"}


def test_too_many_targets_get_one_specific_question():
    choices = tuple(replace(observed(), value=str(i)) for i in range(9))
    plan = planned("закрой заметки", Provider(choices))
    assert not plan.action and plan.pending is None
    assert "точнее" in plan.message


@pytest.mark.parametrize("phrase", ["открой неизвестное", "открой сайт example.com"])
def test_unresolved_open_allows_online_fallback(phrase):
    plan = planned(phrase)
    assert not plan.action and plan.fallback
    assert plan.message


def test_compound_open_does_not_resolve_a_partial_application_name():
    provider = Provider((observed(ObjectKind.APP),))
    plan = planned("открой блокнот и напиши привет", provider)
    assert plan.fallback and not plan.action
    assert provider.calls == []


def test_single_resolved_application_stays_local():
    target = replace(observed(ObjectKind.APP), params={"path": "notes.exe"})
    plan = planned("открой блокнот", Provider((target,)))
    assert plan.action == "RunApp"
    assert not plan.fallback
    assert plan.target is target


def test_last_timer_uses_its_identifier():
    target = replace(observed(ObjectKind.TIMER, value="timer-1"), params={"timer_id": "timer-1"})
    plan = planned("отмени последний таймер", state=snapshot(objects=(target,)))
    assert plan.action == "CancelTimer"
    assert plan.params == {"timer_id": "timer-1"}
    assert plan.target is target


def test_missing_last_timer_never_cancels_an_arbitrary_one():
    provider = Provider((observed(ObjectKind.TIMER),))
    plan = planned("отмени последний таймер", provider)
    assert not plan.action and plan.message
    assert provider.calls == []


def test_transport_runs_silently_against_verified_player():
    target = replace(
        observed(ObjectKind.PLAYER, value="session-1"), params={"session_id": "session-1"}
    )
    plan = planned("следующий трек", Provider((target,)))
    assert plan.action == "YMNext"
    assert plan.target is target
    assert not plan.speak_aloud


def selected_files(*names: str) -> tuple[ContextObject, ...]:
    folder = "C:/Ayris-test"
    items = [
        {
            "path": f"{folder}/{name}",
            "device": 1,
            "inode": index,
            "mode": 0o100644,
            "size": index * 1024,
            "mtime_ns": 1000,
            "ctime_ns": 500,
        }
        for index, name in enumerate(names, 1)
    ]
    selection = {
        "hwnd": WINDOW.hwnd,
        "pid": WINDOW.pid,
        "view_hwnd": 301,
        "folder": folder,
        "items": items,
    }
    return tuple(
        replace(
            observed(ObjectKind.FILE, name=name, value=f"{folder}/{name}"),
            source="explorer_selection",
            window_identity=WINDOW.identity,
            params={"path": f"{folder}/{name}", "expected_selection": selection},
        )
        for name in names
    )


@pytest.mark.parametrize("phrase", FILE_PHRASES)
def test_file_info_uses_current_selection_as_an_exact_local_command(phrase: str) -> None:
    target = selected_files("отчёт.txt")[0]
    previous = selected_files("предыдущий.txt")[0]
    provider = Provider((target,))
    catalog = FastCommands(provider)
    match = catalog.match(phrase)
    assert match is not None and match.kind == "file_info"
    raw_match = catalog.matcher.match(phrase)
    assert raw_match is not None and raw_match.kind is MatchKind.EXACT
    assert provider.calls == []

    plan = catalog.plan(match, snapshot(objects=(previous,)), "file-request")
    assert plan.action == "FileInfo" and plan.target is target
    assert plan.params == target.params
    assert plan.params["expected_selection"] is target.params["expected_selection"]
    assert plan.pending is None and not plan.fallback and plan.speak_aloud
    assert provider.calls == [("file", "")]


@pytest.mark.parametrize("phrase", FILE_PHRASES)
def test_file_info_missing_selection_does_not_use_a_remembered_path_or_llm(phrase: str) -> None:
    previous = selected_files("ранее выбранный.txt")[0]
    provider = Provider()
    plan = planned(phrase, provider, snapshot(objects=(previous,)))
    assert not plan.action and plan.target is None and plan.pending is None
    assert not plan.fallback and "Проводнике" in plan.message
    assert provider.calls == [("file", "")]


@pytest.mark.parametrize(
    "updates",
    [
        {"kind": ObjectKind.APP},
        {"verified": False},
        {"source": "mention"},
        {"value": ""},
        {"at": NOW - timedelta(days=1)},
        {"at": NOW + timedelta(seconds=1)},
        {"profile_id": 2},
        {"window_identity": (999, 42)},
        {"window_identity": None},
    ],
)
def test_file_info_refuses_an_untrusted_or_stale_observation(updates: dict[str, object]) -> None:
    target = replace(selected_files("отчёт.txt")[0], **updates)
    plan = planned("что это за файл", Provider((target,)))
    assert not plan.action and plan.pending is None and plan.target is None
    assert plan.message and not plan.fallback


def test_file_info_choice_keeps_original_selection_after_provider_changes() -> None:
    first, second = selected_files("первый.txt", "второй.txt")
    provider = Provider((first, second))
    plan = planned("сведения о выбранном файле", provider)
    assert not plan.action and not plan.fallback and plan.pending is not None
    pending = plan.pending
    assert pending.action == "FileInfo"
    assert pending.phrase == "сведения о выбранном файле"
    assert pending.request_id == "request-1"
    assert pending.profile_id == 1
    assert pending.window_identity == WINDOW.identity
    assert pending.choices == (first, second)
    assert "О каком выбранном файле" in pending.question
    assert "1 — первый.txt" in pending.question and "2 — второй.txt" in pending.question

    provider.items = selected_files("посторонний.txt")
    answer = answer_pending(pending, "второй")
    assert answer.status is AnswerStatus.FILLED
    assert answer.value is second and answer.slots == second.params
    assert answer.slots["expected_selection"] is second.params["expected_selection"]
    assert provider.calls == [("file", "")]


@pytest.mark.parametrize("change", ["window", "profile", "deadline"])
def test_file_info_choice_is_invalidated_with_its_context(change: str) -> None:
    foreground = [WINDOW]
    now = [NOW]
    context = DialogContext(
        clock=lambda: now[0], window_probe=lambda: foreground[0], profile_id=1, autosave=False
    )
    plan = planned(
        "что это за файл", Provider(selected_files("первый.txt", "второй.txt")), context.snapshot()
    )
    assert plan.pending is not None and plan.pending.window_identity == WINDOW.identity
    context.set_pending(plan.pending)
    if change == "window":
        foreground[0] = WindowInfo(title="Другое окно", process="browser.exe", pid=77, hwnd=202)
    elif change == "profile":
        context.reset(profile_id=2)
    else:
        now[0] += timedelta(seconds=21)
    assert context.snapshot().pending is None


def test_file_info_requires_a_smaller_selection_above_eight_files() -> None:
    targets = selected_files(*(f"file-{index}.txt" for index in range(9)))
    plan = planned("размер выбранного файла", Provider(targets))
    assert not plan.action and plan.pending is None and not plan.fallback
    assert "восьми файлов" in plan.message
