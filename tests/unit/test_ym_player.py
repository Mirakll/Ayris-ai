"""История «Моей волны» и отмена плеера, без сети и настоящего звука."""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from types import SimpleNamespace

import numpy as np
import pytest

from ayris.actions import registry as registry_module
from ayris.actions.media import ym_player
from ayris.core.errors import ActionError
from ayris.core.models import ExecutionResult

pytestmark = pytest.mark.unit


def track(track_id, *, available=True):
    return SimpleNamespace(
        id=track_id,
        title=f"Трек {track_id}",
        artists=[],
        albums=[],
        duration_ms=180_000,
        available=available,
    )


def batch(*ids: str, batch_id="batch-1"):
    return SimpleNamespace(
        batch_id=batch_id, sequence=[SimpleNamespace(track=track(i)) for i in ids]
    )


class Client:
    def __init__(self) -> None:
        self.report_unknown_fields = False
        self.feedback = []
        self.responses = deque()

    def rotor_station_feedback(self, station, **params: object):
        self.feedback.append((station, params))
        result = self.responses.popleft() if self.responses else True
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def player(monkeypatch):
    instance = ym_player.YMPlayer()
    instance._client = Client()
    monkeypatch.setattr(instance, "_run_playback", lambda _run: None)
    # Any unexpected real decode is a test failure, never a sound or HTTP call.
    monkeypatch.setattr(ym_player.av, "open", lambda *_a, **_k: pytest.fail("real decode"))
    monkeypatch.setattr(ym_player.sd, "OutputStream", lambda **_k: pytest.fail("real output"))
    yield instance
    instance.stop()
    with suppress(RuntimeError):
        instance._flush_feedback()


def write(player, run=None, output=None, seconds=0.1):
    run = run or player._playback
    frame = SimpleNamespace(to_ndarray=lambda: np.zeros((2, round(44100 * seconds))))
    return player._write_audio(run, frame, output or SimpleNamespace(write=lambda _data: None))


def feedback(player):
    player._flush_feedback()
    return [(station, data["type_"], data) for station, data in player._client.feedback]


def test_rotor_continuation_sends_settings_and_real_cursor_together(player):
    calls = []
    player._client.base_url = "https://example.invalid"
    player._client._request = SimpleNamespace(
        get=lambda url, params: calls.append((url, params))
        or {
            "id": {"type": "user", "tag": "onyourwave"},
            "sequence": [],
            "batchId": "batch-test",
            "pumpkin": False,
        }
    )
    wave = player._station_tracks("user:onyourwave", "played-42")
    assert wave.batch_id == "batch-test"
    assert calls == [
        (
            "https://example.invalid/rotor/station/user:onyourwave/tracks",
            {"settings2": "True", "queue": "played-42"},
        )
    ]


def test_new_batches_exclude_recent_queued_and_duplicate_tracks(player, monkeypatch):
    player._recent.extend(["heard"])
    player._queue.append(ym_player.YMTrack("queued", "", ""))
    player._current_track = ym_player.YMTrack("current", "", "")
    data = batch("heard", "queued", "current", "fresh", "fresh", "unavailable")
    data.sequence[-1].track.available = False
    monkeypatch.setattr(player, "_station_tracks", lambda _station, _cursor: data)
    tracks = player._radio_tracks("user:onyourwave", "current")
    assert [t.id for t in tracks] == ["fresh"]
    assert tracks[0].batch_id == "batch-1"
    assert tracks[0].station_id == "user:onyourwave"


def test_all_duplicate_batch_retries_are_bounded_and_keep_played_cursor(player, monkeypatch):
    player._recent.append("heard")
    calls = []
    monkeypatch.setattr(
        player,
        "_station_tracks",
        lambda _station, cursor: calls.append(cursor) or batch("heard"),
    )
    assert player._radio_tracks("user:onyourwave", "heard") == []
    assert calls == ["heard"] * 3


def test_rotor_feedback_follows_audible_playback_with_batch_and_duration(player, monkeypatch):
    batches = iter([batch("a", "b"), batch("c", batch_id="batch-2")])
    calls = []

    def station_tracks(station, cursor) -> SimpleNamespace:
        calls.append((station, cursor, len(player._client.feedback)))
        return next(batches)

    monkeypatch.setattr(player, "_station_tracks", station_tracks)
    assert player.play_wave().id == "a"
    assert [kind for _, kind, _ in feedback(player)] == ["radioStarted"]
    assert write(player, seconds=0.2)
    assert player.next_track().id == "b"
    assert write(player, seconds=0.1)
    run = player._playback
    player._on_track_finished(run)
    events = feedback(player)
    assert [kind for _, kind, _ in events] == [
        "radioStarted",
        "trackStarted",
        "skip",
        "trackStarted",
        "trackFinished",
    ]
    assert events[2][2]["track_id"] == "a"
    assert events[2][2]["batch_id"] == "batch-1"
    assert events[2][2]["total_played_seconds"] == pytest.approx(0.2)
    assert events[4][2]["total_played_seconds"] == pytest.approx(0.1)
    assert calls == [("user:onyourwave", "", 1), ("user:onyourwave", "b", 5)]
    assert player.get_status()["track_id"] == "c"
    # A stale EOF must not advance the new queue twice.
    player._on_track_finished(run)
    assert player.get_status()["track_id"] == "c"


def test_repeat_restarts_current_track_and_honours_manual_next(player, monkeypatch):
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    monkeypatch.setattr(player, "_station_tracks", lambda *_args: batch("a", "b", "c", "d"))
    assert player.play_wave().id == "a"
    for phrase in ("Айрис поставь песню матовтор", "Поставь песню на повтор"):
        reply = ym_player.execute_music_command(phrase, allow_search=False)
        assert reply.outcome is ExecutionResult.OK and reply.speak_aloud
        finished = player._playback
        player._on_track_finished(finished)
        assert player.get_status()["track_id"] == "a"
        assert player._playback is not finished

    assert player.next_track().id == "b"
    player._on_track_finished(player._playback)
    assert player.get_status()["track_id"] == "c"

    ym_player.execute_music_command("включи повтор")
    ym_player.execute_music_command("выключи повтор")
    player._on_track_finished(player._playback)
    assert player.get_status()["track_id"] == "d"


def test_now_playing_keeps_original_artist_and_title(player, monkeypatch):
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    player._start_track(ym_player.YMTrack("track", "Save Your Tears", "The Weeknd"))

    reply = ym_player.execute_music_command("Что сейчас играет?", allow_search=False)
    assert reply.text == "Сейчас играет: The Weeknd — Save Your Tears."
    assert reply.outcome is ExecutionResult.OK and reply.speak_aloud


def test_a_track_cancelled_before_audio_is_not_reported_as_listened(player, monkeypatch):
    monkeypatch.setattr(player, "_station_tracks", lambda _station, _cursor: batch("a"))
    player.play_wave()
    run = player._playback
    player.stop()
    assert not write(player, run)
    assert list(player._recent) == []
    assert [kind for _, kind, _ in feedback(player)] == ["radioStarted"]


def test_stop_during_first_audio_write_reports_started_and_terminal_once(player, monkeypatch):
    monkeypatch.setattr(player, "_station_tracks", lambda _station, _cursor: batch("a"))
    player.play_wave()
    entered, release = threading.Event(), threading.Event()

    def blocked_write(data) -> None:
        entered.set()
        assert release.wait(2)

    with ThreadPoolExecutor() as executor:
        future = executor.submit(write, player, output=SimpleNamespace(write=blocked_write))
        try:
            assert entered.wait(2)
            player.stop()
            assert not player.is_playing
        finally:
            release.set()
        assert not future.result(timeout=2)
    events = feedback(player)
    assert [kind for _, kind, _ in events] == ["radioStarted", "trackStarted", "skip"]
    assert events[-1][2]["total_played_seconds"] == pytest.approx(0.1)
    player.stop()
    assert len(feedback(player)) == 3


@pytest.mark.parametrize("operation", ["stop", "pause"])
def test_controls_work_while_radio_request_is_blocked(player, monkeypatch, operation):
    entered, release = threading.Event(), threading.Event()

    def blocked_station(station, cursor) -> SimpleNamespace:
        entered.set()
        assert release.wait(2)
        return batch("a")

    monkeypatch.setattr(player, "_station_tracks", blocked_station)
    with ThreadPoolExecutor() as executor:
        future = executor.submit(player.play_wave)
        try:
            assert entered.wait(2)
            control = executor.submit(getattr(player, operation))
            control.result(timeout=1)
        finally:
            release.set()
        result = future.result(timeout=2)
    if operation == "stop":
        assert result is None
        assert not player.is_playing
        assert player.get_status()["track_id"] == ""
    else:
        assert result.id == "a"
        assert player.is_paused
        assert player._playback.pause.is_set()
        player.resume()
        assert player.is_playing
        assert not player._playback.pause.is_set()


def test_source_change_clears_queue_and_history_but_preserves_listening_history(
    player, monkeypatch
):
    monkeypatch.setattr(player, "_station_tracks", lambda _station, _cursor: batch("a", "b", "c"))
    player.play_wave()
    write(player)
    player.next_track()
    write(player)
    player._client.search = lambda _query: SimpleNamespace(
        tracks=SimpleNamespace(results=[track("song")])
    )
    assert player.play_track("моя волна").id == "song"
    assert player._history == []
    assert player._queue == []
    assert player._station_id is None
    assert list(player._recent) == ["a", "b"]


def test_navigation_preserves_pause(player, monkeypatch):
    monkeypatch.setattr(player, "_station_tracks", lambda _station, _cursor: batch("a", "b"))
    player.play_wave()
    write(player)
    player.pause()
    assert player.next_track().id == "b"
    assert player.is_paused and player._playback.pause.is_set()
    assert player.prev_track().id == "a"
    assert player.is_paused and player._playback.pause.is_set()


def test_failed_feedback_cannot_be_hidden_by_later_success(player, monkeypatch):
    player._client.responses.extend([False, True])
    player._feedback("user:onyourwave", "trackStarted", track_id="a")
    player._feedback("user:onyourwave", "skip", track_id="a")
    requested = []
    monkeypatch.setattr(player, "_station_tracks", lambda *args: requested.append(args))
    with pytest.raises(RuntimeError, match="историю прослушивания"):
        player._radio_tracks("user:onyourwave", "a")
    assert requested == []


@pytest.mark.parametrize(
    "error", [ym_player.NetworkError("connection reset"), ym_player.TimedOutError()]
)
def test_transient_feedback_failure_preserves_event_order_and_timestamp(player, error):
    player._client.responses.extend([error, True, True])
    player._feedback("user:onyourwave", "trackStarted", track_id="a", timestamp=1000)
    player._feedback("user:onyourwave", "skip", track_id="a", timestamp=2000)

    events = feedback(player)

    assert [kind for _, kind, _ in events] == ["trackStarted", "trackStarted", "skip"]
    assert events[0] == events[1]
    assert events[0][2]["timestamp"] == 1000
    assert events[2][2]["timestamp"] == 2000
    assert all(0 < data["timeout"] <= 3.0 for _, _, data in events)


@pytest.mark.parametrize(
    "error",
    [ym_player.BadRequestError("invalid event"), ym_player.NotFoundError("station missing")],
)
def test_rejected_feedback_is_not_retried(player, error):
    player._client.responses.append(error)
    player._feedback("user:onyourwave", "trackStarted", track_id="a")

    with pytest.raises(RuntimeError, match="историю прослушивания"):
        player._flush_feedback()

    assert len(player._client.feedback) == 1


def test_repeated_network_failure_is_bounded_and_prevents_a_new_radio_batch(player, monkeypatch):
    player._client.responses.extend([ym_player.TimedOutError(), ym_player.TimedOutError()])
    player._feedback("user:onyourwave", "trackStarted", track_id="a")
    monkeypatch.setattr(
        player, "_station_tracks", lambda *_args: pytest.fail("history was not delivered")
    )

    with pytest.raises(RuntimeError, match="историю прослушивания"):
        player._radio_tracks("user:onyourwave", "a")

    assert len(player._client.feedback) == 2


def test_slow_stale_decoder_never_opens_output_or_revives_playback(player, monkeypatch):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    container = SimpleNamespace(streams=SimpleNamespace(audio=[object()]), close=closed.set)

    def blocked_open(*args: object, **kwargs: object) -> SimpleNamespace:
        entered.set()
        assert release.wait(2)
        return container

    monkeypatch.setattr(ym_player.av, "open", blocked_open)
    first = ym_player.YMTrack("a", "", "", direct_url="https://example.invalid/a")
    player._start_track(first)
    old_run = player._playback
    with ThreadPoolExecutor() as executor:
        future = executor.submit(ym_player.YMPlayer._run_playback, player, old_run)
        try:
            assert entered.wait(2)
            player._start_track(ym_player.YMTrack("b", "", ""))
            future.result(timeout=2)
            assert not closed.is_set()
        finally:
            release.set()
    assert closed.wait(2)
    assert player.get_status()["track_id"] == "b"
    assert player.is_playing


@pytest.mark.parametrize(
    "phrase", ["дальше расскажи", "включи музыку", "моя волна", "айрис дальше"]
)
def test_background_parser_never_searches_or_starts_wave(player, monkeypatch, phrase):
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    assert ym_player.handle_music_command(phrase, allow_search=False) == (False, "", False, "")


@pytest.mark.parametrize("active", [False, True])
def test_background_shortcut_is_exact_silent_and_requires_music(player, monkeypatch, active):
    calls = []
    player._is_playing = active
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    monkeypatch.setattr(player, "next_track", lambda: calls.append("next"))
    matched, _, speak, _ = ym_player.handle_music_command("Дальше!", allow_search=False)
    assert matched is active
    assert not speak
    assert calls == (["next"] if active else [])


@pytest.mark.parametrize(
    "phrase,method",
    [
        ("дальше", "next_track"),
        ("назад", "prev_track"),
        ("включи мою волну", "play_wave"),
        ("включи музыку", "play_wave"),
        ("включи рок", "play_wave"),
        ("включи песню пример", "play_track"),
    ],
)
@pytest.mark.parametrize("succeeded", [True, False])
def test_music_match_does_not_imply_success(player, monkeypatch, phrase, method, succeeded):
    from ayris.actions.system import app_index

    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    monkeypatch.setattr(
        app_index,
        "get_app_index",
        lambda: SimpleNamespace(resolve=lambda _q: SimpleNamespace(installed=False)),
    )
    calls = []

    def execute(*_args: object, **_kwargs: object) -> ym_player.YMTrack | None:
        calls.append(method)
        return ym_player.YMTrack("test", "Пример", "Исполнитель") if succeeded else None

    monkeypatch.setattr(player, method, execute)
    reply = ym_player.execute_music_command(phrase)
    assert calls == [method]
    assert reply.matched
    assert reply.outcome is (ExecutionResult.OK if succeeded else ExecutionResult.ERROR)
    assert reply.speak_aloud is (not succeeded and method not in {"next_track", "prev_track"})
    if not succeeded:
        assert reply.extra_chat == ""
        assert "Не удалось" in reply.text


@pytest.mark.parametrize("active", [True, False])
def test_pause_result_uses_player_state_and_remains_silent(player, monkeypatch, active):
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    if active:
        player._start_track(ym_player.YMTrack("test", "Пример", "Исполнитель"))
    reply = ym_player.execute_music_command("пауза")
    assert reply.matched and not reply.speak_aloud
    assert reply.outcome is (ExecutionResult.OK if active else ExecutionResult.ERROR)
    assert player.is_paused is active


@pytest.mark.parametrize("succeeded", [True, False])
def test_like_failure_is_not_a_successful_music_command(player, monkeypatch, succeeded):
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    monkeypatch.setattr(player, "like_current_track", lambda: succeeded)
    reply = ym_player.execute_music_command("лайк")
    assert reply.matched and not reply.speak_aloud
    assert reply.outcome is (ExecutionResult.OK if succeeded else ExecutionResult.ERROR)


@pytest.mark.parametrize(
    "phrase,kind,query,station,search_kind",
    [
        ("Айрис, дальше!", "next", "", "", "track"),
        ("назад", "previous", "", "", "track"),
        ("пауза", "pause", "", "", "track"),
        ("лайк", "like", "", "", "track"),
        ("что играет", "now_playing", "", "", "track"),
        ("включи музыку", "music", "", "", "track"),
        ("включи мою волну", "wave", "", "", "track"),
        ("включи рок", "wave", "рок", "genre:allrock", "track"),
        ("включи исполнителя сплин", "search", "сплин", "", "artist"),
        ("включи таймер", "search", "таймер", "", "track"),
        ("поставь песню таймер", "search", "таймер", "", "track"),
    ],
)
def test_music_detector_never_initialises_or_controls_player(
    monkeypatch, phrase, kind, query, station, search_kind
):
    from ayris.actions.system import app_index

    monkeypatch.setattr(ym_player, "get_ym_player", lambda: pytest.fail("created player"))
    monkeypatch.setattr(
        app_index,
        "get_app_index",
        lambda: SimpleNamespace(resolve=lambda _q: SimpleNamespace(installed=False)),
    )
    intent = ym_player.parse_music_command(phrase)
    assert intent == ym_player.MusicIntent(kind, query, station, search_kind)


@pytest.mark.parametrize(
    "phrase", ["включи example.com", "включи https://example.com", "включи блокнот"]
)
def test_music_detector_leaves_websites_and_installed_apps_to_their_routes(monkeypatch, phrase):
    from ayris.actions.system import app_index

    monkeypatch.setattr(ym_player, "get_ym_player", lambda: pytest.fail("created player"))
    monkeypatch.setattr(
        app_index,
        "get_app_index",
        lambda: SimpleNamespace(resolve=lambda _q: SimpleNamespace(installed=True)),
    )
    assert ym_player.parse_music_command(phrase) is None


@pytest.mark.parametrize(
    "phrase",
    [
        "поставь таймер на -5 минут",
        "Айрис, поставь таймер на −5 минут",
        "поставь таймер на 0 минут",
        "поставь таймер на 5 минут",
        "поставь таймер пять минут",
        "включи таймер на полчаса",
        "поставь таймер на непонятно сколько",
    ],
)
def test_music_detector_never_searches_for_a_timer_duration(monkeypatch, phrase):
    from ayris.actions.system import app_index

    monkeypatch.setattr(ym_player, "get_ym_player", lambda: pytest.fail("created player"))
    monkeypatch.setattr(app_index, "get_app_index", lambda: pytest.fail("music search route"))
    assert ym_player.parse_music_command(phrase) is None


def test_peek_player_does_not_create_a_missing_singleton(monkeypatch):
    monkeypatch.setattr(ym_player.YMPlayer, "_instance", None)
    monkeypatch.setattr(ym_player.YMPlayer, "instance", lambda: pytest.fail("created player"))
    assert ym_player.peek_ym_player() is None


@pytest.mark.parametrize("action_name", ["YMPlay", "YMPause", "YMNext", "YMPrev"])
def test_addressed_builtin_rejects_a_stale_generation_without_touching_other_players(
    player, monkeypatch, action_name
):
    from ayris.actions.media import smtc

    player._start_track(ym_player.YMTrack("a", "Первый", "Исполнитель"))
    old_generation = player.get_status()["generation"]
    player._start_track(ym_player.YMTrack("b", "Второй", "Исполнитель"))
    monkeypatch.setattr(ym_player, "peek_ym_player", lambda: player)
    monkeypatch.setattr(smtc, "get_sessions", lambda: pytest.fail("SMTC fallback"))
    action = getattr(smtc, action_name)()
    with pytest.raises(ActionError):
        action.run(action.Params(player_id=f"builtin:ym:{old_generation}"))
    assert player.get_status()["track_id"] == "b"
    assert player.is_playing


@pytest.mark.parametrize("action_name,expected_id", [("YMNext", "b"), ("YMPrev", "old")])
def test_addressed_builtin_checks_real_track_change(player, monkeypatch, action_name, expected_id):
    from ayris.actions.media import smtc

    player._start_track(ym_player.YMTrack("a", "Первый", "Исполнитель"))
    player._queue = [ym_player.YMTrack("b", "Второй", "Исполнитель")]
    player._history = [ym_player.YMTrack("old", "Старый", "Исполнитель")]
    player._position_s = 30.0
    generation = player.get_status()["generation"]
    monkeypatch.setattr(ym_player, "peek_ym_player", lambda: player)
    monkeypatch.setattr(smtc, "get_sessions", lambda: pytest.fail("SMTC fallback"))
    action = getattr(smtc, action_name)()
    result = action.run(action.Params(player_id=f"builtin:ym:{generation}"))
    assert result.ok and result.data["track_id"] == expected_id
    assert result.data["player_id"] == f"builtin:ym:{generation + 1}"


def test_addressed_builtin_pause_and_resume_confirm_state(player, monkeypatch):
    from ayris.actions.media import smtc

    player._start_track(ym_player.YMTrack("a", "Первый", "Исполнитель"))
    player_id = f"builtin:ym:{player.get_status()['generation']}"
    monkeypatch.setattr(ym_player, "peek_ym_player", lambda: player)
    monkeypatch.setattr(smtc, "get_sessions", lambda: pytest.fail("SMTC fallback"))
    paused = smtc.YMPause().run(smtc.YMPause.Params(player_id=player_id))
    assert paused.ok and paused.data["paused"]
    resumed = smtc.YMPlay().run(smtc.YMPlay.Params(player_id=player_id))
    assert resumed.ok and resumed.data["playing"]


@pytest.mark.parametrize("unconfirmed", [False, True])
def test_addressed_builtin_next_requires_capability_and_readback(player, monkeypatch, unconfirmed):
    from ayris.actions.media import smtc

    current = ym_player.YMTrack("a", "Первый", "Исполнитель")
    player._start_track(current)
    if unconfirmed:
        player._queue = [current]
    monkeypatch.setattr(ym_player, "peek_ym_player", lambda: player)
    monkeypatch.setattr(smtc, "get_sessions", lambda: pytest.fail("SMTC fallback"))
    player_id = f"builtin:ym:{player.get_status()['generation']}"
    with pytest.raises(ActionError):
        smtc.YMNext().run(smtc.YMNext.Params(player_id=player_id))


def test_builtin_generation_is_rechecked_under_lock_before_mutation(player):
    player._start_track(ym_player.YMTrack("a", "Первый", "Исполнитель"))
    generation = player.get_status()["generation"]
    player._start_track(ym_player.YMTrack("b", "Второй", "Исполнитель"))
    with pytest.raises(ActionError):
        player.pause(expected_generation=generation)
    assert player.is_playing and not player.is_paused


def test_cancelled_search_cannot_start_playback_after_network_returns(player, monkeypatch):
    cancelled = threading.Event()

    def search(query: str) -> SimpleNamespace:
        cancelled.set()
        return SimpleNamespace(tracks=SimpleNamespace(results=[track("late")]))

    monkeypatch.setattr(player._client, "search", search, raising=False)
    token = registry_module._ACTION_DEADLINE.set((None, threading.Event(), cancelled.is_set))
    try:
        with pytest.raises(ActionError, match="cancelled"):
            player.play_track("пример")
    finally:
        registry_module._ACTION_DEADLINE.reset(token)
    assert player._playback is None
    assert not player.is_playing and not player._pending


def test_like_rejection_from_the_api_is_a_failure(player, monkeypatch):
    player._start_track(ym_player.YMTrack("a", "Первый", "Исполнитель"))
    monkeypatch.setattr(player._client, "users_likes_tracks_add", lambda _id: False, raising=False)
    assert not player.like_current_track()


def test_client_requests_use_their_own_session_without_patching_the_sdk(monkeypatch):
    calls = []
    sdk_wrapper = ym_player.Request._request_wrapper
    session = SimpleNamespace(
        request=lambda *args, **kwargs: calls.append((args, kwargs))
        or SimpleNamespace(
            status_code=200,
            content=b'{"result": true}',
        )
    )
    monkeypatch.setattr(
        ym_player.requests, "request", lambda *_a, **_kw: pytest.fail("global request")
    )
    request = ym_player._PooledRequest(session)
    ym_player.Client("test-only", request=request)
    assert request.get("https://example.invalid/rotor", {"queue": "track-1"}) is True
    assert calls[0][0] == ("GET", "https://example.invalid/rotor")
    assert calls[0][1]["params"] == {"queue": "track-1"}
    assert calls[0][1]["timeout"] >= 15
    request.get("https://example.invalid/rotor", timeout=3.0)
    assert calls[1][1]["timeout"] == 3.0
    assert ym_player.Request._request_wrapper is sdk_wrapper


@pytest.mark.parametrize(
    "failure,expected",
    [
        (ym_player.requests.Timeout, ym_player.TimedOutError),
        (ym_player.requests.ConnectionError, ym_player.NetworkError),
    ],
)
def test_client_request_failures_keep_sdk_exception_types(failure, expected):
    def fail(*_args: object, **_kwargs: object) -> None:
        raise failure("test")

    request = ym_player._PooledRequest(SimpleNamespace(request=fail))
    with pytest.raises(expected):
        request.get("https://example.invalid/rotor")


@pytest.mark.parametrize("method,args", [("play_track", ("тест",)), ("play_playlist", ("тест",))])
def test_empty_search_response_releases_pending_playback(player, method, args):
    player._client.search = lambda _query: None
    with pytest.raises(RuntimeError, match="не (найден|нашла)"):
        getattr(player, method)(*args)
    assert not player._pending
    assert not player.is_playing


def test_empty_radio_response_releases_pending_playback(player, monkeypatch):
    monkeypatch.setattr(player, "_station_tracks", lambda _station, _cursor: None)
    with pytest.raises(RuntimeError, match="получить новые треки"):
        player.play_wave()
    assert not player._pending
    assert not player.is_playing


@pytest.mark.parametrize(
    "action,params,method",
    [
        ("YMSearch", {"query": "тест", "kind": "track"}, "play_track"),
        ("YMPlaylist", {"name": "тест"}, "play_playlist"),
        ("YMWave", {}, "play_wave"),
    ],
)
@pytest.mark.parametrize("failed", [False, True])
def test_cancelled_direct_playback_does_not_fall_back_to_a_browser(
    player, monkeypatch, action, params, method, failed
):
    from ayris.actions.media import yandex_music

    settings = SimpleNamespace(actions=SimpleNamespace(media=SimpleNamespace(token="test-only")))
    monkeypatch.setattr(yandex_music, "get_settings", lambda: settings)
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)

    def play(*_args: object, **_kwargs: object) -> None:
        if failed:
            raise ym_player.NetworkError("private signed stream URL")
        return None

    monkeypatch.setattr(player, method, play)
    monkeypatch.setattr(
        yandex_music,
        "start_from_search",
        lambda *_args: pytest.fail("unexpected browser fallback"),
    )
    monkeypatch.setattr(
        yandex_music,
        "open_music",
        lambda *_args, **_kwargs: pytest.fail("unexpected browser fallback"),
    )
    action_type = getattr(yandex_music, action)
    result = action_type().run(action_type.params_model()(**params))
    if failed:
        assert not result.ok
        assert result.message_ru == (
            "Не удалось запустить музыку во встроенном плеере. Попробуй ещё раз."
        )
    else:
        assert result.message_ru == "Воспроизведение отменено."


@pytest.mark.parametrize(
    "phrase",
    [
        "включи мою волна",
        "включи моя волну",
        "включи мою волну",
        "включи моя волна",
        "включи моей волны",
        "поставь моей волне",
        "запусти свою волна",
        "врубай своя волну",
        "сыграй мою волна",
        "мою волна включи",
        "моей волной",
        "Айрис, включи мне мою волна в Яндекс Музыке, пожалуйста!",
        "включи волну",
        "волна",
        "мое радио",
        "включи моё радио",
        "айрет включи мою волну",
        "айри, включи мою волну",
        "айрист включи моей волны",
    ],
)
def test_wave_request_tolerates_mixed_stt_endings(player, monkeypatch, phrase):
    calls = []
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    monkeypatch.setattr(player, "play_wave", lambda preset: calls.append(preset))
    monkeypatch.setattr(player, "play_track", lambda *_a, **_k: pytest.fail("song search"))
    assert ym_player.handle_music_command(phrase)[0]
    assert calls == [""]


@pytest.mark.parametrize(
    "phrase,query",
    [
        ("включи песню волна", "волна"),
        ("включи песню моя волна", "моя волна"),
        ("включи трек мою волна", "мою волна"),
        ("включи композицию волна", "волна"),
        ("включи dj smash волна", "dj smash волна"),
    ],
)
def test_explicit_song_titles_with_wave_keep_song_search(player, monkeypatch, phrase, query):
    from ayris.actions.system import app_index

    calls = []
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    monkeypatch.setattr(player, "play_wave", lambda *_a: pytest.fail("unexpected wave"))
    monkeypatch.setattr(player, "play_track", lambda query, **_kw: calls.append(query))
    monkeypatch.setattr(
        app_index,
        "get_app_index",
        lambda: SimpleNamespace(resolve=lambda _q: SimpleNamespace(installed=False)),
    )
    assert ym_player.handle_music_command(phrase)[0]
    assert calls == [query]


def test_wave_restart_continues_from_last_audible_track(player, monkeypatch):
    calls = []

    def station_tracks(station, cursor) -> SimpleNamespace:
        calls.append((station, cursor))
        return batch("a", "b", "c") if station == "user:onyourwave" else batch("rock")

    monkeypatch.setattr(player, "_station_tracks", station_tracks)
    assert player.play_wave().id == "a"
    write(player)
    assert player.play_wave().id == "b"
    write(player)
    assert player.play_wave("рок").id == "rock"
    write(player)
    assert player.play_wave().id == "c"
    assert calls == [
        ("user:onyourwave", ""),
        ("user:onyourwave", "a"),
        ("genre:allrock", ""),
        ("user:onyourwave", "b"),
    ]


def test_restart_of_player_keeps_wave_cursor_and_recent_ids(player, monkeypatch):
    monkeypatch.setattr(player, "_station_tracks", lambda *_a: batch("a", "b"))
    player.play_wave()
    player._current_track.direct_url = "https://example.invalid/private-signed-url"
    write(player)
    player.stop()
    stored = json.loads(player._history_path.read_text(encoding="utf-8"))
    assert stored == {"recent": ["a"], "stations": {"user:onyourwave": "a"}}

    restored = ym_player.YMPlayer(history_path=player._history_path)
    restored._client = player._client
    monkeypatch.setattr(restored, "_run_playback", lambda _run: None)
    calls = []
    monkeypatch.setattr(
        restored,
        "_station_tracks",
        lambda _station, cursor: calls.append(cursor) or batch("a", "b"),
    )
    try:
        assert restored.play_wave().id == "b"
        assert calls == ["a"]
        assert list(restored._recent) == ["a"]
    finally:
        restored.stop()
        restored._flush_feedback()


@pytest.mark.parametrize("content", ["not-json", "null", "[]", '{"recent": null, "stations": 1}'])
def test_broken_history_does_not_prevent_playback(tmp_path, content):
    history = tmp_path / "history.json"
    history.write_text(content, encoding="utf-8")
    player = ym_player.YMPlayer(history_path=history)
    assert not player._recent
    assert not player._station_cursors


def pcm_frame(samples):
    frame = ym_player.av.AudioFrame.from_ndarray(
        np.ascontiguousarray(np.vstack([samples, samples]), dtype=np.float32),
        format="fltp",
        layout="stereo",
    )
    frame.sample_rate = 44100
    return frame


def test_music_boost_limits_pcm_and_fades_volume_changes(player, monkeypatch):
    monkeypatch.setattr(ym_player, "get_ym_player", lambda: player)
    player._start_track(ym_player.YMTrack("a", "Трек", ""))
    audio = []
    output = SimpleNamespace(write=lambda data: audio.append(data.copy()))
    run = player._playback
    frame = pcm_frame(np.full(882, 0.001, dtype=np.float32))

    for phrase in ("громкость музыки 100", "громче"):
        assert ym_player.execute_music_command(phrase).outcome is ExecutionResult.OK
        assert player._write_audio(run, frame, output)

    assert audio[0][-1, 0] == pytest.approx(0.001)
    assert audio[1][0, 0] == pytest.approx(0.001, abs=0.00001)
    assert audio[1][-1, 0] == pytest.approx(0.001 * 10 ** (10 / 20))
    for _ in range(4):
        assert ym_player.execute_music_command("громче").outcome is ExecutionResult.OK
    assert player._write_audio(run, frame, output)
    assert audio[-1][-1, 0] == pytest.approx(0.001 * 10 ** (50 / 20))
    assert player._write_audio(run, pcm_frame(np.full(882, 0.95)), output)
    assert 0.95 < np.max(audio[-1]) < 1.0
    assert ym_player.execute_music_command("громкость музыки 50").outcome is ExecutionResult.OK
    assert player._write_audio(run, frame, output)
    assert audio[-1][-1, 0] == pytest.approx(0.0005)


def playback_backend(player, monkeypatch, decoders, *, output_failure=False, output_latency=None):
    """Real PyAV resampling, fake transport and speakers."""
    opened, closed, audio, logs = [], [], [], []
    sources = iter(decoders)

    def open_stream(url, **kwargs: object) -> SimpleNamespace:
        opened.append((url, kwargs))
        decode = next(sources)
        return SimpleNamespace(
            streams=SimpleNamespace(audio=[object()]),
            decode=lambda _stream: decode(),
            close=lambda: closed.append("container"),
        )

    def output_write(data) -> None:
        if output_failure:
            raise OSError(5, "must-not-log https://example.invalid/private-signed-url")
        audio.append(data.copy())

    monkeypatch.setattr(ym_player.av, "open", open_stream)
    monkeypatch.setattr(
        ym_player.sd,
        "OutputStream",
        lambda **_kw: SimpleNamespace(
            latency=output_latency,
            start=lambda: None,
            write=output_write,
            stop=lambda **_kwargs: None,
            abort=lambda **_kwargs: None,
            close=lambda **_kwargs: closed.append("output"),
        ),
    )
    player._client.tracks = lambda _ids: [track("a")]
    monkeypatch.setattr(
        player, "_resolve_direct_url", lambda _track: "https://example.invalid/fresh"
    )
    monkeypatch.setattr(
        player, "_on_track_finished", lambda _run: player._stop_playback("trackFinished")
    )
    monkeypatch.setattr(ym_player._log, "warning", lambda *args: logs.append(args))
    return opened, closed, audio, logs


def test_prefilled_pcm_keeps_playing_while_decoder_waits(player, monkeypatch):
    waiting_for_prefill = threading.Event()
    prefill = threading.Event()
    waiting_for_tail = threading.Event()
    finish = threading.Event()
    started = threading.Event()
    wrote_buffer = threading.Event()
    samples = np.linspace(-0.4, 0.4, 4 * 4410, dtype=np.float32)

    def decode() -> Iterator[ym_player.av.AudioFrame]:
        yield pcm_frame(samples[:4410])
        waiting_for_prefill.set()
        assert prefill.wait(2)
        yield pcm_frame(samples[4410:8820])
        yield pcm_frame(samples[8820:13230])
        waiting_for_tail.set()
        assert finish.wait(2)
        yield pcm_frame(samples[13230:])

    _opened, _closed, audio, _logs = playback_backend(player, monkeypatch, [decode])
    fake_output = ym_player.sd.OutputStream

    def output_stream(**options: object) -> SimpleNamespace:
        output = fake_output(**options)
        write_audio = output.write

        def write_block(data) -> None:
            write_audio(data)
            if len(audio) == 3:
                wrote_buffer.set()

        output.start = started.set
        output.write = write_block
        return output

    monkeypatch.setattr(ym_player.sd, "OutputStream", output_stream)
    player._start_track(ym_player.YMTrack("a", "A", "", direct_url="https://example.invalid/a"))
    with ThreadPoolExecutor() as executor:
        future = executor.submit(ym_player.YMPlayer._run_playback, player, player._playback)
        try:
            assert waiting_for_prefill.wait(2)
            assert not started.wait(0.1)
            prefill.set()
            assert waiting_for_tail.wait(2)
            assert wrote_buffer.wait(2)
            assert started.is_set() and len(audio) == 3
        finally:
            prefill.set()
            finish.set()
        future.result(timeout=2)
    np.testing.assert_array_equal(np.concatenate(audio)[:, 0], samples)


def test_render_reference_preserves_stereo_after_volume_and_resampling(player, monkeypatch):
    left = np.sin(np.arange(4800) * 0.17).astype(np.float32) * 0.4
    frame = ym_player.av.AudioFrame.from_ndarray(
        np.ascontiguousarray(np.vstack([left, -left])), format="fltp", layout="stereo"
    )
    frame.sample_rate = 48000
    _opened, _closed, audio, _logs = playback_backend(
        player, monkeypatch, [lambda: iter([frame])], output_latency=0.05
    )
    packets = []
    player.set_render_sink(packets.append)
    player.set_volume(0.37)
    player._start_track(ym_player.YMTrack("a", "A", "", direct_url="https://example.invalid/a"))
    ym_player.YMPlayer._run_playback(player, player._playback)
    rendered = [packet for packet in packets if packet.pcm]
    assert rendered and len(rendered) == len(audio)
    assert [packet.pcm for packet in rendered] == [data.tobytes() for data in audio]
    assert all(
        p.channels == 2 and p.sample_rate == 44100 and p.sample_format == "float32"
        for p in rendered
    )
    received = np.concatenate(audio)
    assert 4300 < len(received) <= 4410
    assert np.max(np.abs(received[:, 0])) == pytest.approx(0.4 * 0.37, abs=0.002)
    np.testing.assert_array_equal(received[:, 0], -received[:, 1])


def test_raw_output_uses_system_default_when_no_device_is_configured(player, monkeypatch):
    _opened, _closed, audio, _logs = playback_backend(
        player, monkeypatch, [lambda: iter([pcm_frame(np.zeros(4410))])]
    )
    device_specs = []

    def resolve(_backend, spec, *, direction, fallback, raw) -> SimpleNamespace:
        assert direction is ym_player.DeviceDirection.OUTPUT and not fallback and raw
        device_specs.append(spec)
        return SimpleNamespace(index=7, channels=2, default_sample_rate=48000)

    monkeypatch.setattr(ym_player, "resolve_device", resolve)
    monkeypatch.setattr(ym_player, "raw_settings", lambda _sd, _index: object())
    monkeypatch.setattr(
        ym_player,
        "WasapiRoute",
        lambda *_args, **_kwargs: SimpleNamespace(snapshot=lambda: None, close=lambda: None),
    )
    player.configure_output(None, raw=True)
    player._start_track(ym_player.YMTrack("a", "A", "", direct_url="https://example.invalid/a"))
    ym_player.YMPlayer._run_playback(player, player._playback)

    assert device_specs == [""]
    assert audio


def test_interrupted_stream_refreshes_url_and_resumes_without_repeating_pcm(player, monkeypatch):
    samples = np.linspace(-0.4, 0.4, 8820, dtype=np.float32)

    def interrupted() -> Iterator[ym_player.av.AudioFrame]:
        yield pcm_frame(samples[:4410])
        raise OSError(5, "must-not-log https://example.invalid/private-signed-url")

    def recovered() -> Iterator[ym_player.av.AudioFrame]:
        # Reopened decoder's frame boundaries differ from the first decoder.
        yield pcm_frame(samples[:2646])
        yield pcm_frame(samples[2646:6615])
        yield pcm_frame(samples[6615:])

    opened, closed, audio, logs = playback_backend(player, monkeypatch, [interrupted, recovered])
    player._start_track(
        ym_player.YMTrack(
            "a",
            "A",
            "",
            duration_s=0.2,
            direct_url="https://example.invalid/old",
            station_id="user:onyourwave",
            batch_id="batch-1",
        )
    )
    run = player._playback
    ym_player.YMPlayer._run_playback(player, run)
    assert [item[0] for item in opened] == [
        "https://example.invalid/old",
        "https://example.invalid/fresh",
    ]
    np.testing.assert_array_equal(np.concatenate(audio)[:, 0], samples)
    assert run.played_s == pytest.approx(0.2)
    assert list(player._recent) == ["a"]
    events = feedback(player)
    assert [event[1] for event in events] == ["trackStarted", "trackFinished"]
    assert events[-1][2]["total_played_seconds"] == pytest.approx(0.2)
    assert len(closed) == 4
    assert "decode" in str(logs) and "errno" in str(logs)
    assert "private-signed-url" not in str(logs)
    assert not player.get_status()["error"]


def test_output_failure_does_not_retry_http_or_report_a_pause(player, monkeypatch):
    opened, closed, audio, logs = playback_backend(
        player, monkeypatch, [lambda: iter([pcm_frame(np.zeros(4410))])], output_failure=True
    )
    player._start_track(ym_player.YMTrack("a", "A", "", direct_url="https://example.invalid/a"))
    ym_player.YMPlayer._run_playback(player, player._playback)
    status = player.get_status()
    assert not status["active"] and not status["paused"]
    assert "аудиоустройстве" in status["error"]
    assert len(opened) == 1 and len(closed) == 2 and not audio
    assert "output_write" in str(logs) and "private-signed-url" not in str(logs)


@pytest.mark.parametrize("finishes", [False, True])
def test_stream_recovery_budget_resets_after_new_audio_but_has_a_total_limit(
    player, monkeypatch, finishes
):
    # The observed FFmpeg ExitError can recur after playback has recovered.
    # Four separated interruptions must survive; endlessly failing streams stop.
    attempts = 5 if finishes else 9
    step = 6 * 44100
    samples = np.linspace(-0.4, 0.4, attempts * step, dtype=np.float32)

    def decoder(attempt) -> Callable[[], Iterator[ym_player.av.AudioFrame]]:
        def decode() -> Iterator[ym_player.av.AudioFrame]:
            for start in range(0, (attempt + 1) * step, 4410):
                yield pcm_frame(samples[start : start + 4410])
            if not finishes or attempt < attempts - 1:
                raise ym_player.av.error.ExitError(1414092869, "private-signed-url")

        return decode

    opened, closed, audio, logs = playback_backend(
        player, monkeypatch, [decoder(attempt) for attempt in range(attempts)]
    )
    player._start_track(
        ym_player.YMTrack(
            "a",
            "A",
            "",
            duration_s=attempts * 6,
            direct_url="https://example.invalid/a",
            station_id="user:onyourwave",
        )
    )
    run = player._playback
    ym_player.YMPlayer._run_playback(player, run)
    assert len(opened) == attempts and len(closed) == attempts * 2
    np.testing.assert_array_equal(np.concatenate(audio)[:, 0], samples)
    assert run.played_s == pytest.approx(attempts * 6)
    events = [kind for _, kind, _ in feedback(player)]
    assert events == ["trackStarted", "trackFinished" if finishes else "skip"]
    assert bool(player.get_status()["error"]) is not finishes
    assert not player.is_playing and not player.is_paused
    assert "ExitError" in str(logs) and "private-signed-url" not in str(logs)


def test_redecoding_old_audio_does_not_reset_failure_budget(player, monkeypatch):
    samples = np.zeros(6 * 44100, dtype=np.float32)

    def interrupted() -> Iterator[ym_player.av.AudioFrame]:
        yield pcm_frame(samples)
        raise ym_player.av.error.ExitError(1414092869, "private-signed-url")

    opened, _closed, audio, _logs = playback_backend(player, monkeypatch, [interrupted] * 3)
    player._start_track(
        ym_player.YMTrack("a", "A", "", duration_s=30, direct_url="https://example.invalid/a")
    )
    ym_player.YMPlayer._run_playback(player, player._playback)
    assert len(opened) == 3
    assert sum(len(block) for block in audio) == 6 * 44100
    assert player.get_status()["error"]


@pytest.mark.parametrize("recovers", [False, True])
def test_download_info_network_failure_is_retried_without_logging_urls(
    player, monkeypatch, recovers
):
    opened, _closed, audio, logs = playback_backend(
        player, monkeypatch, [lambda: iter([pcm_frame(np.zeros(4410))])]
    )
    requests = []
    status_checks = []

    def sdk_infos() -> None:
        raise ym_player.NetworkError("private-signed-url")

    def get(url: str, **_kwargs: object) -> SimpleNamespace:
        requests.append(url)
        if not recovers or len(requests) == 1:
            raise ym_player.requests.Timeout("private-signed-url")
        if len(requests) == 2:
            return SimpleNamespace(
                raise_for_status=lambda: status_checks.append("download-info"),
                json=lambda: {"result": [{"downloadInfoUrl": "https://example.invalid/info"}]},
            )
        return SimpleNamespace(
            raise_for_status=lambda: status_checks.append("xml"),
            text="<download-info><host>example.invalid</host><path>/a.mp3</path>"
            "<ts>1</ts><s>salt</s></download-info>",
        )

    player._client.tracks = lambda _ids: [SimpleNamespace(id="a", get_download_info=sdk_infos)]
    player._session = SimpleNamespace(get=get)
    monkeypatch.setattr(player, "_get_token", lambda: "test-token")
    monkeypatch.setattr(
        player, "_resolve_direct_url", ym_player.YMPlayer._resolve_direct_url.__get__(player)
    )
    monkeypatch.setattr(ym_player._log, "error", lambda *args: logs.append(args))
    player._start_track(ym_player.YMTrack("a", "A", "", duration_s=0.1))
    ym_player.YMPlayer._run_playback(player, player._playback)

    assert len(requests) == 3
    assert "private-signed-url" not in str(logs)
    assert "test-token" not in str(logs)
    assert "resolve" in str(logs)
    assert not player.is_playing
    if recovers:
        assert len(opened) == 1 and len(audio) == 1
        assert status_checks == ["download-info", "xml"]
        assert not player.get_status()["error"]
    else:
        assert not opened and not audio and not status_checks
        assert "восстановить поток" in player.get_status()["error"]


@pytest.mark.parametrize("silent_eof", [False, True])
def test_network_retries_are_bounded_and_incomplete_track_is_not_finished(
    player, monkeypatch, silent_eof
):
    def interrupted() -> Iterator[ym_player.av.AudioFrame]:
        yield pcm_frame(np.zeros(4410))
        if not silent_eof:
            raise OSError(5, "interrupted")

    opened, closed, audio, _logs = playback_backend(player, monkeypatch, [interrupted] * 3)
    player._start_track(
        ym_player.YMTrack(
            "a",
            "A",
            "",
            duration_s=30,
            direct_url="https://example.invalid/a",
            station_id="user:onyourwave",
        )
    )
    ym_player.YMPlayer._run_playback(player, player._playback)
    status = player.get_status()
    assert len(opened) == 3 and closed.count("container") == 3 and closed.count("output") == 1
    assert sum(len(block) for block in audio) == 4410
    assert not status["active"] and not status["paused"] and status["error"]
    assert player._current_track.direct_url == ""
    assert [kind for _, kind, _ in feedback(player)] == ["trackStarted", "skip"]


def test_stop_during_reconnect_cannot_restart_music(player, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def interrupted() -> Iterator[ym_player.av.AudioFrame]:
        yield pcm_frame(np.zeros(4410))
        raise OSError(5, "interrupted")

    opened, _closed, audio, _logs = playback_backend(player, monkeypatch, [interrupted])

    def slow_resolve(_track) -> str:
        entered.set()
        assert release.wait(2)
        return "https://example.invalid/fresh"

    monkeypatch.setattr(player, "_resolve_direct_url", slow_resolve)
    player._start_track(ym_player.YMTrack("a", "A", "", direct_url="https://example.invalid/a"))
    run = player._playback
    with ThreadPoolExecutor() as executor:
        future = executor.submit(ym_player.YMPlayer._run_playback, player, run)
        try:
            assert entered.wait(2)
            player.stop()
        finally:
            release.set()
        future.result(timeout=2)
    assert len(opened) == 1 and len(audio) == 1
    assert not player.is_playing


def test_pause_during_reconnect_waits_for_resume_before_any_new_pcm(player, monkeypatch):
    entered, release, ready = threading.Event(), threading.Event(), threading.Event()
    samples = np.linspace(-0.4, 0.4, 8820, dtype=np.float32)

    def interrupted() -> Iterator[ym_player.av.AudioFrame]:
        yield pcm_frame(samples[:4410])
        raise OSError(5, "interrupted")

    opened, _closed, audio, _logs = playback_backend(
        player, monkeypatch, [interrupted, lambda: iter([pcm_frame(samples)])]
    )

    def slow_resolve(_track) -> str:
        entered.set()
        assert release.wait(2)
        return "https://example.invalid/fresh"

    original_write = player._write_audio

    def observed_write(run, frame, output, *, skip_samples=0) -> bool:
        if run.pause.is_set():
            ready.set()
        return original_write(run, frame, output, skip_samples=skip_samples)

    monkeypatch.setattr(player, "_resolve_direct_url", slow_resolve)
    monkeypatch.setattr(player, "_write_audio", observed_write)
    player._start_track(
        ym_player.YMTrack("a", "A", "", duration_s=0.2, direct_url="https://example.invalid/a")
    )
    run = player._playback
    with ThreadPoolExecutor() as executor:
        future = executor.submit(ym_player.YMPlayer._run_playback, player, run)
        try:
            assert entered.wait(2)
            player.pause()
            release.set()
            assert ready.wait(2)
            assert player.is_paused and not future.done()
            assert sum(len(block) for block in audio) == 4410
            player.resume()
            future.result(timeout=2)
        finally:
            release.set()
            player.stop()
    assert len(opened) == 2
    np.testing.assert_array_equal(np.concatenate(audio)[:, 0], samples)


def test_wave_restart_waits_for_inflight_write_before_using_saved_cursor(player, monkeypatch):
    entered, release, switching = threading.Event(), threading.Event(), threading.Event()
    cursors = []
    monkeypatch.setattr(
        player,
        "_station_tracks",
        lambda _station, cursor: cursors.append(cursor) or batch("a", "b"),
    )
    assert player.play_wave().id == "a"
    previous = player._playback

    def blocked_write(_data) -> None:
        entered.set()
        assert release.wait(2)

    monkeypatch.setattr(player, "_notify", lambda: switching.set() if player._pending else None)
    with ThreadPoolExecutor() as executor:
        writing = executor.submit(write, player, previous, SimpleNamespace(write=blocked_write))
        try:
            assert entered.wait(2)
            restarting = executor.submit(player.play_wave)
            assert switching.wait(2)
            assert not restarting.done()
            release.set()
            assert not writing.result(timeout=2)
            assert restarting.result(timeout=2).id == "b"
        finally:
            release.set()
    assert cursors == ["", "a"]
    assert player._radio_cursor == "a"
    stored = json.loads(player._history_path.read_text(encoding="utf-8"))
    assert stored == {"recent": ["a"], "stations": {"user:onyourwave": "a"}}


def test_raw_output_falls_back_to_shared_mode_when_bluetooth_rejects_raw(player, monkeypatch):
    _opened, _closed, audio, _logs = playback_backend(
        player, monkeypatch, [lambda: iter([pcm_frame(np.zeros(4410))])]
    )
    original_output_stream = ym_player.sd.OutputStream
    open_calls: list[dict[str, object]] = []
    route_calls: list[object] = []

    def bluetooth_output_stream(*args: object, **kwargs: object) -> object:
        open_calls.append(dict(kwargs))
        if "extra_settings" in kwargs:
            raise RuntimeError("AUDCLNT_E_RAW_MODE_UNSUPPORTED")
        return original_output_stream(*args, **kwargs)

    monkeypatch.setattr(ym_player.sd, "OutputStream", bluetooth_output_stream)
    monkeypatch.setattr(
        ym_player,
        "resolve_device",
        lambda *_a, **_kw: SimpleNamespace(index=9, channels=2, default_sample_rate=48000),
    )
    monkeypatch.setattr(ym_player, "raw_settings", lambda _sd, _index: object())
    monkeypatch.setattr(
        ym_player,
        "WasapiRoute",
        lambda *args, **kwargs: route_calls.append((args, kwargs)) or SimpleNamespace(),
    )
    player.configure_output("output:windows wasapi:наушники (btsp4)", raw=True)
    player._start_track(ym_player.YMTrack("a", "A", "", direct_url="https://example.invalid/a"))
    ym_player.YMPlayer._run_playback(player, player._playback)

    assert len(open_calls) == 2
    assert "extra_settings" in open_calls[0]
    assert "extra_settings" not in open_calls[1]
    assert open_calls[1]["device"] == 9
    assert not route_calls
    assert audio
    assert not player.get_status()["error"]
    with player._suspend_for_rescan() as paused:
        assert paused is True
