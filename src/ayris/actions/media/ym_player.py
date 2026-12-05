"""Direct Yandex Music streaming player using Yandex Music API, PyAV, and SoundDevice.

Bypasses the Electron desktop application and CDP entirely. Plays directly via
official API, streams high-quality MP3 audio via PyAV decoding, and routes to
the default audio endpoint via SoundDevice. Supports personal «Моя волна»,
genre stations, artist radio, exact track search, and real-time status updates
for the Obsidian UI media widget.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from pathlib import Path
from typing import Any, ClassVar, Final
from xml.etree import ElementTree

import av
import numpy as np
import requests
import sounddevice as sd
from yandex_music import Client, StationTracksResult, Track
from yandex_music.exceptions import BadRequestError, NetworkError, NotFoundError, TimedOutError
from yandex_music.utils.request import Request
from yandex_music.utils.schema_mismatch import set_current_endpoint

from ayris.audio.aec_route import raw_settings
from ayris.audio.devices import DeviceDirection, SoundDeviceBackend, resolve_device
from ayris.audio.music_commands import (
    LIKE,
    MUSIC_PHRASES,
    NEXT,
    PAUSE,
    PREV,
    RESUME,
    normalize_shortcut,
)
from ayris.audio.render_reference import RenderPacket, RenderSink, RenderTap, silent_source
from ayris.audio.wasapi_route import WasapiRoute
from ayris.core.config import get_settings
from ayris.core.models import ExecutionResult
from ayris.core.paths import get_paths
from ayris.nlu.normalize import DEFAULT_ADDRESS_FORMS
from ayris.utils.logger import get_logger

_log = get_logger(__name__)

_FEEDBACK_ATTEMPTS: Final = 2
_FEEDBACK_TIMEOUT_S: Final = 3.0
_STREAM_FAILURE_LIMIT: Final = 3
_STREAM_RECONNECT_LIMIT: Final = 8
_STREAM_RECOVERED_SEC: Final = 5.0


class _OutputChangedError(Exception):
    """Переподключить текущий трек при смене устройства без нового play/feedback."""


#: Mapping of spoken Russian genres to Yandex Music rotor station tags
GENRE_STATIONS: Final[dict[str, str]] = {
    "альтернатива": "genre:alternative",
    "альтернативу": "genre:alternative",
    "альтернативный": "genre:alternative",
    "альтернативный рок": "genre:alternative",
    "рок": "genre:allrock",
    "русский рок": "genre:rusrock",
    "рус рок": "genre:rusrock",
    "поп": "genre:pop",
    "попса": "genre:pop",
    "попсу": "genre:pop",
    "русский поп": "genre:ruspop",
    "рус поп": "genre:ruspop",
    "рэп": "genre:rusrap",
    "хип хоп": "genre:foreignrap",
    "хип-хоп": "genre:foreignrap",
    "русский рэп": "genre:rusrap",
    "метал": "genre:metal",
    "металл": "genre:metal",
    "тяжелый рок": "genre:hardrock",
    "хард рок": "genre:hardrock",
    "джаз": "genre:tradjazz",
    "электроника": "genre:techno",
    "электронику": "genre:techno",
    "электронная": "genre:techno",
    "электронную": "genre:techno",
    "панк": "genre:postpunk",
    "постпанк": "genre:postpunk",
    "пост панк": "genre:postpunk",
    "инди": "genre:local-indie",
    "фолк": "genre:rusfolk",
    "танцевальная": "genre:dance",
    "танцевальную": "genre:dance",
    "клубная": "genre:dance",
    "клубную": "genre:dance",
    "релакс": "genre:meditation",
    "медитация": "genre:meditation",
    "медитацию": "genre:meditation",
    "спокойная": "genre:meditation",
    "спокойную": "genre:meditation",
    "фон": "genre:meditation",
    "эмбиент": "genre:meditation",
    "фонк": "genre:phonkgenre",
    "хаус": "genre:house",
    "техно": "genre:techno",
    "классика": "genre:classical",
    "классику": "genre:classical",
    "классическая": "genre:classical",
    "классическая музыка": "genre:classical",
    "блюз": "genre:blues",
}

#: Varied conversational responses when user asks to play a specific music genre
_GENRE_REPLIES: Final[tuple[str, ...]] = (
    "Поняла, включаю {genre}.",
    "Хорошо, включаю {genre}.",
    "Договорились, ставлю {genre}.",
    "Без проблем, запускаю {genre}.",
    "Принято, включаю {genre}.",
)

#: Varied conversational responses when user asks to play «Моя волна»
_WAVE_REPLIES: Final[tuple[str, ...]] = (
    "Включаю.",
    "Включаю Мою волну.",
    "Хорошо, запускаю Мою волну.",
    "Без проблем, ставлю Мою волну.",
    "Поняла, запускаю Мою волну.",
)

_WAVE_COMMAND: Final = re.compile(
    r"(?:(?:включи|включай|вруби|врубай|поставь|запусти|сыграй)\s+)?"
    r"(?:(?:(?:мо(?:я|ю|ей)|сво(?:я|ю|ей))\s+)?волн(?:а|у|ы|е|ой)|(?:мое\s+)?радио)"
    r"(?:\s+(?:включи|включай|вруби|врубай|поставь|запусти|сыграй))?"
)


@dataclass
class YMTrack:
    """Track information for playback and UI widgets."""

    id: str
    title: str
    artist: str
    album: str = ""
    duration_s: float = 0.0
    cover_url: str = ""
    direct_url: str = ""
    station_id: str = ""
    batch_id: str = ""

    @property
    def label(self) -> str:
        return f"{self.artist} — {self.title}" if self.artist else self.title


@dataclass
class _Playback:
    track: YMTrack
    generation: int
    stop: threading.Event = field(default_factory=threading.Event)
    pause: threading.Event = field(default_factory=threading.Event)
    played_s: float = 0.0
    started: bool = False
    terminal_sent: bool = False
    writing: bool = False
    finish_reason: str = ""
    write_finished: threading.Event = field(default_factory=threading.Event)
    stage: str = "resolve"
    underruns: int = 0
    last_slow_read_log: float = 0.0
    tap: RenderTap | None = None
    sample_rate: int = 44100
    output_channels: int = 2
    output_revision: int = 0

    def __post_init__(self) -> None:
        self.write_finished.set()


class _PooledRequest(Request):
    """Keep connections local to this client, without patching the SDK globally."""

    def __init__(self, session: requests.Session) -> None:
        super().__init__(timeout=15.0)
        self._session = session

    def _request_wrapper(self, *args: Any, **kwargs: Any) -> bytes:
        set_current_endpoint(*args[:2])
        kwargs = self._prepare_kwargs(kwargs)
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = 15.0
        try:
            response = self._session.request(*args, **kwargs)
        except requests.Timeout as exc:
            raise TimedOutError from exc
        except requests.RequestException as exc:
            raise NetworkError(exc) from exc
        if not HTTPStatus.OK <= response.status_code < HTTPStatus.MULTIPLE_CHOICES:
            self._handle_error_response(response.status_code, response.content)
        return response.content


class YMPlayer:
    """Thread-safe background audio player for Yandex Music."""

    _instance: ClassVar[YMPlayer | None] = None
    _instance_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, *, history_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._notify_lock = threading.RLock()
        self._audio_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._feedback_lock = threading.Lock()
        self._client: Client | None = None
        self._session: requests.Session | None = None
        self._current_track: YMTrack | None = None
        self._is_playing: bool = False
        self._is_paused: bool = False
        self._position_s: float = 0.0
        self._volume: float = 1.0
        self._queue: list[YMTrack] = []
        self._history: list[YMTrack] = []
        self._station_id: str | None = None

        self._playback_thread: threading.Thread | None = None
        self._playback: _Playback | None = None
        self._generation = 0
        self._pending = False
        self._radio_cursor = ""
        self._recent: deque[str] = deque(maxlen=100)
        self._station_cursors: dict[str, str] = {}
        self._history_path = history_path or get_paths().cache_dir / "music_history.json"
        self._load_history()
        self._playback_error = ""
        self._feedback_jobs: deque[tuple[Future[bool], str, dict[str, Any]]] = deque()
        self._feedback_results: deque[Future[bool]] = deque()
        self._feedback_worker: threading.Thread | None = None

        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self._reference_sink: RenderSink | None = None
        self._reference_failed = False
        self._render_tap: RenderTap | None = None
        self._output_device: str | None = None
        self._raw_output = False
        self._output_revision = 0

    def configure_output(self, device: str | None, *, raw: bool = False) -> None:
        """Применить выбранный TTS-выход и RAW на границе следующего write.

        GUI не открывает устройство и не ждёт сетевой декодер. Переподключение
        сохраняет текущий трек, паузу и позицию в секундах.
        """
        with self._lock:
            if (device, raw) != (self._output_device, self._raw_output):
                self._output_device, self._raw_output = device, raw
                self._output_revision += 1

    def set_render_sink(self, sink: RenderSink | None) -> None:
        """Подключить bounded consumer без сетевой работы и открытия устройства."""
        with self._lock:
            self._reference_sink = sink
            if self._render_tap is not None:
                self._render_tap.set_sink(self._render)
            else:
                silent_source("ym", self._render)

    def _render(self, packet: RenderPacket) -> None:
        if self._reference_failed:
            packet = replace(packet, pcm=b"", duration=0.0, reason="output_error")
        sink = self._reference_sink
        if sink is not None:
            sink(packet)

    def _load_history(self) -> None:
        """Remember listened IDs, never tokens or expiring download links."""
        try:
            data = json.loads(self._history_path.read_text(encoding="utf-8"))
            recent = data.get("recent", [])
            cursors = data.get("stations", {})
            if isinstance(recent, list):
                self._recent.extend(item for item in recent[-100:] if isinstance(item, str))
            if isinstance(cursors, dict):
                self._station_cursors = {
                    station: cursor
                    for station, cursor in list(cursors.items())[-100:]
                    if isinstance(station, str) and isinstance(cursor, str)
                }
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:
            _log.warning("Не удалось прочитать историю музыки: %s", type(exc).__name__)

    def _save_history_locked(self) -> None:
        # Once per first audible frame, not once per decoded audio block.
        temporary = self._history_path.with_suffix(".tmp")
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(
                json.dumps({"recent": list(self._recent), "stations": self._station_cursors}),
                encoding="utf-8",
            )
            temporary.replace(self._history_path)
        except OSError as exc:
            _log.warning("Не удалось сохранить историю музыки: %s", type(exc).__name__)
            with suppress(OSError):
                temporary.unlink(missing_ok=True)

    @classmethod
    def instance(cls) -> YMPlayer:
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def add_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register a callback for media state updates."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def _notify(self) -> None:
        """Notify all listeners with current status dictionary."""
        # Snapshot and delivery share a lock, so a delayed playing notification
        # cannot arrive after stop and re-arm the microphone's music detector.
        with self._notify_lock:
            status = self.get_status()
            with self._lock:
                listeners = list(self._listeners)
            for cb in listeners:
                try:
                    cb(status)
                except Exception as e:
                    _log.debug("YMPlayer listener error: %s", e)

    def remove_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _get_token(self) -> str:
        token = ""
        with suppress(Exception):
            token = get_settings().actions.media.token
        if not token:
            token = os.environ.get("YANDEX_MUSIC_TOKEN", "")
        if not token:
            from ayris.core.errors import SecretsError
            from ayris.core.secrets import get_secrets

            with suppress(SecretsError):
                token = get_secrets().get("yandex_music") or ""
        return token.strip()

    def _init_client(self) -> Client:
        with self._client_lock:
            return self._create_client()

    def _create_client(self) -> Client:
        if self._client is not None:
            return self._client

        token = self._get_token()
        if not token:
            raise RuntimeError("OAuth-токен Яндекс Музыки не настроен.")

        # Set up fast pooled requests session
        session = requests.Session()
        session.trust_env = False
        self._session = session

        try:
            client = Client(token, request=_PooledRequest(session)).init()
            self._client = client
            _log.info("YMPlayer connected to Yandex Music API")
            return client
        except Exception as e:
            _log.error("Failed to initialize Yandex Music client: %s", e)
            raise

    def _resolve_direct_url(self, track: Track) -> str:
        """Resolve high-quality direct MP3 download stream URL for track."""
        try:
            infos = [i for i in track.get_download_info() if i.codec == "mp3"]
            if not infos:
                infos = track.get_download_info()
            infos.sort(key=lambda x: getattr(x, "bitrate_in_kbps", 0), reverse=True)
            info = infos[0]

            # Fast direct link via yandex-music
            direct_url = info.get_direct_link(timeout=20)
            if direct_url:
                return direct_url
        except Exception as e:
            _log.warning("get_direct_link failed (%s), trying manual XML parsing", type(e).__name__)

        # Fallback to direct XML resolution
        try:
            s = self._session or requests.Session()
            url = f"https://api.music.yandex.net/tracks/{track.id}/download-info"
            r = s.get(url, headers={"Authorization": f"OAuth {self._get_token()}"}, timeout=15)
            r.raise_for_status()
            xml_url = r.json()["result"][0]["downloadInfoUrl"]
            rx = s.get(xml_url, timeout=15)
            rx.raise_for_status()
            root = ElementTree.fromstring(rx.text)
            host = root.findtext("host", "")
            path = root.findtext("path", "")
            ts = root.findtext("ts", "")
            salt = root.findtext("s", "")
            if not all((host, path, ts, salt)):
                raise ValueError("Неполный ответ download-info")
            sign = hashlib.md5(
                ("XGRlBW9FXlekgbPrr - 2Xgg" + path[1:] + salt).encode("utf-8")
            ).hexdigest()
            return f"https://{host}/get-mp3/{sign}/{ts}{path}"
        except Exception as e:
            _log.error("Manual direct link resolution failed: %s", type(e).__name__)
            message = f"Не удалось получить поток для трека {track.id}."
            if isinstance(e, OSError | NetworkError | TimedOutError):
                # Preserve a retryable transport failure without displaying signed URLs.
                raise NetworkError(message) from e
            raise RuntimeError(message) from e

    def _make_ym_track(self, track: Track) -> YMTrack:
        artist_name = ", ".join(a.name for a in track.artists if a.name) if track.artists else ""
        album_title = (track.albums[0].title or "") if track.albums else ""
        dur = float(track.duration_ms or 0) / 1000.0 if track.duration_ms else 0.0
        cover = track.get_cover_url(size="200x200") if hasattr(track, "get_cover_url") else ""
        return YMTrack(
            id=str(track.id),
            title=track.title or "Без названия",
            artist=artist_name,
            album=album_title,
            duration_s=dur,
            cover_url=cover or "",
        )

    # ----------------------------------------------------------------------
    # Playback Control
    # ----------------------------------------------------------------------

    def _feedback(self, station: str, kind: str, **params: Any) -> None:
        """Send rotor events in order without blocking the audio callback."""
        if not station:
            return
        future: Future[bool] = Future()
        params.setdefault("timestamp", int(time.time() * 1000))
        with self._feedback_lock:
            self._feedback_jobs.append((future, station, {"type_": kind, **params}))
            # Completed successes need no barrier. Retain every failure until
            # a caller observes it; a later success must not hide lost history.
            while self._feedback_results and self._feedback_results[0].done():
                if not self._feedback_results[0].result():
                    break
                self._feedback_results.popleft()
            self._feedback_results.append(future)
            if self._feedback_worker is None:
                self._feedback_worker = threading.Thread(
                    target=self._send_feedback, name="YMPlayer-Feedback", daemon=True
                )
                self._feedback_worker.start()

    def _send_feedback(self) -> None:
        while True:
            with self._feedback_lock:
                if not self._feedback_jobs:
                    self._feedback_worker = None
                    return
                future, station, params = self._feedback_jobs.popleft()
            delivered = False
            for attempt in range(1, _FEEDBACK_ATTEMPTS + 1):
                try:
                    # Repeat the same event, including its original timestamp,
                    # before sending the next event in the listening history.
                    delivered = bool(
                        self._init_client().rotor_station_feedback(
                            station, timeout=_FEEDBACK_TIMEOUT_S, **params
                        )
                    )
                    if not delivered:
                        _log.warning("Rotor rejected feedback %s", params["type_"])
                    break
                except Exception as exc:
                    retry = (
                        isinstance(exc, NetworkError)
                        and not isinstance(exc, BadRequestError | NotFoundError)
                        and attempt < _FEEDBACK_ATTEMPTS
                    )
                    _log.warning(
                        "Rotor feedback %s failed: %s (attempt=%d/%d, retry=%s)",
                        params["type_"],
                        type(exc).__name__,
                        attempt,
                        _FEEDBACK_ATTEMPTS,
                        retry,
                    )
                    if not retry:
                        break
                    time.sleep(0.2)
            future.set_result(delivered)

    def _flush_feedback(self) -> None:
        with self._feedback_lock:
            pending = tuple(self._feedback_results)
        deadline = time.monotonic() + 16.0
        failed = False
        for future in pending:
            try:
                failed = not future.result(timeout=max(0.0, deadline - time.monotonic())) or failed
            except TimeoutError as exc:
                raise RuntimeError("Яндекс Музыка не подтвердила историю прослушивания.") from exc
        with self._feedback_lock:
            self._feedback_results = deque(f for f in self._feedback_results if f not in pending)
        if failed:
            raise RuntimeError("Яндекс Музыка не приняла историю прослушивания.")

    def _finish_feedback_locked(self, run: _Playback, reason: str) -> None:
        run.finish_reason = run.finish_reason or reason
        if run.started and not run.terminal_sent and not run.writing:
            run.terminal_sent = True
            self._feedback(
                run.track.station_id,
                run.finish_reason,
                batch_id=run.track.batch_id or None,
                track_id=run.track.id,
                total_played_seconds=run.played_s,
            )

    def _stop_playback(self, reason: str = "skip") -> None:
        with self._lock:
            if self._playback is not None:
                self._playback.stop.set()
                self._playback.pause.clear()
                self._finish_feedback_locked(self._playback, reason)
            self._generation += 1
            self._pending = False
            self._playback = None
            self._is_playing = False
            self._is_paused = False

    def _begin_source(self, station: str | None = None) -> int:
        """Reserve a cancellable request; network work never holds the state lock."""
        with self._lock:
            previous = self._playback
            self._stop_playback()
            self._station_id = station
            self._radio_cursor = self._station_cursors.get(station or "", "")
            self._playback_error = ""
            self._queue.clear()
            self._history.clear()
            self._current_track = None
            self._position_s = 0.0
            self._pending = True
            self._is_playing = True
            generation = self._generation
        self._notify()
        if station and previous is not None and not previous.write_finished.wait(2.0):
            self._finish_pending(generation)
            raise RuntimeError("Аудиопоток не завершил запись.")
        return generation

    def _finish_pending(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation:
                return
            self._pending = False
            self._is_playing = False
            self._is_paused = False
        self._notify()

    def _station_tracks(self, station: str, cursor: str) -> StationTracksResult | None:
        client = self._init_client()
        # yandex-music's rotor_station_tracks replaces settings2 when queue is
        # supplied. Keep both documented parameters on every continuation.
        params = {"settings2": "True"}
        if cursor:
            params["queue"] = cursor
        result = client._request.get(f"{client.base_url}/rotor/station/{station}/tracks", params)
        return StationTracksResult.de_json(result, client)

    def _radio_tracks(self, station: str, cursor: str = "") -> list[YMTrack]:
        self._flush_feedback()
        with self._lock:
            excluded = set(self._recent) | {track.id for track in self._queue}
            if self._current_track is not None:
                excluded.add(self._current_track.id)
        for _ in range(3):
            wave = self._station_tracks(station, cursor)
            if not wave or not wave.sequence:
                return []
            result: list[YMTrack] = []
            batch = str(wave.batch_id or "")
            for item in wave.sequence:
                track = item.track
                if track is None:
                    continue
                track_id = str(track.id)
                if track_id in excluded or getattr(track, "available", True) is False:
                    continue
                excluded.add(track_id)
                converted = self._make_ym_track(track)
                converted.station_id = station
                converted.batch_id = batch
                result.append(converted)
            if result:
                return result
        return []

    @staticmethod
    def _station(preset: str) -> str:
        preset = normalize_shortcut(preset) if ":" not in preset else preset.strip().lower()
        if not preset:
            return "user:onyourwave"
        if re.fullmatch(r"(?:artist|genre|user):[\w:-]+", preset):
            return preset
        station = GENRE_STATIONS.get(preset)
        if station is None:
            raise ValueError(f"Неизвестная музыкальная станция: {preset}")
        return station

    def play_track(self, query: str, kind: str = "track") -> YMTrack | None:
        """Search exactly what was requested; a song title may contain «волна»."""
        generation = self._begin_source()
        try:
            client = self._init_client()
            query = query.strip()
            search = client.search(query)
            if search is None:
                raise RuntimeError(f"Яндекс Музыка ничего не нашла по запросу «{query}».")
            if kind == "artist" and search.artists and search.artists.results:
                station = f"artist:{search.artists.results[0].id}"
                with self._lock:
                    if generation != self._generation:
                        return None
                    self._station_id = station
                self._feedback(station, "radioStarted", from_="desktop")
                tracks = self._radio_tracks(station)
                if not tracks:
                    raise RuntimeError("Не удалось получить треки исполнителя.")
                return self._commit_tracks(generation, tracks)
            if not search.tracks or not search.tracks.results:
                raise RuntimeError(f"Яндекс Музыка ничего не нашла по запросу «{query}».")
            tracks = [self._make_ym_track(track) for track in search.tracks.results[:10]]
            return self._commit_tracks(generation, tracks)
        except Exception:
            self._finish_pending(generation)
            raise

    def play_wave(self, preset: str = "") -> YMTrack | None:
        station = self._station(preset)
        generation = self._begin_source(station)
        try:
            self._init_client()
            with self._lock:
                if generation != self._generation:
                    return None
                cursor = self._station_cursors.get(station, "")
                self._radio_cursor = cursor
            self._feedback(station, "radioStarted", from_="desktop")
            tracks = self._radio_tracks(station, cursor)
            if not tracks:
                raise RuntimeError("Не удалось получить новые треки радиостанции.")
            return self._commit_tracks(generation, tracks)
        except Exception:
            self._finish_pending(generation)
            raise

    def play_playlist(self, name: str) -> YMTrack | None:
        generation = self._begin_source()
        try:
            client = self._init_client()
            search = client.search(name)
            if search is None:
                raise RuntimeError(f"Плейлист «{name}» не найден.")
            if not search.playlists or not search.playlists.results:
                if not search.tracks or not search.tracks.results:
                    raise RuntimeError(f"Плейлист «{name}» не найден.")
                return self._commit_tracks(
                    generation, [self._make_ym_track(search.tracks.results[0])]
                )
            playlist = search.playlists.results[0]
            if playlist.kind is None or playlist.owner is None:
                raise RuntimeError(f"Не удалось получить плейлист «{name}».")
            full = client.users_playlists(playlist.kind, playlist.owner.uid)
            if isinstance(full, list):
                full = full[0] if full else None
            if full is None or not full.tracks:
                raise RuntimeError(f"Плейлист «{name}» пуст.")
            tracks = [self._make_ym_track(full.tracks[0].fetch_track())]
            for item in full.tracks[1:30]:
                try:
                    tracks.append(self._make_ym_track(item.fetch_track()))
                except Exception:
                    continue
            return self._commit_tracks(generation, tracks)
        except Exception:
            self._finish_pending(generation)
            raise

    def _commit_tracks(self, generation: int, tracks: list[YMTrack]) -> YMTrack | None:
        with self._lock:
            if generation != self._generation or not self._pending:
                return None
            self._queue.extend(tracks[1:])
            thread = self._install_track_locked(tracks[0])
        self._notify()
        thread.start()
        return tracks[0]

    def _install_track_locked(self, track: YMTrack) -> threading.Thread:
        run = _Playback(track, self._generation)
        if self._is_paused:
            run.pause.set()
        self._pending = False
        self._playback = run
        self._current_track = track
        self._is_playing = True
        self._playback_error = ""
        self._position_s = 0.0
        thread = threading.Thread(
            target=self._run_playback, args=(run,), name="YMPlayer-Worker", daemon=True
        )
        self._playback_thread = thread
        return thread

    def _start_track(self, track: YMTrack) -> None:
        """Each playback owns its cancellation token, including after a slow decode."""
        with self._lock:
            self._stop_playback()
            thread = self._install_track_locked(track)
        self._notify()
        thread.start()

    def _is_current(self, run: _Playback) -> bool:
        with self._lock:
            return self._playback is run and not run.stop.is_set()

    def _write_audio(
        self, run: _Playback, frame: Any, output: Any, *, skip_samples: int = 0
    ) -> bool:
        while run.pause.is_set():
            if run.output_revision != self._output_revision:
                raise _OutputChangedError
            if run.tap is not None:
                run.tap.idle()
            if run.stop.wait(0.025):
                return False
        if not self._is_current(run):
            return False
        if run.output_revision != self._output_revision:
            raise _OutputChangedError
        samples = frame.to_ndarray()
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        if run.output_channels == 1:
            samples = samples.mean(axis=0, keepdims=True)
        elif samples.shape[0] == 1:
            samples = np.repeat(samples, 2, axis=0)
        samples = samples[:, skip_samples:]
        if not samples.shape[1]:
            return self._is_current(run)
        with self._lock:
            volume = self._volume
        data = np.ascontiguousarray(samples.T * volume, dtype=np.float32)
        with self._lock:
            if self._playback is not run or run.stop.is_set():
                return False
            run.writing = True
            run.write_finished.clear()
        written = False
        try:
            run.stage = "output_write"
            ticket = run.tap.begin() if run.tap is not None else None
            underflowed = output.write(data)
            written = True
            if run.tap is not None and ticket is not None:
                run.tap.commit(ticket, data.tobytes(), output, underflow=bool(underflowed))
            if underflowed:
                run.underruns += 1
                if run.underruns == 1 or run.underruns % 50 == 0:
                    _log.warning(
                        "Буфер музыки опустел: трек=%s, позиция=%.2f, случаев=%d",
                        run.track.label,
                        run.played_s,
                        run.underruns,
                    )
        finally:
            with self._lock:
                if written:
                    run.played_s += len(data) / run.sample_rate
                    if not run.started:
                        run.started = True
                        self._recent.append(run.track.id)
                        if run.track.station_id:
                            self._station_cursors[run.track.station_id] = run.track.id
                            if len(self._station_cursors) > 100:
                                del self._station_cursors[next(iter(self._station_cursors))]
                        self._save_history_locked()
                        self._feedback(
                            run.track.station_id,
                            "trackStarted",
                            track_id=run.track.id,
                            batch_id=run.track.batch_id or None,
                        )
                    if self._playback is run:
                        self._position_s = run.played_s
                        if run.track.station_id:
                            self._radio_cursor = run.track.id
                run.writing = False
                if run.finish_reason:
                    self._finish_feedback_locked(run, run.finish_reason)
                run.write_finished.set()
        return self._is_current(run)

    def _stream_audio(self, run: _Playback) -> bool:
        track = run.track
        container = None
        output = None
        route = None
        completed = False
        owns_output = False
        # Keep the same run on reconnect. Decoding and discarding its already
        # written samples restores position without another Started/skip pair.
        skip_samples = 0
        try:
            if not self._is_current(run):
                return False
            run.stage = "resolve"
            resolve_started = time.monotonic()
            if not track.direct_url:
                tracks = self._init_client().tracks([track.id])
                if not tracks:
                    raise RuntimeError("Трек недоступен")
                track.direct_url = self._resolve_direct_url(tracks[0])
            if not self._is_current(run):
                return False
            run.stage = "open_stream"
            open_started = time.monotonic()
            container = av.open(
                track.direct_url,
                timeout=(15.0, 15.0),
                options={
                    "reconnect": "1",
                    "reconnect_streamed": "1",
                    "reconnect_on_network_error": "1",
                    "reconnect_on_http_error": "5xx",
                    "reconnect_delay_max": "2",
                    "reconnect_delay_total_max": "6",
                    "reconnect_max_retries": "3",
                },
            )
            _log.info(
                "Поток музыки открыт: трек=%s, позиция=%.2f, resolve_ms=%d, open_ms=%d",
                track.label,
                run.played_s,
                round((open_started - resolve_started) * 1000),
                round((time.monotonic() - open_started) * 1000),
            )
            if not container.streams.audio:
                raise RuntimeError("В потоке нет аудио")
            while not owns_output:
                if not self._is_current(run):
                    return False
                owns_output = self._audio_lock.acquire(timeout=0.1)
            if not self._is_current(run):
                return False
            run.stage = "output_open"
            with self._lock:
                device_spec, raw = self._output_device, self._raw_output
                run.output_revision = self._output_revision
            options: dict[str, Any] = {}
            run.sample_rate, run.output_channels = 44100, 2
            if raw or device_spec:
                device = resolve_device(
                    SoundDeviceBackend(),
                    device_spec or "",
                    direction=DeviceDirection.OUTPUT,
                    fallback=not raw,
                )
                options["device"] = device.index
                run.output_channels = max(1, min(2, device.channels))
                if raw:
                    run.sample_rate = int(device.default_sample_rate)
                    options.update(
                        extra_settings=raw_settings(sd, device.index),
                        latency="high",
                        blocksize=run.sample_rate // 50,
                    )
            output = sd.OutputStream(
                samplerate=run.sample_rate,
                channels=run.output_channels,
                dtype="float32",
                **options,
            )
            if raw:
                route = WasapiRoute(sd, output, output=True, raw=True, sample_format="float32")
            run.stage = "resample"
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=run.sample_rate)
            skip_samples = round(run.played_s * run.sample_rate)
            run.stage = "output_open"
            output.start()
            with self._lock:
                run.tap = RenderTap(
                    "ym",
                    run.sample_rate,
                    run.output_channels,
                    self._render,
                    sample_format="float32",
                    route_snapshot=route.snapshot if route is not None else None,
                )
                self._render_tap = run.tap

            def write_resampled(frame: Any) -> bool:
                nonlocal skip_samples
                discard = min(skip_samples, frame.samples)
                skip_samples -= discard
                if discard == frame.samples:
                    return self._is_current(run)
                return self._write_audio(run, frame, output, skip_samples=discard)

            last_notify = 0.0
            run.stage = "decode"
            read_started = time.monotonic()
            for frame in container.decode(container.streams.audio[0]):
                if not self._is_current(run):
                    return False
                now = time.monotonic()
                read_sec = now - read_started
                if read_sec >= 0.5 and now - run.last_slow_read_log >= 10.0:
                    run.last_slow_read_log = now
                    _log.warning(
                        "Задержка чтения музыки: трек=%s, позиция=%.2f, read_ms=%d",
                        track.label,
                        run.played_s,
                        round(read_sec * 1000),
                    )
                run.stage = "resample"
                for resampled in resampler.resample(frame):
                    if not write_resampled(resampled):
                        return False
                now = time.monotonic()
                if now - last_notify >= 1.0:
                    last_notify = now
                    self._notify()
                run.stage = "decode"
                read_started = time.monotonic()
            run.stage = "resample"
            for resampled in resampler.resample(None):
                if not write_resampled(resampled):
                    return False
            run.stage = "decode"
            if not run.started or (track.duration_s > 0 and run.played_s + 2 < track.duration_s):
                raise OSError("Аудиопоток закончился раньше конца трека")
            completed = run.started and self._is_current(run)
            return completed
        finally:
            if output is not None:
                drained = (completed or self._is_current(run)) and (
                    run.output_revision == self._output_revision
                )
                if not drained and run.tap is not None:
                    run.tap.end(reason="reference_unknown")
                stopped = closed = False
                try:
                    if drained:
                        output.stop(ignore_errors=False)
                    else:
                        output.abort(ignore_errors=False)
                    stopped = True
                except Exception:
                    if run.tap is not None:
                        run.tap.end(reason="output_error")
                if stopped and run.tap is not None:
                    run.tap.end(
                        reason="output_drained" if drained else "output_abort", drained=drained
                    )
                if route is not None:
                    route.close()
                try:
                    output.close(ignore_errors=False)
                    closed = True
                except Exception:
                    pass
                if not stopped and not closed:
                    self._reference_failed = True
                if run.tap is not None:
                    run.tap.end(
                        reason=(
                            "output_drained"
                            if drained and stopped
                            else "output_abort" if stopped or closed else "output_error"
                        ),
                        drained=drained and stopped,
                    )
                with self._lock:
                    if self._render_tap is run.tap:
                        self._render_tap = None
            if container is not None:
                with suppress(Exception):
                    container.close()
            if owns_output:
                self._audio_lock.release()

    def _run_playback(self, run: _Playback) -> None:
        failures = 0
        reconnects = 0
        while self._is_current(run):
            resumed_at = run.played_s
            try:
                if self._stream_audio(run):
                    self._on_track_finished(run)
                return
            except _OutputChangedError:
                continue
            except Exception as exc:
                if not self._is_current(run):
                    return
                network = run.stage in {"resolve", "open_stream", "decode"} and isinstance(
                    exc, OSError | av.error.FFmpegError | NetworkError | TimedOutError
                )
                # Only newly written PCM proves recovery. Re-decoding skipped
                # samples, time spent paused and waiting on HTTP do not count.
                if run.played_s - resumed_at >= _STREAM_RECOVERED_SEC:
                    failures = 0
                failures += 1
                # str(exc) and FFmpeg's filename may contain a signed URL.
                # Stage, type and errno identify the failure without leaking it.
                _log.warning(
                    "Сбой музыки %s: этап=%s, тип=%s, errno=%s, позиция=%.2f, "
                    "сбоев_подряд=%d, переподключений=%d",
                    run.track.label,
                    run.stage,
                    type(exc).__name__,
                    getattr(exc, "errno", None),
                    run.played_s,
                    failures,
                    reconnects,
                )
                if network:
                    run.track.direct_url = ""
                    if (
                        failures < _STREAM_FAILURE_LIMIT
                        and reconnects < _STREAM_RECONNECT_LIMIT
                        and not run.stop.wait(0.25 * failures)
                    ):
                        reconnects += 1
                        continue
                with self._lock:
                    if self._is_current(run):
                        self._stop_playback()
                        if network:
                            self._playback_error = "Не удалось восстановить поток Яндекс Музыки."
                        elif run.stage in {"output_open", "output_write"}:
                            self._playback_error = (
                                "Не удалось воспроизвести музыку на аудиоустройстве."
                            )
                        else:
                            self._playback_error = "Не удалось воспроизвести трек."
                self._notify()
                return

    def _next(self, reason: str, expected: _Playback | None = None) -> YMTrack | None:
        with self._lock:
            if self._pending or (expected is not None and not self._is_current(expected)):
                return None
            current = self._current_track
            station = self._station_id
            previous = self._playback
            paused = self._is_paused
            self._stop_playback(reason)
            generation = self._generation
            self._pending = True
            self._is_playing = True
            self._is_paused = paused
            if current is not None:
                self._history.append(current)
                del self._history[:-100]
            track = self._queue.pop(0) if self._queue else None
        self._notify()
        if track is not None:
            return self._commit_tracks(generation, [track])
        try:
            if station:
                # A last write may have been in flight when «дальше» arrived.
                # Its Started/skip must be queued before asking for a refill.
                if previous is not None and not previous.write_finished.wait(2.0):
                    raise RuntimeError("Аудиопоток не завершил запись.")
                with self._lock:
                    if generation != self._generation:
                        return None
                    cursor = (
                        previous.track.id
                        if previous is not None and previous.started
                        else self._radio_cursor
                    )
                tracks = self._radio_tracks(station, cursor)
                if tracks:
                    return self._commit_tracks(generation, tracks)
        except Exception as exc:
            _log.warning("Не удалось продолжить станцию: %s", type(exc).__name__)
        self._finish_pending(generation)
        return None

    def _on_track_finished(self, run: _Playback) -> None:
        self._next("trackFinished", expected=run)

    def pause(self) -> None:
        with self._lock:
            if self._playback is None and not self._pending:
                return
            self._is_paused = True
            if self._playback is not None:
                self._playback.pause.set()
            _log.info("Музыка: вызов pause, позиция=%.2f", self._position_s)
        self._notify()

    def resume(self) -> None:
        thread = None
        with self._lock:
            self._is_paused = False
            run = self._playback
            if run is not None:
                run.pause.clear()
            elif not self._pending and self._current_track is not None:
                self._stop_playback()
                thread = self._install_track_locked(self._current_track)
            start_wave = run is None and self._current_track is None and not self._pending
            station = self._station_id or ""
            _log.info("Музыка: вызов resume, позиция=%.2f", self._position_s)
        self._notify()
        if thread is not None:
            thread.start()
        elif start_wave:
            self.play_wave(station)

    def toggle(self) -> None:
        _log.info("Музыка: вызов toggle, playing=%s", self.is_playing)
        if self.is_playing:
            self.pause()
        else:
            self.resume()

    def next_track(self) -> YMTrack | None:
        with self._lock:
            if self._pending:
                return None
            empty = self._current_track is None
        return self.play_wave() if empty else self._next("skip")

    def prev_track(self) -> YMTrack | None:
        with self._lock:
            track = self._current_track
            if track is None:
                return None
            if self._position_s <= 5.0 and self._history:
                self._queue.insert(0, track)
                track = self._history.pop()
            paused = self._is_paused
            self._stop_playback()
            self._is_paused = paused
            thread = self._install_track_locked(track)
        self._notify()
        thread.start()
        return track

    def stop(self) -> None:
        with self._lock:
            self._stop_playback()
            self._position_s = 0.0
        self._notify()

    def set_volume(self, val: float) -> None:
        """Set volume 0.0 .. 1.0."""
        with self._lock:
            self._volume = max(0.0, min(1.0, float(val)))

    @property
    def has_current_track(self) -> bool:
        return self._current_track is not None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing and not self._is_paused

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._is_playing and self._is_paused

    def like_current_track(self) -> bool:
        """Like current playing track via Yandex Music API."""
        with self._lock:
            track = self._current_track
            if not track:
                return False
            track_id = track.id
        try:
            client = self._init_client()
            client.users_likes_tracks_add(track_id)
            _log.info("YMPlayer: поставила лайк треку %s (id=%s)", track.label, track_id)
            return True
        except Exception as e:
            _log.error("YMPlayer: не удалось поставить лайк треку %s: %s", track.label, e)
            return False

    def get_status(self) -> dict[str, Any]:
        """Return status payload formatted for Obsidian UI and API endpoints."""
        with self._lock:
            t = self._current_track
            if t is not None:
                return {
                    "has_media": True,
                    "track_id": t.id,
                    "active": self._is_playing,
                    "title": t.title,
                    "artist": t.artist,
                    "album": t.album,
                    "playing": self._is_playing and not self._is_paused,
                    "paused": self._is_playing and self._is_paused,
                    "error": self._playback_error,
                    "position_s": round(self._position_s, 1),
                    "duration_s": round(t.duration_s, 1),
                    "cover_url": t.cover_url,
                    "can_play": True,
                    "can_pause": True,
                }
            return {
                "has_media": False,
                "track_id": "",
                "active": self._is_playing,
                "title": "",
                "artist": "",
                "album": "",
                "playing": self._is_playing and not self._is_paused,
                "paused": self._is_playing and self._is_paused,
                "error": self._playback_error,
                "position_s": 0.0,
                "duration_s": 0.0,
                "cover_url": "",
                "can_play": True,
                "can_pause": False,
            }


def get_ym_player() -> YMPlayer:
    """Return the singleton Yandex Music player."""
    return YMPlayer.instance()


#: Prefixes for voice commands
_HOTWORD_PREFIX_RE: Final = re.compile(
    rf"^(?:(?:{'|'.join(map(re.escape, DEFAULT_ADDRESS_FORMS))}|"
    r"слушай|пожалуйста|эй|плиз|ну(?:-?\s*ка)?)(?:\s+|$))+",
    re.IGNORECASE,
)

_HOTWORD_NOW_PLAYING: Final[frozenset[str]] = frozenset(
    {
        "что играет",
        "что сейчас играет",
        "какой трек играет",
        "какая песня играет",
        "что за трек",
        "что за песня",
        "кто поет",
        "назови трек",
        "какой трек",
        "какая песня",
    }
)


@dataclass(frozen=True, slots=True)
class MusicCommandResult:
    """Распознавание команды отдельно от подтверждённого результата плеера.

    OK подтверждает управление плеером, а не услышанный человеком звук.
    """

    matched: bool = False
    text: str = ""
    speak_aloud: bool = False
    extra_chat: str = ""
    outcome: ExecutionResult = ExecutionResult.UNMATCHED


def _music_reply(
    text: str, *, ok: bool, speak_aloud: bool = False, extra_chat: str = ""
) -> MusicCommandResult:
    return MusicCommandResult(
        matched=True,
        text=text,
        speak_aloud=speak_aloud,
        extra_chat=extra_chat,
        outcome=ExecutionResult.OK if ok else ExecutionResult.ERROR,
    )


def handle_music_command(text: str, *, allow_search: bool = True) -> tuple[bool, str, bool, str]:
    """Совместимый ответ для фоновых shortcuts: совпадение, текст, TTS, чат."""
    reply = execute_music_command(text, allow_search=allow_search)
    return reply.matched, reply.text, reply.speak_aloud, reply.extra_chat


def execute_music_command(text: str, *, allow_search: bool = True) -> MusicCommandResult:
    """Исполнить музыкальную команду, сохранив результат до озвучки ответа."""
    raw = text.strip()
    if not raw:
        return MusicCommandResult()

    cleaned = normalize_shortcut(raw)
    # Background recognitions are a closed set, never a general music request.
    if not allow_search and cleaned not in MUSIC_PHRASES:
        return MusicCommandResult()
    if allow_search:
        cleaned = _HOTWORD_PREFIX_RE.sub("", cleaned).strip()
    player = get_ym_player()
    if not allow_search and not (player.is_playing or player.is_paused):
        return MusicCommandResult()

    # 1. Hotwords: next, prev, pause, resume, like, now_playing
    if cleaned in NEXT:
        t = player.next_track()
        msg = f"Следующий трек: {t.label}" if t else "Не удалось переключить трек."
        # User requested silent execution (chat only, no TTS voice interruption)
        return _music_reply(msg, ok=t is not None)

    if cleaned in PREV:
        t = player.prev_track()
        msg = f"Предыдущий трек: {t.label}" if t else "Не удалось переключить трек."
        return _music_reply(msg, ok=t is not None)

    if cleaned in PAUSE:
        _log.info("YM voice control: pause phrase=%r background=%s", cleaned, not allow_search)
        player.pause()
        ok = player.is_paused
        return _music_reply("Поставила на паузу." if ok else "Нет играющего трека.", ok=ok)

    if cleaned in RESUME:
        _log.info("YM voice control: resume phrase=%r background=%s", cleaned, not allow_search)
        player.resume()
        ok = player.is_playing
        return _music_reply(
            "Продолжаю воспроизведение." if ok else "Не удалось продолжить воспроизведение.",
            ok=ok,
        )

    if cleaned in LIKE:
        ok = player.like_current_track()
        status = player.get_status()
        title = status.get("title", "")
        artist = status.get("artist", "")
        label = f" «{artist} — {title}»" if title else ""
        if ok:
            return _music_reply(f"Поставила лайк{label}.", ok=True)
        return _music_reply(f"Не удалось поставить лайк{label}.", ok=False)

    if not allow_search:
        return MusicCommandResult()

    if cleaned in _HOTWORD_NOW_PLAYING:
        st = player.get_status()
        if st.get("title"):
            lbl = f"{st.get('artist')} — {st.get('title')}" if st.get("artist") else st.get("title")
            return _music_reply(f"Сейчас играет: {lbl}.", ok=True, speak_aloud=True)
        return _music_reply("Сейчас ничего не играет.", ok=True, speak_aloud=True)

    # 2. Wave / My Wave
    # Normalize: strip service suffixes/pronouns («в яндекс музыке», «я музыка», «мне», «нам», etc.)
    norm_wave = re.sub(
        r"\b(?:в\s+|на\s+)?(?:яндекс(?:\s*музык[а-я]*)?|я\s*музык[а-я]*|яндексе)\b",
        "",
        cleaned,
    ).strip()
    norm_wave = re.sub(r"\b(?:мне|нам|пожалуйста)\b", "", norm_wave)
    norm_wave = re.sub(r"\s+", " ", norm_wave).strip()

    # Match the entire command and tolerate STT's mixed endings. Explicit
    # «песню/трек Волна» remains a song search even when the title has «моя».
    if _WAVE_COMMAND.fullmatch(norm_wave):
        t = player.play_wave("")
        if t is None:
            return _music_reply("Не удалось запустить волну.", ok=False, speak_aloud=True)
        msg = random.choice(_WAVE_REPLIES)
        return _music_reply(msg, ok=True, speak_aloud=True, extra_chat=f"Сейчас играет: {t.label}")

    # 3. Generic music
    if cleaned in {
        "включи музыку",
        "вруби музыку",
        "поставь музыку",
        "музыку включи",
        "музыку вруби",
        "музыку",
        "сыграй музыку",
        "поиграй музыку",
    }:
        if player.is_paused:
            player.resume()
            ok = player.is_playing
            return _music_reply(
                "Продолжаю воспроизведение." if ok else "Не удалось продолжить воспроизведение.",
                ok=ok,
            )
        t = player.play_wave("")
        if t is None:
            return _music_reply("Не удалось запустить волну.", ok=False, speak_aloud=True)
        msg = random.choice(_WAVE_REPLIES)
        return _music_reply(msg, ok=True, speak_aloud=True, extra_chat=f"Сейчас играет: {t.label}")

    # 4. Genre wave: «включи альтернативу», «включи рок», «включи рэп»
    m_genre = re.match(
        r"^(?:включи|вруби|поставь|запусти|сыграй)\s+(?:волну\s+)?([а-яёa-z\s-]+?)(?:\s+волну)?$",
        cleaned,
    )
    if m_genre:
        genre_cand = m_genre.group(1).strip()
        station_id = GENRE_STATIONS.get(genre_cand)
        if station_id:
            t = player.play_wave(station_id)
            if t is None:
                return _music_reply("Не удалось запустить волну.", ok=False, speak_aloud=True)
            template = random.choice(_GENRE_REPLIES)
            msg = template.format(genre=genre_cand)
            return _music_reply(
                msg, ok=True, speak_aloud=True, extra_chat=f"Сейчас играет: {t.label}"
            )

    # 5. Search & play track / artist
    m_play = re.match(
        r"^(?:включи|вруби|поставь|сыграй|проиграй|найди и включи)\s+"
        r"(?:трек|песню|исполнителя|группу|композицию)?\s*(.+)$",
        cleaned,
    )
    if m_play:
        query = m_play.group(1).strip()
        if not query:
            return MusicCommandResult()

        # Check before punctuation normalisation erases the dot in a domain.
        if re.search(r"(?:https?://|www\.)\S+|\b[\w-]+\.[a-zа-я]{2,}(?:/\S*)?", raw, re.I):
            return MusicCommandResult()

        # Check if query is an installed app or website
        from ayris.actions.system.app_index import get_app_index

        try:
            cand = get_app_index().resolve(query)
            if cand.installed:
                # User wants to run an app, not play music!
                return MusicCommandResult()
        except Exception:
            pass

        # Play track via YMPlayer
        kind = "artist" if re.search(r"\b(?:исполнителя|группу)\b", cleaned) else "track"
        t = player.play_track(query, kind=kind)
        if t:
            return _music_reply(f"Включаю: {t.label}.", ok=True, speak_aloud=True)
        return _music_reply(
            f"Не удалось найти в Яндекс Музыке: {query}.", ok=False, speak_aloud=True
        )

    return MusicCommandResult()
