"""Наблюдаемые адресные цели локальных команд. Исполнение остаётся в действиях."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Any

from ayris.actions.media.smtc import PlaybackStatus, get_sessions
from ayris.actions.media.ym_player import peek_ym_player
from ayris.actions.system.app_index import (
    AppAmbiguous,
    AppCandidate,
    AppNotFound,
    get_app_index,
)
from ayris.actions.system.apps import LaunchRequest, app_windows
from ayris.actions.system.audio import get_audio_backend, volume_step
from ayris.actions.system.audio_devices import DeviceKind, list_audio_devices
from ayris.actions.system.files import get_explorer_selection
from ayris.actions.system.windows import get_window_backend
from ayris.actions.timers.scheduler import active_scheduler
from ayris.core.database import get_database
from ayris.core.models import TimerKind
from ayris.core.repositories import Repositories
from ayris.nlu.apps import AppMatch, AppResolver
from ayris.nlu.context import ContextObject, ContextSnapshot, ObjectKind
from ayris.nlu.normalize import fold_letters
from ayris.nlu.slot_types import SlotContext
from ayris.utils.logger import get_logger

__all__ = ["SystemTargetProvider"]

_log = get_logger(__name__)


def _target(
    snapshot: ContextSnapshot,
    kind: ObjectKind,
    name: str,
    value: str,
    source: str,
    params: Mapping[str, Any],
) -> ContextObject:
    return ContextObject(
        kind=kind,
        name=name,
        value=value,
        at=snapshot.at,
        source=source,
        verified=True,
        params=dict(params),
        profile_id=snapshot.profile_id,
        window_identity=(
            snapshot.window.identity
            if kind in (ObjectKind.WINDOW, ObjectKind.FILE) and snapshot.window
            else None
        ),
    )


class _LazyAppResolver(AppResolver):
    """Один снимок каталога на разбор, только если встретился слот приложения."""

    @cached_property
    def _catalog(self) -> AppResolver:
        return get_app_index().resolver().catalog

    def resolve(self, text: str) -> AppMatch | None:
        return self._catalog.resolve(text)


class SystemTargetProvider:
    """Читает состояние ОС без запуска, активации окна или управляющих клавиш."""

    def slot_context(self, snapshot: ContextSnapshot) -> SlotContext:
        return SlotContext(now=snapshot.at, apps=_LazyAppResolver(), step=volume_step())

    def targets(
        self, kind: str, query: str, snapshot: ContextSnapshot
    ) -> tuple[ContextObject, ...]:
        try:
            if kind == "app":
                return self._apps(query, snapshot)
            if kind in ("window", "foreground"):
                return self._windows(query, snapshot, foreground=kind == "foreground")
            if kind == "audio":
                return self._audio(query, snapshot)
            if kind == "player":
                return self._players(query, snapshot)
            if kind == "timer":
                return self._timers(query, snapshot)
            if kind == "file":
                return self._files(snapshot)
        except Exception as exc:
            # Нет достоверного наблюдения — нет разрешения действовать наугад.
            _log.debug("Не удалось прочитать цели %s: %s", kind, exc)
        return ()

    @staticmethod
    def _files(snapshot: ContextSnapshot) -> tuple[ContextObject, ...]:
        window = snapshot.window
        if window is None or window.hwnd <= 0 or window.pid <= 0:
            return ()
        selection = get_explorer_selection(window.hwnd, window.pid)
        if selection is None or (selection.hwnd, selection.pid) != window.identity:
            return ()
        return tuple(
            _target(
                snapshot,
                ObjectKind.FILE,
                Path(item.path).name,
                item.path,
                "explorer_selection",
                {"path": item.path, "expected_selection": selection.model_dump(mode="json")},
            )
            for item in selection.items
        )

    @staticmethod
    def _apps(query: str, snapshot: ContextSnapshot) -> tuple[ContextObject, ...]:
        resolver = get_app_index().resolver()
        try:
            candidates = [resolver.resolve(query)]
            ambiguous = False
        except AppAmbiguous:
            candidates = resolver.candidates(query)
            ambiguous = True
        except AppNotFound:
            return ()
        result: list[ContextObject] = []
        seen: set[tuple[str, str]] = set()
        for candidate in candidates:
            try:
                request = LaunchRequest.for_candidate(candidate)
            except AppNotFound:
                if ambiguous:
                    return ()
                continue
            identity = candidate.app_id, request.target
            if identity in seen:
                continue
            # Ответ «второе» должен открыть именно второй вариант, даже если
            # исходное «браузер» по-прежнему допускает несколько программ.
            names = (candidate.name, candidate.app_id) if ambiguous else (query,)
            phrase = ""
            for name in names:
                if not name or len(name) > 120:
                    continue
                try:
                    resolved = resolver.resolve(name)
                    resolved_request = LaunchRequest.for_candidate(resolved)
                except (AppNotFound, AppAmbiguous):
                    continue
                if (resolved.app_id, resolved_request.target) == identity:
                    phrase = name
                    break
            if not phrase:
                if ambiguous:
                    return ()
                continue
            seen.add(identity)
            result.append(
                _target(
                    snapshot,
                    ObjectKind.APP,
                    candidate.name,
                    candidate.app_id,
                    "app_index",
                    {
                        "app": phrase,
                        "expected_app_id": candidate.app_id,
                        "expected_target": request.target,
                    },
                )
            )
        return tuple(result)

    @staticmethod
    def _windows(
        query: str, snapshot: ContextSnapshot, *, foreground: bool
    ) -> tuple[ContextObject, ...]:
        backend = get_window_backend()
        if foreground:
            expected = snapshot.window
            if expected is None or expected.hwnd <= 0 or expected.pid <= 0:
                return ()
            if backend.foreground() != expected.hwnd:
                return ()
            current = backend.describe(expected.hwnd)
            if current is None or current.pid != expected.pid:
                return ()
            records = [current]
        else:
            needle = fold_letters(query).strip()
            records = [
                record
                for record in backend.list_windows()
                if not needle
                or needle in fold_letters(record.title)
                or needle in fold_letters(record.process)
            ]
            if needle:
                resolver = get_app_index().resolver()
                candidates: list[AppCandidate] = []
                try:
                    candidates = [resolver.resolve(query)]
                except AppAmbiguous:
                    candidates = resolver.candidates(query)
                except AppNotFound:
                    pass
                for candidate in candidates:
                    records.extend(app_windows(candidate, backend))
        result: list[ContextObject] = []
        seen: set[tuple[int, int]] = set()
        for record in records:
            identity = record.hwnd, record.pid
            if record.hwnd <= 0 or record.pid <= 0 or identity in seen:
                continue
            current = backend.describe(record.hwnd)
            if (
                current is None
                or (current.hwnd, current.pid) != identity
                or not current.visible
                or (foreground and backend.foreground() != current.hwnd)
            ):
                continue
            seen.add(identity)
            params: dict[str, Any] = {"hwnd": current.hwnd, "pid": current.pid}
            if foreground:
                params["require_foreground"] = True
            result.append(
                _target(
                    snapshot,
                    ObjectKind.WINDOW,
                    current.title or current.process,
                    f"{current.hwnd}:{current.pid}",
                    "foreground" if foreground else "windows",
                    params,
                )
            )
        return tuple(result)

    @staticmethod
    def _audio(query: str, snapshot: ContextSnapshot) -> tuple[ContextObject, ...]:
        devices = list_audio_devices(DeviceKind.OUTPUT)
        needle = fold_letters(query).strip()
        candidates = [
            device
            for device in devices
            if device.usable
            and device.kind is DeviceKind.OUTPUT
            and device.device_id
            and (needle in fold_letters(device.label) if needle else device.is_default)
        ]
        backend = get_audio_backend()
        result: list[ContextObject] = []
        seen: set[str] = set()
        for device in candidates:
            if device.device_id in seen:
                continue
            seen.add(device.device_id)
            try:
                backend.get_master_volume(DeviceKind.OUTPUT, device.device_id)
            except Exception:
                continue
            result.append(
                _target(
                    snapshot,
                    ObjectKind.DEVICE,
                    device.label,
                    device.device_id,
                    "audio",
                    {"device_id": device.device_id},
                )
            )
        return tuple(result)

    @staticmethod
    def _players(command: str, snapshot: ContextSnapshot) -> tuple[ContextObject, ...]:
        capability = {
            "pause": "can_pause",
            "resume": "can_play",
            "next": "can_next",
            "previous": "can_previous",
        }.get(command)
        if capability is None:
            return ()
        result: list[ContextObject] = []
        player = peek_ym_player()
        if player is not None:
            status = player.get_status()
            generation = status.get("generation")
            if (
                status.get("has_media")
                and isinstance(generation, int)
                and status.get(capability)
                and (command != "pause" or status.get("playing"))
                and (command != "resume" or status.get("paused"))
            ):
                player_id = f"builtin:ym:{generation}"
                title = str(status.get("title") or "")
                result.append(
                    _target(
                        snapshot,
                        ObjectKind.PLAYER,
                        f"Яндекс Музыка — {title}" if title else "Яндекс Музыка",
                        player_id,
                        "builtin:ym",
                        {"player_id": player_id},
                    )
                )
        try:
            sessions = get_sessions().sessions()
        except Exception:
            return tuple(result)
        counts = Counter(session.app_id for session in sessions)
        for session in sessions:
            if (
                not session.app_id
                or session.empty
                or session.status not in (PlaybackStatus.PLAYING, PlaybackStatus.PAUSED)
                or not getattr(session, capability)
                or (command == "pause" and not session.playing)
                or (command == "resume" and session.status is not PlaybackStatus.PAUSED)
            ):
                continue
            if counts[session.app_id] != 1:
                # Нельзя превратить два неадресуемых плеера в разрешение
                # автоматически управлять третьим, с другим app_id.
                return ()
            player_id = f"smtc:{session.app_id}"
            result.append(
                _target(
                    snapshot,
                    ObjectKind.PLAYER,
                    f"{session.app_id} — {session.label_ru}",
                    player_id,
                    "smtc",
                    {"player_id": player_id},
                )
            )
        return tuple(result)

    @staticmethod
    def _timers(query: str, snapshot: ContextSnapshot) -> tuple[ContextObject, ...]:
        scheduler = active_scheduler()
        timers = (
            [scheduler.get(item.id) for item in scheduler.active(now=snapshot.at)]
            if scheduler is not None
            else Repositories(get_database()).timers.list_all(enabled_only=True)
        )
        needle = fold_letters(query).strip()
        result: list[ContextObject] = []
        for timer in timers:
            if (
                timer is None
                or timer.id is None
                or not timer.enabled
                or timer.kind is not TimerKind.TIMER
                or timer.cron
                or timer.fire_at is None
                or timer.fire_at <= snapshot.at
                or (needle and needle not in fold_letters(timer.label))
            ):
                continue
            result.append(
                _target(
                    snapshot,
                    ObjectKind.TIMER,
                    timer.label or f"Таймер {timer.id}",
                    str(timer.id),
                    "timers",
                    {
                        "timer_id": timer.id,
                        "expected_kind": str(timer.kind),
                        "expected_fire_at": timer.fire_at.isoformat(),
                    },
                )
            )
        return tuple(result)
