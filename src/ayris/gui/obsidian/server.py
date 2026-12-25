"""Loopback HTTP server and REST API bridge for the Obsidian 2c interface."""

from __future__ import annotations

import contextlib
import functools
import http.server
import json
import logging
import socket
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from PySide6.QtCore import QObject, Signal

from ayris.core.paths import executable_dir

if TYPE_CHECKING:
    from ayris.core.config import AiConfig
    from ayris.core.profile import ProfileManager
    from ayris.core.secrets import SecretsStore
    from ayris.gui.main_window import MainWindow

_log = logging.getLogger(__name__)
_UPDATE_LOCK = threading.Lock()
_UPDATE_STATE: dict[str, Any] = {
    "state": "idle",
    "percent": 0,
    "downloaded": 0,
    "total": 0,
    "error": "",
    "latest_version": "",
    "has_update": False,
}

OBSIDIAN_PAGE = "/redesign2/2c-obsidian-chat.html?runtime=1"


def _ai_connection_state(ai: AiConfig, store: SecretsStore) -> dict[str, Any]:
    from ayris.nlu.llm.connections import connection_options

    return {
        "provider": ai.provider,
        "host": ai.host,
        "model": ai.model,
        "credential_ref": ai.credential_ref,
        "credential_revision": ai.credential_revision,
        "model_history": ai.model_history,
        "connection_options": connection_options(ai, store),
    }


def _prune_dialogs(data: dict[str, Any], retention_days: int = 7) -> dict[str, Any]:
    """Prune dialogs older than retention_days (3, 7, 31). If retention_days <= 0, no-op."""
    if retention_days <= 0 or not isinstance(data.get("conversations"), list):
        return data
    import time

    cutoff_ms = (time.time() - retention_days * 86400.0) * 1000.0
    kept: list[dict[str, Any]] = []
    for c in data["conversations"]:
        if not isinstance(c, dict):
            continue
        try:
            updated = float(c.get("updatedAt") or 0)
        except (ValueError, TypeError):
            updated = 0.0
        msgs = c.get("messages")
        msg_ats: list[float] = []
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict) and m.get("at") is not None:
                    with contextlib.suppress(ValueError, TypeError):
                        msg_ats.append(float(m["at"]))
        last_at = max([updated, *msg_ats]) if (msg_ats or updated) else 0.0
        if last_at >= cutoff_ms or (updated == 0.0 and not msg_ats):
            kept.append(c)
    data = {**data, "conversations": kept}
    if data.get("currentId") and not any(c.get("id") == data["currentId"] for c in kept):
        data["currentId"] = kept[0]["id"] if kept else ""
    return data


def _get_pm(window: MainWindow | None) -> ProfileManager | None:
    """Retrieve the active ProfileManager instance or build a fallback."""
    if window is not None:
        pm_inst = getattr(window, "_profile_manager", None)
        if pm_inst is not None:
            return cast("ProfileManager", pm_inst)
    try:
        from ayris.gui.tabs.devtools import active_devtools_services

        srv = active_devtools_services()
        if srv and "app" in srv.repl_namespace:
            app = srv.repl_namespace["app"]
            pm = getattr(app, "profile_manager", None)
            if pm is not None:
                return cast("ProfileManager", pm)
    except Exception:
        pass
    if window is not None:
        try:
            from ayris.core.config import ConfigManager
            from ayris.gui.tabs.profiles import _default_profile_manager

            mgr = getattr(window, "_manager", None)
            if isinstance(mgr, ConfigManager):
                return _default_profile_manager(getattr(window, "_bus", None), mgr)
        except Exception:
            pass
    try:
        from ayris.core.config import ConfigManager
        from ayris.gui.tabs.profiles import _default_profile_manager

        return _default_profile_manager(None, ConfigManager())
    except Exception:
        return None


def _get_command_cards(window: MainWindow | None) -> tuple[Any, ...]:
    pm = _get_pm(window)
    if pm is None or pm.active is None or pm.active.id is None:
        return ()
    try:
        from ayris.nlu.llm.tools import CommandCard

        cards: list[CommandCard] = []
        for cmd in pm.repositories.commands.list_for_profile(pm.active.id):
            if cmd.enabled and cmd.id is not None:
                cards.append(
                    CommandCard(
                        command_id=cmd.id,
                        name=cmd.name,
                        description=cmd.description,
                    )
                )
        return tuple(cards)
    except Exception:
        return ()


_WEATHER_CACHE_LOCK = threading.Lock()
_WEATHER_CACHE: dict[str, Any] = {"city": "", "expires": 0.0, "payload": None}

_RU_CITY_COORDS: dict[str, tuple[float, float]] = {
    "москва": (55.7522, 37.6156),
    "санкт-петербург": (59.9386, 30.3141),
    "питер": (59.9386, 30.3141),
    "спб": (59.9386, 30.3141),
    "новосибирск": (55.0415, 82.9346),
    "екатеринбург": (56.8519, 60.6122),
    "казань": (55.7887, 49.1221),
    "нижний новгород": (56.3287, 44.0020),
    "челябинск": (55.1540, 61.4291),
    "самара": (53.2001, 50.1500),
    "омск": (54.9924, 73.3686),
    "ростов-на-дону": (47.2313, 39.7233),
    "уфа": (54.7431, 55.9678),
    "красноярск": (56.0184, 92.8672),
    "воронеж": (51.6720, 39.1843),
    "пермь": (58.0105, 56.2502),
    "волгоград": (48.7194, 44.5018),
    "краснодар": (45.0448, 38.9760),
    "сочи": (43.5992, 39.7257),
}


def _metno_symbol_to_wmo(symbol: str) -> tuple[int, str]:
    s = symbol.lower().split("_", 1)[0]
    if "thunder" in s:
        return 95, "гроза"
    if "sleet" in s:
        return 66, "мокрый снег"
    if "lightsnow" in s:
        return 71, "слабый снег"
    if "heavysnow" in s:
        return 75, "сильный снег"
    if "snow" in s:
        return 73, "снег"
    if "lightrain" in s:
        return 61, "небольшой дождь"
    if "heavyrain" in s:
        return 65, "сильный дождь"
    if "rain" in s:
        return 63, "дождь"
    if "fog" in s:
        return 45, "туман"
    if s == "cloudy":
        return 3, "пасмурно"
    if "partlycloudy" in s or s == "fair":
        return 2, "облачно"
    return 0, "ясно"


def _fetch_metno_weather(city: str, timeout_s: float) -> dict[str, Any] | None:
    """Fallback weather provider using api.met.no over HTTPS (no API key)."""
    coords = _RU_CITY_COORDS.get(city.strip().lower())
    if coords is None:
        return None
    lat, lon = coords
    try:
        import httpx

        resp = httpx.get(
            "https://api.met.no/weatherapi/locationforecast/2.0/compact",
            params={"lat": lat, "lon": lon},
            headers={"User-Agent": "AyrisAssistant/1.0"},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        series = resp.json().get("properties", {}).get("timeseries") or []
        if not series:
            return None
        entry = series[0].get("data", {})
        temp_raw = entry.get("instant", {}).get("details", {}).get("air_temperature")
        if not isinstance(temp_raw, int | float) or isinstance(temp_raw, bool):
            return None
        temp_c = round(float(temp_raw))
        sym = str(entry.get("next_1_hours", {}).get("summary", {}).get("symbol_code") or "")
        if not sym:
            sym = str(entry.get("next_6_hours", {}).get("summary", {}).get("symbol_code") or "")
        code, cond_ru = _metno_symbol_to_wmo(sym)
        temp_str = f"+{temp_c}" if temp_c > 0 else str(temp_c)
        return {
            "status": "ok",
            "city": city,
            "temperature_c": temp_c,
            "condition_ru": cond_ru,
            "code": code,
            "summary": f"{city}: {temp_str}°, {cond_ru} (met.no)",
        }
    except Exception as exc:
        _log.debug("met.no weather fallback failed: %s", exc)
        return None


class ObsidianBridgeSignals(QObject):
    """Bridge signals to run actions on the Qt GUI thread."""

    command_requested = Signal(str, str)
    cancel_requested = Signal()
    voice_toggled = Signal()
    voice_triggered = Signal()
    mode_requested = Signal(str)
    profile_requested = Signal(str)
    setting_update_requested = Signal(str, object)
    window_action_requested = Signal(str)
    pick_model_requested = Signal()
    wake_reset_requested = Signal()
    wake_mark_false_requested = Signal()
    pick_color_requested = Signal()
    pick_gguf_requested = Signal()
    pick_folder_requested = Signal(str)
    import_profile_requested = Signal()
    export_profile_requested = Signal()
    clear_chat_requested = Signal()


def _collect_system_resources(window: Any = None) -> dict[str, Any]:
    """Gather real process tree, worker, and host system resource telemetry."""
    from ayris.utils.telemetry import collect_telemetry_with_tree, sample_process

    snap, main_pid, main_mem_mb, main_cpu_pct, child_metrics = collect_telemetry_with_tree()

    settings = None
    if window is not None:
        with contextlib.suppress(Exception):
            settings = window._manager.settings
    if settings is None:
        with contextlib.suppress(Exception):
            from ayris.core.config import load_settings
            from ayris.core.paths import get_paths

            cfg_path = get_paths().config_file
            if cfg_path.exists():
                settings = load_settings(cfg_path)[0]

    cpu_suffix = f" · {main_cpu_pct:.0f}%" if main_cpu_pct > 0 else ""
    rows: list[dict[str, Any]] = [
        {
            "key": "main",
            "name": "Ayris — главный процесс",
            "meta": f"pid {main_pid}",
            "memory_mb": main_mem_mb,
            "cpu_pct": main_cpu_pct,
            "value_str": f"{main_mem_mb} МБ{cpu_suffix}",
            "is_cloud": False,
        }
    ]

    total_mem_mb = main_mem_mb

    worker_map: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        from ayris.gui.widgets.resource_monitor import active_worker_control

        ctl = active_worker_control()
        if ctl is not None:
            for s in ctl.status():
                worker_map[s.kind] = s

    def _sample_proc(pid: int | None) -> tuple[int, float]:
        if not pid:
            return 0, 0.0
        cached = child_metrics.get(pid)
        if cached is not None:
            return cached
        return sample_process(pid)

    # 1. Захват звука (audio)
    audio_w = worker_map.get("audio")
    if audio_w and audio_w.alive and audio_w.pid:
        a_mem, a_cpu = _sample_proc(audio_w.pid)
        total_mem_mb += a_mem
        a_sfx = f" · {a_cpu:.0f}%" if a_cpu > 0 else ""
        rows.append(
            {
                "key": "audio",
                "name": "Захват звука",
                "meta": f"pid {audio_w.pid}",
                "memory_mb": a_mem,
                "cpu_pct": a_cpu,
                "value_str": f"{a_mem} МБ{a_sfx}",
                "is_cloud": False,
            }
        )
    else:
        is_active = bool(window and getattr(window, "_current_state", "idle") != "stopped")
        rows.append(
            {
                "key": "audio",
                "name": "Захват звука",
                "meta": "микрофон",
                "memory_mb": 0,
                "cpu_pct": 0.0,
                "value_str": "Активен" if is_active else "Ожидание",
                "is_cloud": False,
            }
        )

    # 2. Распознавание речи (STT)
    stt_mode = getattr(getattr(settings, "voice", None), "stt", None)
    mode_str = getattr(stt_mode, "active_mode", "offline")
    stt_engine = getattr(stt_mode, "offline_engine", "gigaam") if stt_mode else "gigaam"
    stt_provider = getattr(stt_mode, "online_provider", "yandex") if stt_mode else "yandex"
    stt_w = worker_map.get("stt")

    if mode_str == "online":
        rows.append(
            {
                "key": "stt",
                "name": "Распознавание речи",
                "meta": f"облако ({stt_provider})",
                "memory_mb": 0,
                "cpu_pct": 0.0,
                "value_str": "0 МБ · Облако (API)",
                "is_cloud": True,
            }
        )
    elif stt_w and stt_w.alive and stt_w.pid:
        s_mem, s_cpu = _sample_proc(stt_w.pid)
        total_mem_mb += s_mem
        s_sfx = f" · {s_cpu:.0f}%" if s_cpu > 0 else ""
        rows.append(
            {
                "key": "stt",
                "name": "Распознавание речи",
                "meta": f"{stt_engine}",
                "memory_mb": s_mem,
                "cpu_pct": s_cpu,
                "value_str": f"{s_mem} МБ{s_sfx}",
                "is_cloud": False,
            }
        )
    else:
        rows.append(
            {
                "key": "stt",
                "name": "Распознавание речи",
                "meta": f"{stt_engine}",
                "memory_mb": 0,
                "cpu_pct": 0.0,
                "value_str": "По требованию",
                "is_cloud": False,
            }
        )

    # 3. Синтез речи (TTS)
    tts_mode = getattr(getattr(settings, "voice", None), "tts", None)
    tts_engine = getattr(tts_mode, "engine", "piper") if tts_mode else "piper"
    tts_w = worker_map.get("tts")

    tts_is_cloud = False
    try:
        from ayris.audio.tts.cloud_base import is_cloud_engine

        tts_is_cloud = is_cloud_engine(tts_engine)
    except Exception:
        tts_is_cloud = tts_engine in ("yandex", "elevenlabs", "google", "azure", "openai")

    if tts_is_cloud:
        rows.append(
            {
                "key": "tts",
                "name": "Синтез речи",
                "meta": f"облако ({tts_engine})",
                "memory_mb": 0,
                "cpu_pct": 0.0,
                "value_str": "0 МБ · Облако (API)",
                "is_cloud": True,
            }
        )
    elif tts_w and tts_w.alive and tts_w.pid:
        t_mem, t_cpu = _sample_proc(tts_w.pid)
        total_mem_mb += t_mem
        t_sfx = f" · {t_cpu:.0f}%" if t_cpu > 0 else ""
        rows.append(
            {
                "key": "tts",
                "name": "Синтез речи",
                "meta": f"{tts_engine}",
                "memory_mb": t_mem,
                "cpu_pct": t_cpu,
                "value_str": f"{t_mem} МБ{t_sfx}",
                "is_cloud": False,
            }
        )
    else:
        rows.append(
            {
                "key": "tts",
                "name": "Синтез речи",
                "meta": f"{tts_engine}",
                "memory_mb": 0,
                "cpu_pct": 0.0,
                "value_str": "По требованию",
                "is_cloud": False,
            }
        )

    # 4. Языковая модель (LLM)
    ai_cfg = getattr(settings, "ai", None)
    ai_provider = getattr(ai_cfg, "provider", "gemini") if ai_cfg else "gemini"
    ai_model = (
        getattr(ai_cfg, "model", "gemini-3.1-flash-lite") if ai_cfg else "gemini-3.1-flash-lite"
    )
    is_cloud_llm = False
    try:
        from ayris.nlu.llm.factory import is_cloud_provider

        is_cloud_llm = is_cloud_provider(ai_provider)
    except Exception:
        is_cloud_llm = ai_provider in (
            "gemini",
            "openai",
            "yandex",
            "custom",
            "anthropic",
            "openrouter",
            "deepseek",
        )

    if is_cloud_llm:
        rows.append(
            {
                "key": "llm",
                "name": "Языковая модель",
                "meta": f"{ai_provider.title()} ({ai_model})",
                "memory_mb": 0,
                "cpu_pct": 0.0,
                "value_str": "0 МБ · Облако (API)",
                "is_cloud": True,
            }
        )
    else:
        llm_w = worker_map.get("llm")
        if llm_w and llm_w.alive and llm_w.pid:
            l_mem, l_cpu = _sample_proc(llm_w.pid)
            total_mem_mb += l_mem
            l_sfx = f" · {l_cpu:.0f}%" if l_cpu > 0 else ""
            rows.append(
                {
                    "key": "llm",
                    "name": "Языковая модель",
                    "meta": f"{ai_model}",
                    "memory_mb": l_mem,
                    "cpu_pct": l_cpu,
                    "value_str": f"{l_mem} МБ{l_sfx}",
                    "is_cloud": False,
                }
            )
        else:
            rows.append(
                {
                    "key": "llm",
                    "name": "Языковая модель",
                    "meta": f"{ai_model}",
                    "memory_mb": 0,
                    "cpu_pct": 0.0,
                    "value_str": "По требованию",
                    "is_cloud": False,
                }
            )

    # 5. Суммарный итог
    if total_mem_mb >= 1024:
        total_str = f"≈ {total_mem_mb / 1024:.1f} ГБ"
    else:
        total_str = f"≈ {total_mem_mb} МБ"

    return {
        "status": "ok",
        "system": {
            "appCpu": snap.app_cpu,
            "appRamMb": snap.app_ram_mb,
            "gpu": snap.gpu,
            "sysCpu": snap.sys_cpu,
            "sysRam": snap.sys_ram,
            "sysUsedGb": snap.sys_ram_used_gb,
            "sysTotalGb": snap.sys_ram_total_gb,
        },
        "app": {
            "total_memory_mb": total_mem_mb,
            "total_memory_str": total_str,
        },
        "rows": rows,
    }


class _ObsidianHandler(http.server.SimpleHTTPRequestHandler):
    """Serves static files with no-store headers and handles API endpoints."""

    extensions_map = http.server.SimpleHTTPRequestHandler.extensions_map.copy()
    extensions_map.update(
        {
            ".vrm": "model/gltf-binary",
            ".glb": "model/gltf-binary",
            ".gltf": "model/gltf+json",
            ".wasm": "application/wasm",
            ".mjs": "application/javascript",
            ".js": "application/javascript",
            ".json": "application/json",
            ".css": "text/css",
            ".html": "text/html; charset=utf-8",
        }
    )

    server: ObsidianServer

    def log_message(self, format_str: str, *args: object) -> None:
        # Suppress noisy HTTP request logging
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/api/"):
            if getattr(self.server, "static_only", False):
                self._send_json({})
            else:
                self._handle_api_get()
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/api/"):
            self._handle_api_post()
            return
        self.send_error(404, "Not found")

    def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _read_body_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def _handle_api_get(self) -> None:
        path = self.path.split("?")[0]
        window = getattr(self.server, "window", None)

        if path == "/api/ping":
            self._send_json({"status": "ok"})
            return

        if path == "/api/dialogs":
            try:
                from ayris.core.paths import get_paths

                dialogs_file = get_paths().root / "dialogs.json"
                if dialogs_file.exists():
                    data = json.loads(dialogs_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        retention = 7
                        if window is not None:
                            with contextlib.suppress(Exception):
                                retention = int(
                                    getattr(
                                        window._manager.settings.privacy,
                                        "dialog_retention_days",
                                        7,
                                    )
                                )
                        pruned = _prune_dialogs(data, retention)
                        if len(pruned.get("conversations", [])) != len(
                            data.get("conversations", [])
                        ):
                            dialogs_file.write_text(
                                json.dumps(pruned, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                        self._send_json(pruned)
                        return
                self._send_json({})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if path in ("/api/secret/status", "/api/secret/check"):
            from urllib.parse import parse_qs

            raw_qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            query = {k: v[0] for k, v in parse_qs(raw_qs).items() if v}
            ref = query.get("ref", "").strip()
            if not ref:
                self._send_json({"error": "Missing ref parameter"}, status=400)
                return
            try:
                from ayris.core.secrets import get_secrets

                status = get_secrets().status(ref)
                self._send_json(
                    {
                        "status": "ok",
                        "stored": bool(status.stored),
                        "ref": ref,
                        "title": status.title,
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "stored": False, "ref": ref, "error": str(e)})
            return

        if path == "/api/updates/status":
            with _UPDATE_LOCK:
                snapshot = dict(_UPDATE_STATE)
            self._send_json(snapshot)
            return

        if path == "/api/system/folders":
            try:
                from ayris.core.paths import get_paths

                app_paths = get_paths()
                pm = _get_pm(window)
                backups_dir = pm.backups_dir if pm is not None else app_paths.root / "backups"
                self._send_json(
                    {
                        "root": str(app_paths.root),
                        "settings": str(app_paths.root),
                        "logs": str(app_paths.logs_dir),
                        "models": str(app_paths.models_dir),
                        "stt": str(app_paths.stt_models_dir),
                        "tts": str(app_paths.tts_models_dir),
                        "wake": str(app_paths.wake_models_dir),
                        "llm": str(app_paths.llm_models_dir),
                        "backups": str(backups_dir),
                        "drafts": str(app_paths.command_drafts_dir),
                        "cache": str(app_paths.cache_dir),
                    }
                )
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if path == "/api/privacy/overview":
            try:
                from ayris.core.paths import get_paths
                from ayris.core.secrets import KNOWN_SLOTS, get_secrets, profile_credential_refs
                from ayris.gui.widgets.data_inventory import (
                    _dir_size,
                )
                from ayris.gui.widgets.data_inventory import (
                    human_size as inv_human_size,
                )

                p = get_paths()
                pm = _get_pm(window)
                backups_dir = pm.backups_dir if pm is not None else p.root / "backups"
                settings_size = p.config_file.stat().st_size if p.config_file.is_file() else 0
                db_size = p.database_file.stat().st_size if p.database_file.is_file() else 0
                raw_sizes: dict[str, int] = {
                    "settings": settings_size,
                    "db": db_size,
                    "stt": _dir_size(p.stt_models_dir),
                    "tts": _dir_size(p.tts_models_dir),
                    "wake": _dir_size(p.wake_models_dir),
                    "llm": _dir_size(p.llm_models_dir),
                    "logs": _dir_size(p.logs_dir),
                    "backups": _dir_size(backups_dir),
                    "drafts": _dir_size(p.command_drafts_dir),
                }
                total_bytes = sum(raw_sizes.values())
                sizes_str = {k: inv_human_size(v) for k, v in raw_sizes.items()}
                sizes_str["total"] = inv_human_size(total_bytes)

                counts: dict[str, int] = {}
                if pm is not None:
                    repos = pm.repositories
                    with contextlib.suppress(Exception):
                        counts["commands"] = repos.commands.count()
                    with contextlib.suppress(Exception):
                        counts["history"] = repos.history.count()
                    with contextlib.suppress(Exception):
                        counts["audit"] = repos.audit.count_filtered()
                    with contextlib.suppress(Exception):
                        counts["clipboard_history"] = repos.clipboard.count()
                    with contextlib.suppress(Exception):
                        counts["timers"] = len(repos.timers.list_all())
                    with contextlib.suppress(Exception):
                        counts["variables"] = len(repos.variables.list_all())
                    with contextlib.suppress(Exception):
                        counts["command_versions"] = int(
                            repos._db.query_value("SELECT COUNT(*) FROM command_versions", (), 0)
                        )
                    with contextlib.suppress(Exception):
                        counts["models"] = len(repos.models.list_all())

                saved_secrets: list[dict[str, str]] = []
                with contextlib.suppress(Exception):
                    sec = get_secrets()
                    refs = (
                        profile_credential_refs(window._manager.settings)
                        if window is not None and hasattr(window, "_manager")
                        else None
                    )
                    for sec_st in sec.statuses(refs):
                        if sec_st.stored:
                            slot = KNOWN_SLOTS.get(sec_st.ref)
                            saved_secrets.append(
                                {
                                    "ref": sec_st.ref,
                                    "title": slot.title if slot is not None else sec_st.ref,
                                }
                            )

                self._send_json(
                    {
                        "status": "ok",
                        "sizes": sizes_str,
                        "raw_sizes": raw_sizes,
                        "total_bytes": total_bytes,
                        "counts": counts,
                        "secrets": saved_secrets,
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/privacy/audit":
            try:
                from datetime import UTC, datetime, timedelta
                from urllib.parse import parse_qs

                raw_qs = self.path.split("?", 1)[1] if "?" in self.path else ""
                qs = parse_qs(raw_qs)
                period = (qs.get("period", ["all"])[0] or "all").strip().lower()
                result_f = (qs.get("result", [""])[0] or "").strip().lower()
                admin_f = (qs.get("admin", ["all"])[0] or "all").strip().lower()
                search = (qs.get("search", [""])[0] or "").strip()
                try:
                    limit = max(1, min(500, int(qs.get("limit", ["200"])[0])))
                except ValueError:
                    limit = 200

                since = None
                now = datetime.now(UTC)
                if period == "day":
                    since = now - timedelta(days=1)
                elif period == "week":
                    since = now - timedelta(days=7)
                elif period == "month":
                    since = now - timedelta(days=30)

                req_admin: bool | None = None
                if admin_f == "yes":
                    req_admin = True
                elif admin_f == "no":
                    req_admin = False

                pm = _get_pm(window)
                if pm is None:
                    self._send_json({"status": "ok", "records": [], "total": 0})
                    return

                res_filter: str | None = result_f or None
                entries = pm.repositories.audit.query(
                    since=since,
                    command=search,
                    result=res_filter,
                    require_admin=req_admin,
                    limit=limit,
                )
                total = pm.repositories.audit.count_filtered(
                    since=since,
                    command=search,
                    result=res_filter,
                    require_admin=req_admin,
                )
                records = [
                    {
                        "id": a.id,
                        "ts": a.ts.isoformat() if a.ts is not None else "",
                        "command_name": a.command_name,
                        "result": a.result.value if hasattr(a.result, "value") else str(a.result),
                        "require_admin": bool(a.require_admin),
                        "elevated": bool(a.elevated),
                        "confirmed": bool(a.confirmed),
                        "params": (
                            json.dumps(a.params, ensure_ascii=False)
                            if isinstance(a.params, dict) and a.params
                            else ""
                        ),
                    }
                    for a in entries
                ]
                self._send_json({"status": "ok", "records": records, "total": total})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/system/resources":
            try:
                data = _collect_system_resources(window)
                self._send_json(data)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if path == "/api/system/weather":
            import time as _time

            try:
                city = "Москва"
                ttl_s = 600.0
                timeout_s = 6.0
                offline = False
                if window is not None and hasattr(window, "_manager"):
                    with contextlib.suppress(Exception):
                        inst = window._manager.settings.actions.instant
                        city = str(getattr(inst, "city", "Москва") or "Москва").strip() or "Москва"
                        ttl_s = max(60.0, float(getattr(inst, "weather_ttl_min", 10)) * 60.0)
                        timeout_s = max(2.0, min(15.0, float(getattr(inst, "timeout_s", 6.0))))
                        offline = bool(getattr(inst, "offline", False))

                now_ts = _time.monotonic()
                with _WEATHER_CACHE_LOCK:
                    if (
                        _WEATHER_CACHE["payload"] is not None
                        and _WEATHER_CACHE["city"] == city
                        and now_ts < float(_WEATHER_CACHE["expires"])
                    ):
                        self._send_json(dict(_WEATHER_CACHE["payload"]))
                        return

                if offline:
                    self._send_json({"status": "offline", "city": city})
                    return

                from ayris.actions.system.providers.base import HttpFetcher
                from ayris.actions.system.providers.weather import WeatherProvider

                payload: dict[str, Any] | None = None
                primary_err: Exception | None = None
                try:
                    fetcher = HttpFetcher(timeout_s=timeout_s, retries=1)
                    ans = WeatherProvider(fetcher).fetch(city)
                    d = ans.data if isinstance(ans.data, dict) else {}
                    temp_raw = d.get("temperature_c")
                    temp_c = (
                        round(float(temp_raw))
                        if isinstance(temp_raw, int | float) and not isinstance(temp_raw, bool)
                        else None
                    )
                    cond_ru = str(d.get("condition_ru") or "").strip()
                    raw_place = d.get("place")
                    place_info = raw_place if isinstance(raw_place, dict) else {}
                    city_name = str(place_info.get("spoken") or place_info.get("name") or city)
                    payload = {
                        "status": "ok",
                        "city": city_name,
                        "temperature_c": temp_c,
                        "condition_ru": cond_ru,
                        "code": d.get("code"),
                        "summary": ans.message_ru,
                    }
                except Exception as exc:
                    primary_err = exc
                    _log.debug("Primary Open-Meteo weather failed (%s), trying met.no", exc)

                if payload is None:
                    payload = _fetch_metno_weather(city, timeout_s)

                if payload is None:
                    with _WEATHER_CACHE_LOCK:
                        cached_payload = _WEATHER_CACHE["payload"]
                        if isinstance(cached_payload, dict) and _WEATHER_CACHE["city"] == city:
                            self._send_json(dict(cached_payload))
                            return
                    raise primary_err or RuntimeError("Weather providers unavailable")

                with _WEATHER_CACHE_LOCK:
                    _WEATHER_CACHE["city"] = city
                    _WEATHER_CACHE["expires"] = _time.monotonic() + ttl_s
                    _WEATHER_CACHE["payload"] = payload
                self._send_json(payload)
            except Exception as e:
                _log.debug("Weather API fetch failed: %s", e)
                self._send_json({"status": "error", "error": str(e)})
            return

        if path == "/api/status":
            from ayris import __version__

            if window is None:
                self._send_json(
                    {"status": "init", "state": "idle", "mode": "hybrid", "version": __version__}
                )
                return
            state_val = getattr(window, "_current_state", "idle")
            mode_val = getattr(window, "_current_mode_name", "hybrid")
            profile_name = getattr(window, "_current_profile_name", "По умолчанию")
            profiles = []
            if getattr(window, "_profiles", None) is not None:
                with contextlib.suppress(Exception):
                    profiles = [p.name for p in window._profiles()]
            self._send_json(
                {
                    "state": state_val,
                    "mode": mode_val,
                    "profile": profile_name,
                    "profiles": profiles,
                    "version": __version__,
                }
            )
            return

        if path == "/api/media/status":
            try:
                from ayris.actions.media.ym_player import get_ym_player

                ym = get_ym_player()
                if ym.has_current_track:
                    self._send_json(ym.get_status())
                    return
            except Exception:
                pass

            self._send_json(
                {
                    "has_media": False,
                    "title": "",
                    "artist": "",
                    "album": "",
                    "playing": False,
                    "position_s": 0.0,
                    "duration_s": 0.0,
                    "can_play": False,
                    "can_pause": False,
                }
            )
            return

        if path == "/api/settings":
            if window is None:
                self._send_json({})
                return
            try:
                from ayris.core.secrets import get_secrets
                from ayris.nlu.llm.connections import connection_options

                settings = window._manager.settings
                dump = settings.model_dump(mode="json")
                dump["ai"]["connection_options"] = connection_options(settings.ai, get_secrets())
                self._send_json(dump)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if path == "/api/voice/endpoint-profiles":
            from dataclasses import asdict

            from ayris.audio.endpointing import PROFILES

            self._send_json({key: asdict(rules) for key, rules in PROFILES.items()})
            return

        if path == "/api/voice/barge-in-status":
            from ayris.audio.barge_in import runtime_status
            from ayris.gui.widgets import active_worker_control
            from ayris.utils.hotkey_manager import active_hotkey_manager

            barge_status = runtime_status(active_worker_control())
            hotkeys = active_hotkey_manager()
            cancel = hotkeys.registered_hotkey("cancel") if hotkeys is not None else None
            self._send_json(
                {
                    **barge_status,
                    "message": barge_status["message"].removesuffix(" Используйте PTT."),
                    "cancel_hotkey": cancel.label_ru if cancel else "",
                }
            )
            return

        if path == "/api/voice/endpoint-status":
            from ayris.audio.endpoint_runtime import endpoint_status
            from ayris.gui.widgets import active_worker_control

            if window is None:
                self._send_json({"status": "error", "error": "Настройки недоступны"}, status=503)
            else:
                self._send_json(
                    endpoint_status(
                        window._manager.settings.voice.audio_input, active_worker_control()
                    )
                )
            return

        if path == "/api/voice/wake-status":
            if window is None:
                self._send_json(
                    {
                        "detections": 0,
                        "false_positives": 0,
                        "last_phrase": "",
                        "last_confidence": 0.0,
                    }
                )
                return
            self._send_json(
                {
                    "detections": getattr(window, "_wake_detections", 0),
                    "false_positives": getattr(window, "_wake_false_positives", 0),
                    "last_phrase": getattr(window, "_last_wake_phrase", ""),
                    "last_confidence": getattr(window, "_last_wake_confidence", 0.0),
                }
            )
            return

        if path == "/api/voice/devices":
            try:
                from ayris.audio.devices import (
                    DeviceDirection,
                    SoundDeviceBackend,
                    list_live_devices,
                    resolve_live_device,
                )
                from ayris.core.errors import AudioError

                # Live Windows Core Audio query discovers newly connected Bluetooth / USB
                # endpoints without reinitialising PortAudio or interrupting playback.
                backend = SoundDeviceBackend()
                voice = window._manager.settings.voice if window is not None else None
                raw = voice is not None and voice.audio_input.aec == "webrtc"
                devices = list_live_devices(backend, raw=raw)
                outputs = list_live_devices(backend, DeviceDirection.OUTPUT, raw=raw)
                selected = voice.audio_input.device if voice is not None else ""
                selected_output = voice.tts.output_device if voice is not None else ""
                if selected:
                    with contextlib.suppress(AudioError):
                        selected = resolve_live_device(backend, selected, raw=raw).id
                if selected_output:
                    with contextlib.suppress(AudioError):
                        selected_output = resolve_live_device(
                            backend, selected_output, direction=DeviceDirection.OUTPUT, raw=raw
                        ).id
                self._send_json(
                    {
                        "devices": [
                            {"id": device.id, "name": device.label, "is_default": device.is_default}
                            for device in devices
                        ],
                        "selected": selected,
                        "output_devices": [
                            {"id": device.id, "name": device.label} for device in outputs
                        ],
                        "selected_output": selected_output,
                    }
                )
            except Exception as e:
                self._send_json({"devices": [], "output_devices": [], "error": str(e)})
            return

        if path == "/api/system/interception-status":
            try:
                from ayris.utils.hotkey_backends.interception import probe_interception

                probe = probe_interception()
                self._send_json(
                    {
                        "status": "ok",
                        "ready": bool(probe.ready),
                        "state": (
                            probe.state.value if hasattr(probe.state, "value") else str(probe.state)
                        ),
                        "message": probe.message,
                        "url": "https://github.com/oblitum/Interception/releases",
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "ready": False, "error": str(e)})
            return

        if path == "/api/hotkeys":
            try:
                from ayris.core.config import HotkeysConfig
                from ayris.core.models import TriggerType
                from ayris.gui.widgets.hotkey_table import SYSTEM_HOTKEY_SPECS

                hk_defaults = HotkeysConfig()
                curr_mgr = getattr(window, "_manager", None) if window is not None else None
                curr_hk = getattr(curr_mgr, "settings", None) if curr_mgr is not None else None
                curr_hk_obj = (
                    getattr(curr_hk, "hotkeys", hk_defaults) if curr_hk is not None else hk_defaults
                )

                system_list = []
                for spec in SYSTEM_HOTKEY_SPECS:
                    val = getattr(curr_hk_obj, spec.field, "")
                    def_val = getattr(hk_defaults, spec.field, "")
                    system_list.append(
                        {
                            "field": spec.field,
                            "title": spec.title,
                            "description": spec.description,
                            "combo": val or def_val,
                            "default": def_val,
                        }
                    )

                cmd_list = []
                pm = _get_pm(window)
                if pm is not None and pm.active is not None and pm.active.id is not None:
                    commands = pm.repositories.commands.list_for_profile(pm.active.id)
                    all_triggers = pm.repositories.triggers.list_for_profile(
                        pm.active.id, trigger_type=TriggerType.HOTKEY, enabled_only=False
                    )
                    trig_by_cmd = {t.command_id: t for t in all_triggers}

                    for c in commands:
                        if c.id is None:
                            continue
                        trig = trig_by_cmd.get(c.id)
                        combo = ""
                        trig_id = None
                        if trig is not None and isinstance(trig.payload, dict):
                            combo = str(
                                trig.payload.get("combo", "") or trig.payload.get("key", "")
                            ).strip()
                            trig_id = trig.id
                        cmd_list.append(
                            {
                                "id": c.id,
                                "name": c.name,
                                "combo": combo,
                                "trigger_id": trig_id,
                            }
                        )

                self._send_json(
                    {
                        "status": "ok",
                        "system": system_list,
                        "commands": cmd_list,
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/system/restarts":
            pending: list[str] = []
            if window is not None and hasattr(window, "_manager"):
                with contextlib.suppress(Exception):
                    pending = [s.value for s in getattr(window._manager, "pending_restarts", set())]
            self._send_json({"status": "ok", "pending_restarts": pending})
            return

        if path == "/api/profiles/list":
            pm = _get_pm(window)
            if pm is None:
                self._send_json({"profiles": [], "backups": [], "data_dir": "", "free_space": ""})
                return
            try:
                import shutil
                from datetime import datetime

                from ayris.core.models import VariableScope

                repos = pm.repositories
                profiles_data = []
                for prof in pm.list_all():
                    pid = prof.id
                    if pid is None:
                        continue
                    folders = sum(
                        1 for f in repos.folders.list_for_profile(pid) if f.profile_id == pid
                    )
                    variables = len(
                        repos.variables.list_all(scope=VariableScope.PROFILE, profile_id=pid)
                    )
                    command_count = repos.commands.count(pid)
                    created_str = prof.created_at.strftime("%d.%m.%Y") if prof.created_at else "—"
                    profiles_data.append(
                        {
                            "id": pid,
                            "name": prof.name,
                            "is_active": bool(prof.is_active),
                            "commands": command_count,
                            "folders": folders,
                            "variables": variables,
                            "created_at": created_str,
                        }
                    )

                backups_data = []
                for b_path in pm.list_backups():
                    try:
                        st = b_path.stat()
                        size_mb = round(st.st_size / (1024 * 1024), 1)
                        dt = datetime.fromtimestamp(st.st_mtime).strftime("%d.%m.%Y %H:%M")
                        backups_data.append(
                            {
                                "filename": b_path.name,
                                "path": str(b_path),
                                "date": dt,
                                "size": f"{size_mb} МБ",
                            }
                        )
                    except OSError:
                        continue

                data_dir = str(pm.paths.root)
                try:
                    free_b = shutil.disk_usage(pm.paths.root).free
                    free_gb = round(free_b / (1024**3), 1)
                    free_str = f"{free_gb} ГБ"
                except OSError:
                    free_str = "—"

                self._send_json(
                    {
                        "profiles": profiles_data,
                        "backups": backups_data,
                        "data_dir": data_dir,
                        "free_space": free_str,
                    }
                )
            except Exception as e:
                self._send_json({"error": str(e), "profiles": [], "backups": []}, status=500)
            return

        if path == "/api/devtools/measurements":
            from ayris.gui.tabs.devtools import active_devtools_services

            services = active_devtools_services()
            pipeline = services.pipeline if services is not None else None
            self._send_json(
                {
                    "schema": 1,
                    "measurements": list(pipeline.measurements()) if pipeline is not None else [],
                }
            )
            return

        if path == "/api/devtools/state":
            try:
                from ayris.utils.logger import get_level_state

                common, modules = get_level_state()
                self._send_json({"common_level": common, "module_levels": modules})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if path == "/api/devtools/workers":
            try:
                from ayris.gui.tabs.updates import _default_backend
                from ayris.gui.widgets.resource_monitor import active_worker_control

                ctrl = active_worker_control()
                workers_data = []

                if ctrl is not None:
                    status_list = ctrl.status()
                    for w in status_list:
                        status_str = w.status.value if hasattr(w.status, "value") else str(w.status)
                        badge_cls = (
                            "ok"
                            if status_str == "ready"
                            else (
                                "warn"
                                if status_str in ("starting", "stopped", "stopping")
                                else "danger"
                            )
                        )
                        ru_status = {
                            "ready": "работает",
                            "starting": "запуск…",
                            "stopping": "остановка…",
                            "stopped": "остановлен",
                            "failed": "ошибка",
                        }.get(status_str, status_str)
                        workers_data.append(
                            {
                                "name": w.name,
                                "kind": w.kind,
                                "status": ru_status,
                                "badge_cls": badge_cls,
                                "pid": w.pid,
                                "restarts": w.restarts,
                                "detail": f"PID {w.pid}" if w.pid else "",
                            }
                        )

                if not workers_data:
                    b = _default_backend(getattr(window, "_bus", None))
                    act_stt = b.active("stt")
                    act_tts = b.active("tts")
                    act_wake = b.active("wake")
                    act_llm = b.active("llm")

                    stt_engine = act_stt.name if act_stt else "GigaAM"
                    tts_engine = act_tts.name if act_tts else "Piper"
                    wake_engine = act_wake.name if act_wake else "openWakeWord"
                    llm_engine = act_llm.name if act_llm else "Онлайн (Gemini)"

                    pipeline = getattr(window, "_pipeline", None)
                    is_running = pipeline is not None and getattr(pipeline, "is_running", True)
                    status_lbl = "работает" if is_running else "простаивает"
                    badge_cls = "ok" if is_running else "warn"

                    workers_data = [
                        {
                            "name": "Захват звука",
                            "kind": "audio",
                            "status": status_lbl,
                            "badge_cls": badge_cls,
                            "detail": "Микрофон",
                        },
                        {
                            "name": "Активация (Wake)",
                            "kind": "wake",
                            "status": status_lbl,
                            "badge_cls": badge_cls,
                            "detail": wake_engine,
                        },
                        {
                            "name": "Распознавание речи",
                            "kind": "stt",
                            "status": status_lbl,
                            "badge_cls": badge_cls,
                            "detail": stt_engine,
                        },
                        {
                            "name": "Синтез речи",
                            "kind": "tts",
                            "status": status_lbl,
                            "badge_cls": badge_cls,
                            "detail": tts_engine,
                        },
                        {
                            "name": "Языковая модель",
                            "kind": "llm",
                            "status": "готова",
                            "badge_cls": "ok",
                            "detail": llm_engine,
                        },
                    ]

                self._send_json({"status": "ok", "workers": workers_data})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e), "workers": []}, status=500)
            return

        if path == "/api/devtools/recent-logs":
            try:
                from ayris.core.paths import get_paths

                logs_dir = get_paths().logs_dir
                log_files = sorted(
                    logs_dir.glob("*.log"), key=lambda f: f.stat().st_mtime, reverse=True
                )
                lines: list[str] = []
                if log_files:
                    latest_log = log_files[0]
                    with latest_log.open(encoding="utf-8", errors="replace") as log_file:
                        lines = [entry.strip() for entry in log_file.readlines()[-60:]]
                self._send_json({"logs": lines})
            except Exception as e:
                self._send_json({"logs": [], "error": str(e)})
            return

        if path == "/api/models/list":
            try:
                from ayris.gui.tabs.updates import _default_backend
                from ayris.models.downloader import human_size

                b = _default_backend(getattr(window, "_bus", None))
                installed_recs = b.installed()
                installed = [
                    {
                        "id": r.id,
                        "catalog_id": r.catalog_id,
                        "name": r.name,
                        "kind": str(r.kind),
                        "engine": str(r.engine),
                        "size_bytes": r.size_bytes,
                        "size_str": human_size(r.size_bytes),
                        "is_active": bool(r.is_active),
                    }
                    for r in installed_recs
                ]
                catalog = [
                    {
                        "id": e.id,
                        "name": e.name,
                        "kind": str(e.kind),
                        "engine": str(e.engine),
                        "size_bytes": e.total_bytes,
                        "size_str": human_size(e.total_bytes),
                        "description": getattr(e, "description", "") or "",
                        "language": getattr(e, "language", "") or "",
                        "requires_ram_mb": getattr(e, "requires_ram_mb", 0) or 0,
                    }
                    for e in b.catalog().entries
                ]
                disk_usage = b.disk_usage()
                free_b = b.free_disk_bytes()
                disk = {
                    "stt": human_size(disk_usage.by_kind.get("stt", 0)),
                    "tts": human_size(disk_usage.by_kind.get("tts", 0)),
                    "wake": human_size(disk_usage.by_kind.get("wake", 0)),
                    "llm": human_size(disk_usage.by_kind.get("llm", 0)),
                    "total": human_size(disk_usage.total),
                    "free": human_size(free_b),
                }
                downloads = b.all_downloads() if hasattr(b, "all_downloads") else {}
                self._send_json(
                    {
                        "installed": installed,
                        "catalog": catalog,
                        "disk": disk,
                        "downloads": downloads,
                    }
                )
            except Exception as e:
                self._send_json({"installed": [], "catalog": [], "error": str(e)}, status=500)
            return

        if path == "/api/commands/list":
            pm = _get_pm(window)
            if pm is None or pm.active is None or pm.active.id is None:
                self._send_json({"commands": [], "folders": []})
                return
            try:
                from ayris.core.models import TriggerType

                pid = pm.active.id
                cmds = pm.repositories.commands.list_for_profile(pid)
                folders_raw = pm.repositories.folders.list_for_profile(pid)
                all_triggers = pm.repositories.triggers.list_for_profile(pid, enabled_only=False)

                trig_count: dict[int, int] = {}
                key_owners: dict[tuple[str, str], set[int]] = {}
                cmd_keys: dict[int, list[tuple[str, str]]] = {}
                for t in all_triggers:
                    trig_count[t.command_id] = trig_count.get(t.command_id, 0) + 1
                    payload = t.payload if isinstance(t.payload, dict) else {}
                    t_type = t.type.value if hasattr(t.type, "value") else str(t.type)
                    norm = ""
                    if t.type == TriggerType.HOTKEY:
                        norm = (
                            str(payload.get("combo", "") or payload.get("key", "")).strip().lower()
                        )
                    elif t.type == TriggerType.VOICE:
                        norm = (
                            str(payload.get("phrase", "") or payload.get("text", ""))
                            .strip()
                            .lower()
                        )
                    if norm:
                        k = (t_type, norm)
                        key_owners.setdefault(k, set()).add(t.command_id)
                        cmd_keys.setdefault(t.command_id, []).append(k)

                data = [
                    {
                        "id": c.id,
                        "name": c.name,
                        "description": getattr(c, "description", "") or "",
                        "is_enabled": bool(c.enabled),
                        "folder_id": c.folder_id,
                        "tags": list(getattr(c, "tags", ()) or ()),
                        "trigger_count": trig_count.get(c.id or -1, 0),
                        "action_count": len(getattr(c, "steps", ()) or ()),
                        "has_conflict": any(
                            len(key_owners.get(k, ())) > 1 for k in cmd_keys.get(c.id or -1, ())
                        ),
                    }
                    for c in cmds
                ]
                folders_data = [
                    {"id": f.id, "name": f.name, "parent_id": f.parent_id}
                    for f in folders_raw
                    if f.id is not None
                ]
                self._send_json({"commands": data, "folders": folders_data})
            except Exception as e:
                self._send_json({"commands": [], "folders": [], "error": str(e)}, status=500)
            return

        if path == "/api/commands/get":
            from urllib.parse import parse_qs, urlparse

            query_qs = parse_qs(urlparse(self.path).query)
            cmd_id_str = query_qs.get("id", [None])[0]
            if not cmd_id_str:
                self._send_json({"error": "Missing id parameter"}, status=400)
                return
            try:
                cmd_id = int(cmd_id_str)
            except ValueError:
                self._send_json({"error": "Invalid id parameter"}, status=400)
                return
            pm = _get_pm(window)
            if pm is None:
                self._send_json({"error": "PM unavailable"}, status=503)
                return
            try:
                cmd = pm.repositories.commands.get(cmd_id)
                if cmd is None:
                    self._send_json({"error": "Command not found"}, status=404)
                    return
                trigs = pm.repositories.triggers.list_for_command(cmd_id)
                trig_list = [
                    {
                        "id": t.id,
                        "type": t.type.value if hasattr(t.type, "value") else str(t.type),
                        "payload": t.payload if isinstance(t.payload, dict) else {},
                        "fuzzy": bool(t.fuzzy),
                        "priority": int(t.priority or 0),
                    }
                    for t in trigs
                ]
                self._send_json(
                    {
                        "id": cmd.id,
                        "name": cmd.name,
                        "description": cmd.description or "",
                        "enabled": bool(cmd.enabled),
                        "priority": cmd.priority or 0,
                        "cooldown_ms": cmd.cooldown_ms or 0,
                        "require_admin": bool(cmd.require_admin),
                        "actions": list(cmd.actions or []),
                        "triggers": trig_list,
                    }
                )
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if path == "/api/commands/catalog":
            try:
                from ayris.actions.macros.blocks.catalog import BlockCatalog

                cat = BlockCatalog()
                categories = []
                categories.append(
                    {
                        "cat": "Триггеры",
                        "icon": "zap",
                        "items": [
                            {
                                "type": "voice_trigger",
                                "name": "Голосовой триггер",
                                "desc": "Запуск фразой (голос)",
                                "role": "trigger",
                                "icon": "mic",
                                "defaultParams": {"phrase": "команда", "fuzzy": True},
                            },
                            {
                                "type": "hotkey_trigger",
                                "name": "Горячая клавиша",
                                "desc": "Запуск комбинацией клавиш",
                                "role": "trigger",
                                "icon": "keyboard",
                                "defaultParams": {"key": "Ctrl+Alt+A"},
                            },
                            {
                                "type": "schedule_trigger",
                                "name": "Расписание",
                                "desc": "Запуск по расписанию cron или в заданное время",
                                "role": "trigger",
                                "icon": "clock",
                                "defaultParams": {"cron": "0 9 * * *"},
                            },
                            {
                                "type": "app_trigger",
                                "name": "Событие системы",
                                "desc": "Запуск по событию Windows",
                                "role": "trigger",
                                "icon": "app-window",
                                "defaultParams": {"event_name": "active_window_changed"},
                            },
                        ],
                    }
                )
                for category in cat.list_categories():
                    items = []
                    for blk in cat.list_blocks(category.type):
                        role = "action"
                        if category.type.value == "audio":
                            role = "response" if blk.type in ("Say", "SetTTSVoice") else "sound"
                        elif category.type.value in ("logic", "flow"):
                            role = (
                                "condition"
                                if blk.type in ("If", "Switch", "While", "For", "Try")
                                else "action"
                            )
                        items.append(
                            {
                                "type": blk.type,
                                "name": blk.title_ru,
                                "desc": blk.description_ru,
                                "role": role,
                                "icon": blk.icon,
                                "danger": blk.is_dangerous,
                                "defaultParams": blk.example,
                            }
                        )
                    categories.append(
                        {"cat": category.title_ru, "icon": category.icon, "items": items}
                    )
                self._send_json({"status": "ok", "categories": categories})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        self.send_error(404, "Unknown API endpoint")

    def _handle_api_post(self) -> None:
        if getattr(self.server, "static_only", False):
            self._send_json({"status": "unavailable"}, status=503)
            return
        path = self.path.split("?")[0]
        body = self._read_body_json()
        signals = getattr(self.server, "signals", None)
        window = getattr(self.server, "window", None)

        if signals is None:
            self._send_json({"error": "No bridge signals available"}, status=503)
            return

        if path == "/api/command":
            text = str(body.get("text", "")).strip()
            request_id = ""
            if "request_id" in body:
                try:
                    request_id = str(UUID(str(body["request_id"])))
                except ValueError:
                    self._send_json({"error": "Некорректный идентификатор запроса"}, status=400)
                    return
            if not text:
                self._send_json({"error": "Введите команду"}, status=400)
                return
            signals.command_requested.emit(text, request_id)
            self._send_json({"status": "ok"})
            return

        if path == "/api/cancel":
            _log.info("Obsidian API: cancel requested")
            signals.cancel_requested.emit()
            self._send_json({"status": "ok"})
            return

        if path == "/api/trigger-voice":
            signals.voice_triggered.emit()
            self._send_json({"status": "ok"})
            return

        if path == "/api/toggle-mic":
            signals.voice_toggled.emit()
            self._send_json({"status": "ok"})
            return

        if path == "/api/media/toggle":
            try:
                from ayris.actions.media.ym_player import get_ym_player

                ym = get_ym_player()
                if ym.has_current_track:
                    _log.info("YM UI control: toggle")
                    ym.toggle()
                    self._send_json({"ok": True, **ym.get_status()})
                    return
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
                return
            self._send_json({"ok": True, "has_media": False, "playing": False})
            return

        if path == "/api/media/next":
            try:
                from ayris.actions.media.ym_player import get_ym_player

                ym = get_ym_player()
                if ym.has_current_track:
                    ym.next_track()
                    self._send_json({"ok": True, **ym.get_status()})
                    return
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
                return
            self._send_json({"ok": True, "has_media": False, "playing": False})
            return

        if path == "/api/media/prev":
            try:
                from ayris.actions.media.ym_player import get_ym_player

                ym = get_ym_player()
                if ym.has_current_track:
                    ym.prev_track()
                    self._send_json({"ok": True, **ym.get_status()})
                    return
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
                return
            self._send_json({"ok": True, "has_media": False, "playing": False})
            return

        if path == "/api/voice/test-tts":
            try:
                from ayris.audio.tts.app_router import active_tts_router
                from ayris.audio.tts.player import PlaybackReason
                from ayris.gui.tabs.voice import active_voice_services

                router = active_tts_router()
                if router is not None:
                    handle = router.preview()
                    if not handle.wait(timeout=15.0):
                        handle.cancel()
                        self._send_json(
                            {"status": "error", "error": "Проба голоса не завершилась вовремя"},
                            status=504,
                        )
                    elif handle.reason != PlaybackReason.COMPLETED:
                        self._send_json(
                            {"status": "error", "error": "Проба голоса прервана или не удалась"},
                            status=503,
                        )
                    else:
                        self._send_json({"status": "ok", "engine": handle.engine})
                    return
                services = active_voice_services()
                if services is not None and services.speak_sample is not None:
                    services.speak_sample()
                    self._send_json({"status": "ok"})
                    return
                self._send_json(
                    {"status": "error", "error": "Служба синтеза речи ещё не запущена"},
                    status=503,
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/voice/test-stt":
            try:
                from ayris.gui.tabs.voice import active_voice_services

                services = active_voice_services()
                if services is None or services.transcribe_once is None:
                    self._send_json(
                        {
                            "status": "error",
                            "error": "Тест распознавания недоступен (воркеры не запущены)",
                        },
                        status=503,
                    )
                    return
                text, elapsed_ms, *engines = services.transcribe_once()
                self._send_json(
                    {
                        "status": "ok",
                        "text": text,
                        "elapsed_ms": elapsed_ms,
                        "engine": engines[0] if engines else "",
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/voice/pick-model":
            signals.pick_model_requested.emit()
            self._send_json({"status": "ok"})
            return

        if path == "/api/voice/reset-wake":
            signals.wake_reset_requested.emit()
            self._send_json({"status": "ok", "detections": 0, "false_positives": 0})
            return

        if path == "/api/voice/wake-test":
            from ayris.audio.barge_in import BargeInControl
            from ayris.gui.widgets import active_worker_control

            wake_control: object = active_worker_control()
            if not isinstance(wake_control, BargeInControl) or not wake_control.is_ready("audio"):
                self._send_json({"active": False, "error": "Аудиоворкер ещё не готов."}, status=503)
                return
            try:
                wake_test_status = wake_control.call_sync(
                    "audio",
                    "wake_test",
                    {"enabled": body.get("enabled") is True},
                    timeout=2.0,
                    autostart=False,
                )
                self._send_json(wake_test_status)
            except Exception:
                self._send_json(
                    {"active": False, "error": "Не удалось подключиться к аудиоворкеру."},
                    status=503,
                )
            return

        if path == "/api/voice/mark-false-wake":
            signals.wake_mark_false_requested.emit()
            self._send_json({"status": "ok"})
            return

        if path == "/api/voice/restart-worker":
            try:
                from ayris.core.config import RestartScope
                from ayris.gui.widgets import active_worker_control

                ctrl = active_worker_control()
                scope_str = body.get("scope", "app")
                scope_map = {
                    "wake": RestartScope.WAKE,
                    "tts": RestartScope.TTS,
                    "stt": RestartScope.STT,
                    "audio": RestartScope.AUDIO,
                    "ai": RestartScope.LLM,
                    "llm": RestartScope.LLM,
                    "app": RestartScope.APP,
                }
                scope = scope_map.get(scope_str, RestartScope.APP)
                restarted = 0
                if ctrl is not None:
                    restarted = ctrl.restart_scope(scope, "перезапуск из интерфейса")
                else:
                    pipeline = getattr(window, "_pipeline", None)
                    if pipeline is not None and hasattr(pipeline, "reload"):
                        pipeline.reload()
                        restarted = 1
                if window is not None and hasattr(window, "_manager"):
                    window._manager.acknowledge_restart(scope)
                self._send_json({"status": "ok", "restarted": restarted})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/ai/activate-connection":
            from ayris.core.errors import ConfigError
            from ayris.core.secrets import get_secrets
            from ayris.nlu.llm.connections import activate_connection

            if window is None:
                self._send_json({"status": "error", "error": "Настройки недоступны"}, status=503)
                return
            manager = window._manager
            store = get_secrets()
            try:
                activate_connection(manager, str(body.get("id", "")), store)
            except ConfigError as exc:
                self._send_json({"status": "error", "error": exc.user_message}, status=400)
            else:
                self._send_json(
                    {
                        "status": "ok",
                        "ai": _ai_connection_state(manager.settings.ai, store),
                        "pending_restarts": [s.value for s in manager.pending_restarts],
                    }
                )
            return

        if path == "/api/secret/save":
            from ayris.core.errors import ConfigError, SecretsError

            ref = str(body.get("ref", "")).strip()
            val = str(body.get("value", "")).strip()
            if not ref:
                self._send_json({"error": "Missing ref"}, status=400)
                return
            try:
                from ayris.core.secrets import get_secrets
                from ayris.nlu.llm.connections import credentials_changed, save_connection_key

                store = get_secrets()
                if body.get("use_for") == "ai":
                    if window is None:
                        self._send_json(
                            {"status": "error", "error": "Настройки недоступны"}, status=503
                        )
                        return
                    manager = window._manager
                    ref = save_connection_key(manager, ref, val, store)
                    self._send_json(
                        {
                            "status": "ok",
                            "ref": ref,
                            "ai": _ai_connection_state(manager.settings.ai, store),
                        }
                    )
                else:
                    store.save(ref, val)
                    if window is not None:
                        credentials_changed(window._manager, (ref,))
                    self._send_json({"status": "ok", "ref": ref})
            except (ConfigError, SecretsError) as exc:
                self._send_json({"status": "error", "error": exc.user_message}, status=500)
            except Exception:
                self._send_json(
                    {"status": "error", "error": "Не удалось сохранить ключ в хранилище Windows."},
                    status=500,
                )
            return

        if path == "/api/secret/delete":
            ref = str(body.get("ref", "")).strip()
            if not ref:
                self._send_json({"error": "Missing ref"}, status=400)
                return
            try:
                from ayris.core.secrets import get_secrets
                from ayris.nlu.llm.connections import credentials_changed

                get_secrets().delete(ref)
                if window is not None:
                    credentials_changed(window._manager, (ref,))
                self._send_json({"status": "ok", "ref": ref})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/secret/clear-all":
            try:
                from ayris.core.secrets import get_secrets, profile_credential_refs
                from ayris.nlu.llm.connections import credentials_changed

                sec = get_secrets()
                slots = profile_credential_refs(window._manager.settings) if window else None
                removed = sec.stored_refs(slots)
                for r in removed:
                    sec.delete(r)
                if window is not None and removed:
                    credentials_changed(window._manager, removed)
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/overlay/pick-color":
            signals.pick_color_requested.emit()
            self._send_json({"status": "ok"})
            return

        if path == "/api/ai/pick-gguf":
            signals.pick_gguf_requested.emit()
            self._send_json({"status": "ok"})
            return

        if path == "/api/ai/pick-folder":
            target = str(body.get("target", "ai.allowed_directories"))
            signals.pick_folder_requested.emit(target)
            self._send_json({"status": "ok"})
            return

        if path == "/api/ai/preview-prompt":
            kind = str(body.get("kind", "chat")).strip()
            persona = str(body.get("persona", ""))
            try:
                from ayris.nlu.llm.prompts import build_chat_prompt, build_nlu_prompt
                from ayris.nlu.llm.tools import render_catalog
                from ayris.nlu.llm.usage import estimate_tokens

                if kind == "nlu":
                    cards = _get_command_cards(window)
                    preview = build_nlu_prompt(persona, render_catalog(cards, ""))
                else:
                    preview = build_chat_prompt(persona)
                tokens = estimate_tokens(preview)
                self._send_json({"status": "ok", "preview": preview, "tokens": tokens})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/ai/reset-prompt":
            if window is not None:
                try:
                    from ayris.core.config import AiConfig
                    from ayris.nlu.llm.prompts import build_chat_prompt, build_nlu_prompt
                    from ayris.nlu.llm.tools import render_catalog
                    from ayris.nlu.llm.usage import estimate_tokens

                    kind = str(body.get("kind", "chat")).strip()
                    field_name = "nlu_system_prompt" if kind == "nlu" else "chat_system_prompt"
                    def_prompt = str(AiConfig.model_fields[field_name].default)
                    window._manager.apply({f"ai.{field_name}": def_prompt})
                    if kind == "nlu":
                        cards = _get_command_cards(window)
                        preview = build_nlu_prompt(def_prompt, render_catalog(cards, ""))
                    else:
                        preview = build_chat_prompt(def_prompt)
                    tokens = estimate_tokens(preview)
                    self._send_json(
                        {
                            "status": "ok",
                            "prompt": def_prompt,
                            "preview": preview,
                            "tokens": tokens,
                        }
                    )
                except Exception as e:
                    self._send_json({"status": "error", "error": str(e)}, status=500)
            else:
                self._send_json({"error": "Window not available"}, status=503)
            return

        if path == "/api/ai/clear-history":
            if window is not None and getattr(window, "_obsidian_view", None) is not None:
                window._obsidian_view.clear_chat()
            if window is not None:
                pipeline = getattr(window, "_pipeline", None)
                if pipeline is not None and getattr(pipeline, "_memory", None) is not None:

                    with contextlib.suppress(Exception):
                        pipeline._memory.reset()
            self._send_json({"status": "ok", "message": "История диалога очищена"})
            return

        if path == "/api/ai/allowed-dirs":
            if window is None:
                self._send_json({"status": "error", "error": "Window not available"}, status=503)
                return
            act = str(body.get("action", "")).strip()
            dir_path = str(body.get("dir", "")).strip()
            cur_dirs = list(window._manager.settings.actions.files.allowed_dirs)
            if act == "add" and dir_path and dir_path not in cur_dirs:
                cur_dirs.append(dir_path)
                window._manager.apply({"actions.files.allowed_dirs": cur_dirs})
            elif act == "remove" and dir_path in cur_dirs:
                cur_dirs.remove(dir_path)
                window._manager.apply({"actions.files.allowed_dirs": cur_dirs})
            self._send_json({"status": "ok", "allowed_dirs": cur_dirs})
            return

        if path == "/api/ai/test-request":
            if window is None:
                self._send_json(
                    {"status": "error", "error": "Окно не инициализировано"}, status=503
                )
                return
            question = str(body.get("question", "")).strip()
            if not question:
                self._send_json(
                    {"status": "error", "error": "Вопрос не может быть пустым"}, status=400
                )
                return
            try:
                import time

                from ayris.core.secrets import get_secrets
                from ayris.nlu.llm.base import LlmMessage, LlmRole
                from ayris.nlu.llm.connections import remember_working_connection
                from ayris.nlu.llm.factory import create_llm_client
                from ayris.nlu.llm.prompts import build_chat_prompt
                from ayris.nlu.llm.usage import estimate_tokens

                ai_cfg = window._manager.settings.ai
                client = create_llm_client(
                    ai_cfg.provider,
                    model=ai_cfg.model,
                    base_url=ai_cfg.host,
                    credential_ref=ai_cfg.credential_ref,
                    temperature=ai_cfg.temperature,
                    max_tokens=ai_cfg.max_tokens,
                    read_timeout_sec=ai_cfg.request_timeout_sec,
                )
                t0 = time.perf_counter()
                try:
                    sys_prompt = build_chat_prompt(ai_cfg.chat_system_prompt)
                    messages = [
                        LlmMessage(role=LlmRole.SYSTEM, content=sys_prompt),
                        LlmMessage(role=LlmRole.USER, content=question),
                    ]
                    reply = client.complete(messages)
                    remember_working_connection(window._manager, ai_cfg, get_secrets())
                    elapsed = round(time.perf_counter() - t0, 2)
                    tok_count = (
                        reply.usage.total_tokens
                        if reply.usage and reply.usage.total_tokens
                        else estimate_tokens(reply.text)
                    )
                    self._send_json(
                        {
                            "status": "ok",
                            "answer": reply.text.strip(),
                            "elapsed_s": elapsed,
                            "tokens": tok_count,
                        }
                    )
                finally:
                    client.close()
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/ai/probe":
            if window is None:
                self._send_json(
                    {"status": "error", "error": "Окно не инициализировано"},
                    status=503,
                )
                return
            try:
                import time

                from ayris.core.secrets import get_secrets
                from ayris.nlu.llm.base import LlmMessage, LlmRole
                from ayris.nlu.llm.connections import remember_working_connection
                from ayris.nlu.llm.factory import create_llm_client

                ai_cfg = window._manager.settings.ai
                client = create_llm_client(
                    ai_cfg.provider,
                    model=ai_cfg.model,
                    base_url=ai_cfg.host,
                    credential_ref=ai_cfg.credential_ref,
                    temperature=ai_cfg.temperature,
                    max_tokens=100,
                    read_timeout_sec=15.0,
                )
                t0 = time.perf_counter()
                try:
                    check = client.check_credentials()
                    if not check.ok:
                        self._send_json(
                            {
                                "status": "error",
                                "error": check.detail or "Проверка ключа не удалась",
                            }
                        )
                        return
                    reply = client.complete(
                        [
                            LlmMessage(
                                role=LlmRole.USER,
                                content="Тестовая проверка: ответь 'Привет, Айрис на связи!'",
                            )
                        ]
                    )
                    remember_working_connection(window._manager, ai_cfg, get_secrets())
                    elapsed = round(time.perf_counter() - t0, 2)
                    self._send_json(
                        {
                            "status": "ok",
                            "reply": reply.text.strip(),
                            "elapsed_s": elapsed,
                        }
                    )
                finally:
                    client.close()
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/system/open-folder":
            folder_key = str(body.get("folder", "root")).strip()
            try:
                import os

                from ayris.core.paths import get_paths

                p = get_paths()
                pm = _get_pm(window)
                backups_dir = pm.backups_dir if pm is not None else p.root / "backups"
                folder_map: dict[str, Path] = {
                    "root": p.root,
                    "settings": p.root,
                    "profile": p.root,
                    "data": p.root,
                    "logs": p.logs_dir,
                    "models": p.models_dir,
                    "cache": p.cache_dir,
                    "sounds": p.sounds_dir,
                    "backups": backups_dir,
                    "drafts": p.command_drafts_dir,
                    "stt": p.stt_models_dir,
                    "tts": p.tts_models_dir,
                    "llm": p.llm_models_dir,
                    "wake": p.wake_models_dir,
                }
                dir_target: Path = folder_map.get(folder_key, p.root)
                dir_target.mkdir(parents=True, exist_ok=True)
                os.startfile(str(dir_target))
                self._send_json({"status": "ok", "path": str(dir_target)})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/export-report":
            try:
                from ayris.core.paths import get_paths
                from ayris.utils.bug_report import build_bug_report

                dest = get_paths().logs_dir
                dest.mkdir(parents=True, exist_ok=True)
                report = build_bug_report(dest)
                self._send_json(
                    {
                        "status": "ok",
                        "path": str(report.path),
                        "filename": report.path.name,
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/general/reset-defaults":
            if window is not None:
                try:
                    from ayris.core.config import Settings

                    defaults = Settings().model_dump(mode="json")
                    window._manager.apply(defaults)
                    self._send_json({"status": "ok"})
                except Exception as e:
                    self._send_json({"status": "error", "error": str(e)}, status=500)
            else:
                self._send_json({"status": "error", "error": "Window unavailable"}, status=503)
            return

        if path == "/api/general/rerun-onboarding":
            if window is not None:
                try:
                    window._manager.apply(
                        {
                            "general.onboarding_completed": False,
                            "general.show_onboarding": True,
                            "general.onboarding_last_step": 0,
                        }
                    )
                    self._send_json({"status": "ok"})
                except Exception as e:
                    self._send_json({"status": "error", "error": str(e)}, status=500)
            else:
                self._send_json({"status": "error", "error": "Window unavailable"}, status=503)
            return

        if path == "/api/voice/calibrate":
            from ayris.audio.calibration import Verdict, run_calibration
            from ayris.audio.denoise import DenoiseMode
            from ayris.audio.worker_source import worker_calibration_source
            from ayris.core.errors import AyrisError
            from ayris.gui.widgets import active_worker_control

            if window is None:
                self._send_json({"status": "error", "error": "Окно недоступно"}, status=503)
                return
            factory = worker_calibration_source(active_worker_control())
            if factory is None:
                self._send_json(
                    {"status": "error", "error": "Аудиоворкер ещё не готов. Проверьте микрофон."},
                    status=503,
                )
                return
            cfg = window._manager.settings.voice.audio_input
            try:
                calib_report = run_calibration(
                    factory(), base_gain=cfg.gain, base_denoise=DenoiseMode(cfg.denoise)
                )
                if calib_report.verdict is Verdict.NO_SPEECH:
                    self._send_json(
                        {
                            "status": "error",
                            "error": "Повторите замер и говорите после подсказки.",
                        },
                        status=422,
                    )
                    return
                calibration = calib_report.recommended
                changes: dict[str, object] = {
                    "voice.audio_input.gain": calibration.gain,
                    "voice.audio_input.vad_threshold": calibration.vad_threshold,
                    "voice.audio_input.noise_floor_db": calibration.noise_floor_db,
                    "voice.audio_input.denoise": calibration.denoise.value,
                }
                if cfg.endpoint_profile == "custom":
                    changes["voice.audio_input.silence_ms"] = calibration.silence_ms
                window._manager.apply(changes)
            except AyrisError as exc:
                _log.warning("Ошибка калибровки: %s", exc.technical)
                self._send_json({"status": "error", "error": exc.user_message}, status=503)
            except Exception:
                _log.exception("Калибровка завершилась ошибкой")
                self._send_json(
                    {"status": "error", "error": "Не удалось откалибровать микрофон."},
                    status=500,
                )
            else:
                self._send_json(
                    {
                        "status": "ok",
                        "gain": calibration.gain,
                        "vad_threshold": calibration.vad_threshold,
                        "noise_floor_db": calibration.noise_floor_db,
                        "denoise": calibration.denoise.value,
                        "message": calib_report.summary,
                    }
                )
            return

        if path == "/api/privacy/cleanup":
            from ayris.core.models import utc_now

            pm = getattr(window, "_profile_manager", None)
            if window is None or pm is None:
                self._send_json({"error": "Хранилище недоступно"}, status=503)
                return
            try:
                privacy = window._manager.settings.privacy
                removed = pm.repositories.maintenance.apply_privacy_retention(privacy)
                when = utc_now().isoformat()
                window._manager.apply(
                    {"privacy.last_cleanup_at": when, "privacy.last_cleanup_removed": removed}
                )
            except Exception:
                _log.exception("Не удалось завершить очистку по срокам хранения")
                self._send_json({"error": "Не удалось завершить очистку"}, status=500)
                return
            self._send_json({"status": "ok", "removed": removed, "at": when})
            return

        if path == "/api/privacy/clear-history":
            pm = _get_pm(window)
            removed_n = 0
            if pm is not None:
                try:
                    removed_n = int(pm.repositories.history.clear())
                except Exception as e:
                    _log.warning("Failed clearing history repo: %s", e)
            signals.clear_chat_requested.emit()
            self._send_json(
                {
                    "status": "ok",
                    "removed": removed_n,
                    "message": f"История очищена (удалено записей: {removed_n})",
                }
            )
            return

        if path == "/api/privacy/clear-clipboard":
            pm = _get_pm(window)
            removed_n = 0
            if pm is not None:
                try:
                    removed_n = int(pm.repositories.clipboard.clear(keep_pinned=False))
                except Exception as e:
                    _log.warning("Failed clearing clipboard repo: %s", e)
            self._send_json(
                {
                    "status": "ok",
                    "removed": removed_n,
                    "message": f"Буфер обмена очищен (удалено записей: {removed_n})",
                }
            )
            return

        if path == "/api/privacy/clear-cache":
            from ayris.core.paths import get_paths

            models_dir = get_paths().models_dir
            removed_count = 0
            if models_dir.exists():
                for item_path in models_dir.glob("**/*"):
                    if item_path.is_file() and (
                        item_path.suffix in (".part", ".tmp", ".download")
                        or ".cache" in item_path.parts
                    ):
                        try:
                            item_path.unlink(missing_ok=True)
                            removed_count += 1
                        except OSError:
                            pass
            self._send_json(
                {
                    "status": "ok",
                    "removed": removed_count,
                    "message": f"Очищено файлов кэша: {removed_count}",
                }
            )
            return

        if path == "/api/privacy/delete-logs":
            from ayris.core.paths import get_paths

            logs_dir = get_paths().logs_dir
            deleted_count = 0
            if logs_dir.exists():
                for log_file in logs_dir.glob("*.log*"):
                    try:
                        log_file.unlink(missing_ok=True)
                        deleted_count += 1
                    except OSError:
                        pass
            self._send_json(
                {
                    "status": "ok",
                    "deleted": deleted_count,
                    "message": f"Удалено файлов логов: {deleted_count}",
                }
            )
            return

        if path == "/api/privacy/reset-profile":
            pm = _get_pm(window)
            if pm is not None:
                try:
                    pm.backup(reason="reset")
                    cleanup_report = pm.repositories.maintenance.clear_all()
                    signals.clear_chat_requested.emit()
                    self._send_json(
                        {
                            "status": "ok",
                            "removed": int(cleanup_report.total),
                            "message": (
                                "Профиль очищен (резервная копия создана, "
                                f"удалено записей: {cleanup_report.total})"
                            ),
                        }
                    )
                except Exception as e:
                    self._send_json({"status": "error", "error": str(e)}, status=500)
            elif window is not None and hasattr(window, "_manager"):
                from ayris.core.config import Settings

                def_settings = Settings()
                window._manager.apply(def_settings.model_dump())
                self._send_json({"status": "ok", "message": "Настройки профиля сброшены"})
            else:
                self._send_json(
                    {"status": "error", "error": "Менеджер настроек недоступен"}, status=503
                )
            return

        if path == "/api/privacy/export-audit":
            import csv
            import io
            from datetime import UTC, datetime, timedelta

            fmt = str(body.get("format", "json")).lower()
            period = str(body.get("period", "all")).strip().lower()
            result_f = str(body.get("result", "")).strip().lower()
            admin_f = str(body.get("admin", "all")).strip().lower()
            search = str(body.get("search", "")).strip()

            since = None
            now = datetime.now(UTC)
            if period == "day":
                since = now - timedelta(days=1)
            elif period == "week":
                since = now - timedelta(days=7)
            elif period == "month":
                since = now - timedelta(days=30)
            req_admin: bool | None = (
                True if admin_f == "yes" else (False if admin_f == "no" else None)
            )

            pm = _get_pm(window)
            records = []
            if pm is not None:
                try:
                    entries = pm.repositories.audit.query(
                        since=since,
                        command=search,
                        result=result_f or None,
                        require_admin=req_admin,
                        limit=500,
                    )
                    records = [
                        {
                            "id": a.id,
                            "ts": a.ts.isoformat() if a.ts is not None else "",
                            "command_name": a.command_name,
                            "result": (
                                a.result.value if hasattr(a.result, "value") else str(a.result)
                            ),
                            "require_admin": bool(a.require_admin),
                            "elevated": bool(a.elevated),
                            "confirmed": bool(a.confirmed),
                            "params": (
                                json.dumps(a.params, ensure_ascii=False)
                                if isinstance(a.params, dict) and a.params
                                else ""
                            ),
                        }
                        for a in entries
                    ]
                except Exception as e:
                    _log.warning("Audit query failed: %s", e)
            csv_text = ""
            if fmt == "csv":
                buf = io.StringIO()
                writer = csv.DictWriter(
                    buf,
                    fieldnames=[
                        "id",
                        "ts",
                        "command_name",
                        "result",
                        "require_admin",
                        "elevated",
                        "confirmed",
                        "params",
                    ],
                )
                writer.writeheader()
                writer.writerows(records)
                csv_text = buf.getvalue()
            self._send_json(
                {
                    "status": "ok",
                    "format": fmt,
                    "records": records,
                    "csv": csv_text,
                    "count": len(records),
                }
            )
            return

        if path == "/api/devtools/clear-logs":
            try:
                from ayris.gui.tabs.devtools import active_devtools_services

                srv = active_devtools_services()
                if srv and hasattr(srv, "clear_logs"):
                    srv.clear_logs()
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/workers/pause":
            from ayris.gui.widgets.resource_monitor import active_worker_control

            ctrl = active_worker_control()
            if ctrl is None:
                self._send_json(
                    {"status": "error", "error": "Диспетчер воркеров недоступен"}, status=503
                )
                return
            stop_fn = getattr(ctrl, "stop", None)
            if not callable(stop_fn):
                self._send_json(
                    {"status": "error", "error": "Остановка воркеров не поддерживается"}, status=501
                )
                return
            stopped = 0
            try:
                for w in ctrl.status():
                    if getattr(w, "alive", False):
                        with contextlib.suppress(Exception):
                            stop_fn(w.name)
                            stopped += 1
                self._send_json({"status": "ok", "stopped": stopped})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/workers/resume":
            from ayris.gui.widgets.resource_monitor import active_worker_control

            ctrl = active_worker_control()
            if ctrl is None:
                self._send_json(
                    {"status": "error", "error": "Диспетчер воркеров недоступен"}, status=503
                )
                return
            start_fn = getattr(ctrl, "start", None)
            if not callable(start_fn):
                self._send_json(
                    {"status": "error", "error": "Запуск воркеров не поддерживается"}, status=501
                )
                return
            started = 0
            try:
                for w in ctrl.status():
                    if not getattr(w, "alive", False):
                        with contextlib.suppress(Exception):
                            start_fn(w.name)
                            started += 1
                self._send_json({"status": "ok", "started": started})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/run":
            text = str(body.get("text", "")).strip()
            dry_run = bool(body.get("dry_run", False))
            if not text:
                self._send_json({"status": "error", "error": "Введите текст команды"}, status=400)
                return
            if not dry_run:
                signals.command_requested.emit(text, "")
                self._send_json({"status": "ok", "dry_run": False, "text": text})
                return
            try:
                from ayris.gui.tabs.devtools import active_devtools_services

                dt_services = active_devtools_services()
                pipeline = dt_services.pipeline if dt_services is not None else None
                if pipeline is None:
                    self._send_json(
                        {"status": "error", "error": "Пайплайн недоступен для сухого прогона"},
                        status=503,
                    )
                    return
                res_obj = pipeline.run_text(text, execute=False)
                self._send_json(
                    {
                        "status": "ok",
                        "dry_run": True,
                        "result": str(
                            res_obj.outcome.value
                            if hasattr(res_obj.outcome, "value")
                            else res_obj.outcome
                        ),
                        "intent": str(getattr(res_obj, "intent", "") or ""),
                        "reply": str(getattr(res_obj, "reply", "") or ""),
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/set-mode":
            mode = str(body.get("mode", "")).strip()
            if mode:
                signals.mode_requested.emit(mode)
            self._send_json({"status": "ok"})
            return

        if path == "/api/switch-profile":
            name = str(body.get("name", "")).strip()
            if name:
                signals.profile_requested.emit(name)
            self._send_json({"status": "ok"})
            return

        if path == "/api/voice/endpoint-retry":
            from ayris.audio.endpoint_runtime import endpoint_status
            from ayris.gui.widgets import active_worker_control

            if window is None:
                self._send_json({"status": "error", "error": "Настройки недоступны"}, status=503)
            else:
                self._send_json(
                    endpoint_status(
                        window._manager.settings.voice.audio_input,
                        active_worker_control(),
                        retry=True,
                    )
                )
            return

        if path == "/api/update-setting":
            from ayris.audio.endpoint_runtime import ENDPOINT_PATHS, endpoint_values
            from ayris.core.config import SttConfig
            from ayris.core.errors import ConfigError
            from ayris.nlu.llm.connections import CONNECTION_FIELDS, edit_connection

            setting_path = str(body.get("path", "")).strip()
            setting_val: object = body.get("value")
            is_endpoint = setting_path in ENDPOINT_PATHS
            stt_field = setting_path.removeprefix("voice.stt.")
            is_stt = setting_path.startswith("voice.stt.") and stt_field in SttConfig.model_fields
            ai_field = setting_path.removeprefix("ai.")
            is_connection = setting_path.startswith("ai.") and ai_field in CONNECTION_FIELDS
            confirmed_settings = {
                "ai.agent_mode",
                "ai.agent_max_steps",
                "general.show_splash",
                "voice.audio_input.device",
                "voice.audio_input.vad_threshold",
                "voice.tts.output_device",
                "voice.wake.phrases",
            }
            if is_endpoint or is_stt or is_connection or setting_path in confirmed_settings:
                if window is None:
                    self._send_json(
                        {"status": "error", "error": "Настройки недоступны"}, status=503
                    )
                    return
                if setting_path == "voice.stt.mode" and str(setting_val).lower() == "cloud":
                    setting_val = "online"
                if setting_path == "ai.credential_ref":
                    from ayris.core.secrets import is_valid_ref

                    if not isinstance(setting_val, str) or (
                        setting_val and not is_valid_ref(setting_val)
                    ):
                        self._send_json(
                            {
                                "status": "error",
                                "error": "Укажите короткое латинское имя записи, например yandex.",
                            },
                            status=400,
                        )
                        return
                manager = window._manager
                http_status = 200
                payload: dict[str, Any]
                try:
                    if is_connection:
                        from ayris.core.secrets import get_secrets

                        if not isinstance(setting_val, str):
                            raise ConfigError("invalid LLM setting", user_message="Введите текст.")
                        default_model = body.get("default_model", "")
                        edit_connection(
                            manager,
                            ai_field,
                            setting_val,
                            get_secrets(),
                            default_model=default_model if isinstance(default_model, str) else "",
                        )
                    else:
                        manager.apply({setting_path: setting_val})
                except ConfigError as exc:
                    payload = {"status": "error", "error": exc.user_message}
                    http_status = 400
                else:
                    payload = {
                        "status": "ok",
                        "pending_restarts": [s.value for s in manager.pending_restarts],
                    }
                if is_endpoint:
                    payload["saved"] = endpoint_values(manager.settings.voice.audio_input)
                if is_stt and http_status == 200:
                    payload["value"] = getattr(manager.settings.voice.stt, stt_field)
                if is_connection and http_status == 200:
                    payload["ai"] = _ai_connection_state(manager.settings.ai, get_secrets())
                    payload["value"] = payload["ai"][ai_field]
                elif setting_path in confirmed_settings and http_status == 200:
                    value: Any = manager.settings.model_dump(mode="json")
                    for part in setting_path.split("."):
                        value = value[part]
                    payload["value"] = value
                self._send_json(payload, status=http_status)
                return
            pending_scopes: list[str] = []
            if setting_path:
                signals.setting_update_requested.emit(setting_path, setting_val)
                if window is not None and hasattr(window, "_manager"):
                    with contextlib.suppress(Exception):
                        pending_scopes = [
                            s.value for s in getattr(window._manager, "pending_restarts", set())
                        ]
            self._send_json({"status": "ok", "pending_restarts": pending_scopes})
            return

        if path == "/api/system/open-url":
            url = str(body.get("url", "")).strip()
            if url.startswith(("http://", "https://")):
                import webbrowser

                try:
                    from PySide6.QtCore import QUrl
                    from PySide6.QtGui import QDesktopServices

                    opened = QDesktopServices.openUrl(QUrl(url))
                except Exception:
                    opened = False
                if not opened:
                    try:
                        opened = webbrowser.open(url)
                    except Exception:
                        opened = False
                self._send_json({"status": "ok" if opened else "error", "opened": opened})
            else:
                self._send_json({"status": "error", "error": "Invalid URL"}, status=400)
            return

        if path == "/api/window-action":
            action = str(body.get("action", "")).strip()
            if action:
                signals.window_action_requested.emit(action)
            self._send_json({"status": "ok"})
            return

        if path == "/api/profiles/switch":
            prof_name = str(body.get("name", "")).strip()
            pm = _get_pm(window)
            if not prof_name or pm is None:
                self._send_json({"status": "error", "error": "Профиль не найден"}, status=400)
                return
            target_prof = next((pr for pr in pm.list_all() if pr.name == prof_name), None)
            if target_prof is None:
                self._send_json(
                    {"status": "error", "error": f"Профиль {prof_name} не найден"}, status=404
                )
                return
            try:
                pm.switch(target_prof)
                if window is not None:
                    if getattr(window, "_switch_profile", None) is not None:
                        window._switch_profile(target_prof)
                    window._current_profile_name = target_prof.name
                signals.profile_requested.emit(target_prof.name)
                self._send_json({"status": "ok", "active": target_prof.name})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/create":
            name = str(body.get("name", "")).strip()
            if not name:
                self._send_json({"status": "error", "error": "Имя профиля не указано"}, status=400)
                return
            pm = _get_pm(window)
            if pm is None:
                self._send_json(
                    {"status": "error", "error": "Менеджер профилей недоступен"}, status=503
                )
                return
            try:
                created = pm.create(name)
                self._send_json(
                    {"status": "ok", "profile": {"id": created.id, "name": created.name}}
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/rename":
            prof_name = str(body.get("name", "")).strip()
            new_name = str(body.get("new_name", "")).strip()
            if not prof_name or not new_name:
                self._send_json({"status": "error", "error": "Укажите имя и новое имя"}, status=400)
                return
            pm = _get_pm(window)
            if pm is None:
                self._send_json(
                    {"status": "error", "error": "Менеджер профилей недоступен"}, status=503
                )
                return
            target_prof = next((pr for pr in pm.list_all() if pr.name == prof_name), None)
            if target_prof is None:
                self._send_json(
                    {"status": "error", "error": f"Профиль {prof_name} не найден"}, status=404
                )
                return
            try:
                pm.rename(target_prof, new_name)
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/duplicate":
            prof_name = str(body.get("name", "")).strip()
            pm = _get_pm(window)
            if pm is None:
                self._send_json(
                    {"status": "error", "error": "Менеджер профилей недоступен"}, status=503
                )
                return
            target_prof = next((pr for pr in pm.list_all() if pr.name == prof_name), None)
            if target_prof is None:
                self._send_json(
                    {"status": "error", "error": f"Профиль {prof_name} не найден"}, status=404
                )
                return
            try:
                dup = pm.copy(target_prof)
                self._send_json({"status": "ok", "profile": {"id": dup.id, "name": dup.name}})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/delete":
            prof_name = str(body.get("name", "")).strip()
            pm = _get_pm(window)
            if pm is None:
                self._send_json(
                    {"status": "error", "error": "Менеджер профилей недоступен"}, status=503
                )
                return
            target_prof = next((pr for pr in pm.list_all() if pr.name == prof_name), None)
            if target_prof is None:
                self._send_json(
                    {"status": "error", "error": f"Профиль {prof_name} не найден"}, status=404
                )
                return
            if target_prof.is_active:
                self._send_json(
                    {"status": "error", "error": "Нельзя удалить активный профиль"}, status=400
                )
                return
            try:
                pm.delete(target_prof)
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/backup":
            pm = _get_pm(window)
            if pm is None:
                self._send_json(
                    {"status": "error", "error": "Менеджер профилей недоступен"}, status=503
                )
                return
            try:
                dest = pm.backup(reason="manual")
                self._send_json({"status": "ok", "path": str(dest), "filename": dest.name})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/restore-backup":
            filename = Path(str(body.get("filename", "")).strip()).name
            pm = _get_pm(window)
            if pm is None or not filename:
                self._send_json(
                    {"status": "error", "error": "Укажите имя файла бэкапа"}, status=400
                )
                return
            dest = pm.backups_dir / filename
            if not dest.is_file():
                self._send_json(
                    {"status": "error", "error": f"Файл {filename} не найден"}, status=404
                )
                return
            try:
                from ayris.core.portable_profile import ConflictPolicy

                pm.reset(backup=True)
                pm.import_bundle(
                    dest, policy=ConflictPolicy.OVERWRITE, backup=False, apply_config=False
                )
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/delete-backup":
            filename = Path(str(body.get("filename", "")).strip()).name
            pm = _get_pm(window)
            if pm is None or not filename:
                self._send_json(
                    {"status": "error", "error": "Укажите имя файла бэкапа"}, status=400
                )
                return
            dest = pm.backups_dir / filename
            try:
                dest.unlink(missing_ok=True)
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/import":
            archive_raw = str(body.get("path", "")).strip()
            if not archive_raw:
                signals.import_profile_requested.emit()
                self._send_json({"status": "ok", "dialog": True})
                return
            pm = _get_pm(window)
            if pm is None:
                self._send_json(
                    {"status": "error", "error": "Менеджер профилей недоступен"}, status=503
                )
                return
            archive = Path(archive_raw)
            if not archive.is_file():
                self._send_json({"status": "error", "error": "Файл архива не найден"}, status=404)
                return
            try:
                from ayris.core.portable_profile import ConflictPolicy

                import_report = pm.import_bundle(
                    archive, policy=ConflictPolicy.RENAME, backup=True, apply_config=False
                )
                self._send_json(
                    {"status": "ok", "imported": getattr(import_report, "imported_commands", 0)}
                )
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/profiles/export":
            if body.get("native"):
                signals.export_profile_requested.emit()
                self._send_json({"status": "ok", "dialog": True})
                return
            pm = _get_pm(window)
            if pm is None:
                self._send_json(
                    {"status": "error", "error": "Менеджер профилей недоступен"}, status=503
                )
                return
            try:
                dest = pm.backup(reason="export")
                self._send_json({"status": "ok", "path": str(dest), "filename": dest.name})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/log-level":
            level = str(body.get("level", "INFO")).upper()
            try:
                from ayris.utils.logger import set_level

                set_level(level)
                if window is not None and getattr(window, "_manager", None) is not None:
                    window._manager.apply({"general.log_level": level})
                self._send_json({"status": "ok", "level": level})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/module-level":
            module = str(body.get("module", "")).strip()
            level = str(body.get("level", "DEBUG")).upper()
            if not module:
                self._send_json({"status": "error", "error": "Укажите имя модуля"}, status=400)
                return
            try:
                from ayris.utils.logger import set_module_level

                set_module_level(module, level)
                self._send_json({"status": "ok", "module": module, "level": level})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/module-reset":
            module = str(body.get("module", "")).strip()
            if not module:
                self._send_json({"status": "error", "error": "Укажите имя модуля"}, status=400)
                return
            try:
                from ayris.utils.logger import reset_module_level

                reset_module_level(module)
                self._send_json({"status": "ok", "module": module})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/devtools/repl":
            code = str(body.get("code", "")).strip()
            if not code:
                self._send_json({"status": "ok", "output": ""})
                return
            try:
                import io
                from contextlib import redirect_stderr, redirect_stdout

                from ayris.gui.tabs.devtools import active_devtools_services

                srv = active_devtools_services()
                ns = srv.repl_namespace if srv else {"window": window}
                buf = io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    try:
                        res = eval(code, ns)
                        if res is not None:
                            buf.write(f"{res!r}\n")
                    except SyntaxError:
                        exec(code, ns)
                out = buf.getvalue().strip()
                self._send_json({"status": "ok", "output": out or "Выполнено успешно"})
            except Exception as e:
                self._send_json({"status": "error", "output": f"Ошибка: {e}"})
            return

        if path == "/api/updates/check":
            from ayris import __version__
            from ayris.gui.tabs.updates import (
                check_github_release,
                cleanup_stale_update_files,
                is_newer,
            )

            cleanup_stale_update_files()
            channel = str(body.get("channel") or "").strip().lower()
            if not channel and window is not None:
                with contextlib.suppress(Exception):
                    channel = str(window._manager.settings.updates.channel).strip().lower()
            if channel not in ("stable", "beta"):
                channel = "stable"
            try:
                release = check_github_release(channel=channel)
            except (OSError, ValueError):
                _log.warning("Не удалось проверить релизы Ayris", exc_info=True)
                self._send_json(
                    {
                        "error": "Не удалось проверить обновления на GitHub",
                        "current_version": __version__,
                    },
                    status=502,
                )
                return
            result: dict[str, Any] = {
                "current_version": __version__,
                "channel": channel,
                "status": "no_releases",
            }
            if release is not None:
                has_upd = is_newer(release.version, __version__)
                result.update(
                    status="ok",
                    latest_version=release.version,
                    has_update=has_upd,
                    prerelease=release.prerelease,
                    release_date=release.published_at,
                    notes=release.notes,
                    release_url=release.url,
                    download_url=release.download_url,
                    asset_name=release.asset_name,
                    asset_size=release.asset_size,
                )
                with _UPDATE_LOCK:
                    _UPDATE_STATE["latest_version"] = release.version
                    _UPDATE_STATE["has_update"] = has_upd
            self._send_json(result)
            return

        if path == "/api/updates/install":
            import sys as _sys

            from ayris import __version__
            from ayris.gui.tabs.updates import (
                check_github_release,
                download_update_installer,
                is_newer,
                launch_installer_and_cleanup,
            )

            with _UPDATE_LOCK:
                if _UPDATE_STATE["state"] in ("downloading", "verifying", "installing"):
                    self._send_json({"status": "busy", **_UPDATE_STATE}, status=409)
                    return
                _UPDATE_STATE.update(
                    state="downloading",
                    percent=0,
                    downloaded=0,
                    total=0,
                    error="",
                )

            channel = str(body.get("channel") or "").strip().lower()
            if not channel and window is not None:
                with contextlib.suppress(Exception):
                    channel = str(window._manager.settings.updates.channel).strip().lower()
            if channel not in ("stable", "beta"):
                channel = "stable"

            def _run_install() -> None:
                try:
                    release = check_github_release(channel=channel)
                    if release is None or not is_newer(release.version, __version__):
                        raise ValueError("Новых версий для установки не найдено.")
                    if not release.download_url:
                        raise ValueError("В релизе нет файла установщика (.exe).")

                    def _progress(dl: int, tot: int, phase: str) -> None:
                        pct = int(dl * 100 / tot) if tot > 0 else 0
                        with _UPDATE_LOCK:
                            _UPDATE_STATE.update(
                                state=phase,
                                downloaded=dl,
                                total=tot,
                                percent=max(0, min(100, pct)),
                            )

                    installer = download_update_installer(release, on_progress=_progress)
                    with _UPDATE_LOCK:
                        _UPDATE_STATE.update(state="installing", percent=100)
                    relaunch = Path(_sys.executable) if getattr(_sys, "frozen", False) else None
                    launch_installer_and_cleanup(installer, relaunch_exe=relaunch)
                    if signals is not None:
                        signals.window_action_requested.emit("exit")
                except Exception as exc:
                    _log.warning("Не удалось установить обновление Ayris", exc_info=True)
                    with _UPDATE_LOCK:
                        _UPDATE_STATE.update(state="error", error=str(exc))

            threading.Thread(target=_run_install, daemon=True, name="ayris-self-update").start()
            self._send_json({"status": "started"})
            return

        if path == "/api/models/download":
            model_id = str(body.get("model_id", "")).strip()
            if not model_id:
                self._send_json({"status": "error", "error": "Укажите model_id"}, status=400)
                return
            try:
                from ayris.gui.tabs.updates import _default_backend

                b = _default_backend(getattr(window, "_bus", None))
                b.start_download(model_id)
                self._send_json({"status": "ok", "model_id": model_id})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/models/cancel-download":
            model_id = str(body.get("model_id", "")).strip()
            if not model_id:
                self._send_json({"status": "error", "error": "Укажите model_id"}, status=400)
                return
            try:
                from ayris.gui.tabs.updates import _default_backend

                b = _default_backend(getattr(window, "_bus", None))
                b.cancel_download(model_id)
                self._send_json({"status": "ok", "model_id": model_id})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/models/verify":
            model_id = str(body.get("model_id", "")).strip()
            try:
                from ayris.gui.tabs.updates import _default_backend

                b = _default_backend(getattr(window, "_bus", None))
                rec = next(
                    (
                        r
                        for r in b.installed()
                        if r.catalog_id == model_id or r.name == model_id or str(r.id) == model_id
                    ),
                    None,
                )
                if rec is None:
                    self._send_json(
                        {"status": "error", "error": f"Модель {model_id} не установлена"},
                        status=404,
                    )
                    return
                rep = b.verify(rec, full=True)
                self._send_json({"status": "ok", "valid": rep.ok, "detail": rep.detail})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/models/delete":
            model_id = str(body.get("model_id", "")).strip()
            try:
                from ayris.gui.tabs.updates import _default_backend

                b = _default_backend(getattr(window, "_bus", None))
                rec = next(
                    (
                        r
                        for r in b.installed()
                        if r.catalog_id == model_id or r.name == model_id or str(r.id) == model_id
                    ),
                    None,
                )
                if rec is None:
                    self._send_json(
                        {"status": "error", "error": f"Модель {model_id} не найдена"},
                        status=404,
                    )
                    return
                b.remove(rec, force=True)
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/models/set-active":
            model_id = str(body.get("model_id", "")).strip()
            try:
                from ayris.gui.tabs.updates import _default_backend

                b = _default_backend(getattr(window, "_bus", None))
                rec = next(
                    (
                        r
                        for r in b.installed()
                        if r.catalog_id == model_id or r.name == model_id or str(r.id) == model_id
                    ),
                    None,
                )
                if rec is None:
                    self._send_json(
                        {"status": "error", "error": f"Модель {model_id} не найдена"},
                        status=404,
                    )
                    return
                b.set_active(rec)
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/hotkeys/assign-system":
            field = str(body.get("field", "")).strip()
            combo = str(body.get("combo", "")).strip()
            if not field or not combo:
                self._send_json(
                    {"status": "error", "error": "field and combo are required"}, status=400
                )
                return
            try:
                from ayris.utils.hotkeys import parse_hotkey

                canonical = str(parse_hotkey(combo))
                if window is not None and getattr(window, "_manager", None) is not None:
                    window._manager.apply({f"hotkeys.{field}": canonical})
                self._send_json({"status": "ok", "field": field, "combo": canonical})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=400)
            return

        if path == "/api/hotkeys/assign-command":
            cmd_id_val = body.get("command_id")
            combo = str(body.get("combo", "")).strip()
            if cmd_id_val is None or not combo:
                self._send_json(
                    {"status": "error", "error": "command_id and combo are required"}, status=400
                )
                return
            pm = _get_pm(window)
            if pm is None or pm.active is None or pm.active.id is None:
                self._send_json({"status": "error", "error": "Repository unavailable"}, status=503)
                return
            try:
                import dataclasses

                from ayris.core.events import CommandsChanged
                from ayris.core.models import Trigger, TriggerType
                from ayris.utils.hotkeys import parse_hotkey

                cmd_id = int(cmd_id_val)
                target_cmd = pm.repositories.commands.get(cmd_id)
                if target_cmd is None:
                    self._send_json({"status": "error", "error": "Command not found"}, status=404)
                    return
                canonical = str(parse_hotkey(combo))
                triggers = pm.repositories.triggers.list_for_command(cmd_id)
                hk_trig = next((t for t in triggers if t.type == TriggerType.HOTKEY), None)
                if hk_trig is not None:
                    pm.repositories.triggers.update(
                        dataclasses.replace(hk_trig, payload={"combo": canonical, "enabled": True})
                    )
                else:
                    pm.repositories.triggers.add(
                        Trigger(
                            command_id=cmd_id,
                            type=TriggerType.HOTKEY,
                            payload={"combo": canonical, "enabled": True},
                        )
                    )
                bus = getattr(window, "_bus", None)
                if bus is not None:
                    bus.publish(CommandsChanged(command_id=cmd_id))
                self._send_json({"status": "ok", "command_id": cmd_id, "combo": canonical})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=400)
            return

        if path == "/api/hotkeys/clear-command":
            cmd_id_val = body.get("command_id")
            if cmd_id_val is None:
                self._send_json({"status": "error", "error": "command_id is required"}, status=400)
                return
            pm = _get_pm(window)
            if pm is None or pm.active is None or pm.active.id is None:
                self._send_json({"status": "error", "error": "Repository unavailable"}, status=503)
                return
            try:
                from ayris.core.events import CommandsChanged
                from ayris.core.models import TriggerType

                cmd_id = int(cmd_id_val)
                triggers = pm.repositories.triggers.list_for_command(cmd_id)
                for t in triggers:
                    if t.type == TriggerType.HOTKEY and t.id is not None:
                        pm.repositories.triggers.delete(t.id)
                bus = getattr(window, "_bus", None)
                if bus is not None:
                    bus.publish(CommandsChanged(command_id=cmd_id))
                self._send_json({"status": "ok", "command_id": cmd_id})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=400)
            return

        if path == "/api/hotkeys/reset":
            try:
                from ayris.core.config import HotkeysConfig
                from ayris.gui.widgets.hotkey_table import SYSTEM_HOTKEY_SPECS

                hk_defaults = HotkeysConfig()
                values = {
                    f"hotkeys.{spec.field}": getattr(hk_defaults, spec.field, "")
                    for spec in SYSTEM_HOTKEY_SPECS
                }
                if window is not None and getattr(window, "_manager", None) is not None:
                    window._manager.apply(values)
                self._send_json({"status": "ok", "values": values})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/create":
            cmd_name = str(body.get("name", "Новая команда")).strip()
            pm = _get_pm(window)
            if pm is None or pm.active is None or pm.active.id is None:
                self._send_json(
                    {"status": "error", "error": "Активный профиль не найден"}, status=503
                )
                return
            try:
                from ayris.core.models import Command

                new_cmd = Command(profile_id=pm.active.id, name=cmd_name)
                cmd = pm.repositories.commands.create(new_cmd)
                self._send_json({"status": "ok", "id": cmd.id, "name": cmd.name})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/create-folder":
            folder_name = str(body.get("name", "")).strip()
            if not folder_name:
                self._send_json({"status": "error", "error": "Введите название папки"}, status=400)
                return
            pm = _get_pm(window)
            if pm is None or pm.active is None or pm.active.id is None:
                self._send_json(
                    {"status": "error", "error": "Активный профиль не найден"}, status=503
                )
                return
            try:
                from ayris.core.models import CommandFolder

                folder = pm.repositories.folders.create(
                    CommandFolder(profile_id=pm.active.id, name=folder_name)
                )
                self._send_json({"status": "ok", "id": folder.id, "name": folder.name})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/import":
            pm = _get_pm(window)
            if pm is None or pm.active is None or pm.active.id is None:
                self._send_json(
                    {"status": "error", "error": "Активный профиль не найден"}, status=503
                )
                return
            raw_items: list[dict[str, Any]] = []
            if isinstance(body.get("commands"), list):
                raw_items = [x for x in body["commands"] if isinstance(x, dict)]
            elif isinstance(body.get("command"), dict):
                raw_items = [body["command"]]
            elif body.get("name"):
                raw_items = [body]
            if not raw_items:
                self._send_json({"status": "error", "error": "Файл не содержит команд"}, status=400)
                return
            try:
                from ayris.core.events import CommandsChanged
                from ayris.core.models import Command

                imported = 0
                for item in raw_items:
                    cname = str(item.get("name", "")).strip()
                    if not cname:
                        continue
                    tags_raw = item.get("tags")
                    tags_tup = (
                        tuple(str(t).strip() for t in tags_raw if str(t).strip())
                        if isinstance(tags_raw, list)
                        else ()
                    )
                    pm.repositories.commands.create(
                        Command(
                            profile_id=pm.active.id,
                            name=cname,
                            description=str(item.get("description", "") or ""),
                            enabled=bool(item.get("enabled", True)),
                            tags=tags_tup,
                        )
                    )
                    imported += 1
                bus = getattr(window, "_bus", None)
                if bus is not None and imported:
                    bus.publish(CommandsChanged())
                self._send_json({"status": "ok", "imported": imported})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/toggle":
            cmd_id = int(body.get("id", 0))
            is_enabled = bool(body.get("enabled", True))
            pm = _get_pm(window)
            if pm is None:
                self._send_json({"status": "error", "error": "Репозиторий недоступен"}, status=503)
                return
            try:
                pm.repositories.commands.set_enabled(cmd_id, enabled=is_enabled)
                self._send_json({"status": "ok", "id": cmd_id, "enabled": is_enabled})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/delete":
            cmd_id = int(body.get("id", 0))
            pm = _get_pm(window)
            if pm is None:
                self._send_json({"status": "error", "error": "Репозиторий недоступен"}, status=503)
                return
            try:
                pm.repositories.commands.delete(cmd_id)
                self._send_json({"status": "ok", "id": cmd_id})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/rename":
            cmd_id = int(body.get("id", 0))
            new_name = str(body.get("name", "")).strip()
            pm = _get_pm(window)
            if pm is None:
                self._send_json({"status": "error", "error": "Репозиторий недоступен"}, status=503)
                return
            try:
                existing_cmd = pm.repositories.commands.get(cmd_id)
                if existing_cmd is not None:
                    import dataclasses

                    updated_cmd = dataclasses.replace(existing_cmd, name=new_name)
                    pm.repositories.commands.update(updated_cmd)
                    self._send_json({"status": "ok", "id": cmd_id, "name": new_name})
                else:
                    self._send_json({"status": "error", "error": "Команда не найдена"}, status=404)
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/save":
            pm = _get_pm(window)
            if pm is None:
                self._send_json({"status": "error", "error": "Репозиторий недоступен"}, status=503)
                return
            from dataclasses import replace

            from ayris.actions.macros.format_migrations import MacroFormatError
            from ayris.actions.macros.serializer import command_from_rows
            from ayris.core.events import CommandsChanged
            from ayris.core.models import Command, Trigger, TriggerType

            try:
                cmd_id = int(body.get("id") or 0)
                repos = pm.repositories
                with repos.database.transaction():
                    target_cmd = repos.commands.get(cmd_id) if cmd_id else None
                    if cmd_id and target_cmd is None:
                        self._send_json({"error": "Команда не найдена"}, status=404)
                        return
                    if target_cmd is None:
                        active = pm.active
                        if active is None or active.id is None:
                            self._send_json({"error": "Нет активного профиля"}, status=503)
                            return
                        target_cmd = Command(profile_id=active.id, name="")
                    actions = body.get("actions", list(target_cmd.actions))
                    if not isinstance(actions, list) or not all(
                        isinstance(action, dict) for action in actions
                    ):
                        raise ValueError("Передайте список действий")
                    updated_cmd = replace(
                        target_cmd,
                        name=str(body.get("name", target_cmd.name)).strip(),
                        description=str(body.get("description", target_cmd.description)),
                        enabled=bool(body.get("enabled", target_cmd.enabled)),
                        actions=tuple(actions),
                    )
                    raw_triggers = body.get("triggers", [])
                    if not isinstance(raw_triggers, list) or not all(
                        isinstance(t, dict) and isinstance(t.get("payload", {}), dict)
                        for t in raw_triggers
                    ):
                        raise ValueError("Передайте список триггеров с параметрами")
                    triggers = [
                        Trigger(
                            command_id=cmd_id,
                            type=TriggerType(str(t.get("type", "")).lower()),
                            payload=t.get("payload", {}),
                            fuzzy=bool(t.get("fuzzy", True)),
                            priority=int(t.get("priority", 0)),
                        )
                        for t in raw_triggers
                    ]
                    if "triggers" not in body and cmd_id:
                        triggers = repos.triggers.list_for_command(cmd_id)
                    command_from_rows(updated_cmd, triggers)
                    if cmd_id:
                        repos.commands.update(updated_cmd)
                    else:
                        created_command = repos.commands.create(updated_cmd)
                        assert created_command.id is not None
                        cmd_id = created_command.id
                    if "triggers" in body:
                        repos.triggers.replace_for_command(
                            cmd_id, [replace(t, command_id=cmd_id) for t in triggers]
                        )
                bus = getattr(window, "_bus", None)
                if bus is not None:
                    bus.publish(CommandsChanged(command_id=cmd_id))
                self._send_json({"status": "ok", "id": cmd_id, "name": updated_cmd.name})
            except (MacroFormatError, ValueError, TypeError) as e:
                self._send_json({"status": "error", "error": str(e)}, status=400)
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        if path == "/api/commands/test":
            from pydantic import ValidationError

            from ayris.actions.macros.format_migrations import MacroFormatError
            from ayris.actions.macros.serializer import command_from_snapshot
            from ayris.actions.macros.validator import validate_command
            from ayris.actions.registry import ActionRegistry
            from ayris.gui.tabs.devtools import active_devtools_services

            devtools = active_devtools_services()
            registry = devtools.repl_namespace.get("registry") if devtools is not None else None
            if not isinstance(registry, ActionRegistry):
                self._send_json({"error": "Реестр действий недоступен"}, status=503)
                return
            if not all(isinstance(body.get(key), list) for key in ("triggers", "actions")):
                self._send_json({"error": "Передайте триггеры и действия черновика"}, status=400)
                return
            try:
                command = command_from_snapshot(body)
            except ValidationError as exc:
                self._send_json(
                    {
                        "status": "invalid",
                        "problems": [
                            {
                                "path": ".".join(map(str, error["loc"])),
                                "message": error["msg"],
                                "severity": "error",
                            }
                            for error in exc.errors(include_input=False)
                        ],
                    }
                )
                return
            except (MacroFormatError, ValueError, TypeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            validation = validate_command(command, registry=registry)
            self._send_json(
                {
                    "status": "ok" if validation.ok else "invalid",
                    "problems": [
                        {
                            "path": problem.path,
                            "message": problem.message,
                            "severity": problem.severity,
                        }
                        for problem in validation.problems
                    ],
                }
            )
            return

        if path == "/api/dialogs":
            try:
                from ayris.core.paths import get_paths

                dialogs_file = get_paths().root / "dialogs.json"
                if body:
                    retention = 7
                    if window is not None:
                        with contextlib.suppress(Exception):
                            retention = int(
                                getattr(
                                    window._manager.settings.privacy,
                                    "dialog_retention_days",
                                    7,
                                )
                            )
                    body = _prune_dialogs(body, retention)
                    dialogs_file.write_text(
                        json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                self._send_json({"status": "ok"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, status=500)
            return

        self.send_error(404, "Unknown API endpoint")


class ObsidianServer(http.server.ThreadingHTTPServer):
    """Loopback server with reference to the active window and Qt signals."""

    allow_reuse_address = sys.platform != "win32"

    def __init__(
        self,
        server_address: tuple[str, int],
        window: MainWindow | None = None,
        *,
        static_only: bool = False,
    ) -> None:
        self.window = window
        self.static_only = static_only
        self.signals = ObsidianBridgeSignals()
        mockups = executable_dir() / "design" / "mockups"
        handler = functools.partial(_ObsidianHandler, directory=str(mockups))
        super().__init__(server_address, handler)

    def server_bind(self) -> None:
        if sys.platform == "win32":
            # SO_REUSEADDR on Windows can bind over another running listener.
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


_active_server: ObsidianServer | None = None


def ensure_obsidian_server(window: MainWindow | None = None, port: int = 8779) -> ObsidianServer:
    """Ensure the loopback server is running on the given port (default 8779)."""
    global _active_server
    if _active_server is not None:
        if window is not None:
            _active_server.window = window
        return _active_server

    import time

    server: ObsidianServer | None = None
    for attempt in range(5):
        try:
            server = ObsidianServer(("127.0.0.1", port), window=window)
            break
        except OSError:
            if attempt == 4:
                # Fallback to random free port only if all retries failed
                server = ObsidianServer(("127.0.0.1", 0), window=window)
            else:
                time.sleep(0.15)

    if server is None:
        server = ObsidianServer(("127.0.0.1", 0), window=window)

    import threading

    thread = threading.Thread(target=server.serve_forever, daemon=True, name="ObsidianServer")
    thread.start()
    _active_server = server
    return server
