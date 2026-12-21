"""Повторяемые локальные пробы и отчёт baseline; без доступа к живому микрофону.

Файловые пробы работают только в TemporaryDirectory. Воспроизведение WAV здесь
означает подачу буфера в STT, а не в колонки. Активный профиль не перенастраивается.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ayris.core.baseline_metrics import distribution, summarize_runs, trace_intervals, word_errors
from ayris.core.models import ExecutionResult
from ayris.core.pipeline_trace import PipelineTrace

SCHEMA = 1


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_catalogue(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    rows: list[dict[str, Any]] = data.get("scenarios", [])
    if data.get("schema") != SCHEMA or not 45 <= len(rows) <= 60:
        raise ValueError("нужен каталог schema=1, примерно 50 сценариев")
    seen = set()
    for row in rows:
        if not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("id", "category", "setup", "phrase", "expected", "observe", "reset")
        ):
            raise ValueError("в сценарии не хватает начальных условий, результата или сброса")
        if not re.fullmatch(r"[A-Z][0-9]{2}", row["id"]) or row["id"] in seen:
            raise ValueError("ID сценариев должны быть уникальными")
        seen.add(row["id"])
    return rows


def environment(root: Path, *, capture: bool = False) -> dict[str, Any]:
    """Версии/оборудование без имени пользователя, hostname, ключей и config.toml."""
    import psutil

    versions: dict[str, str | None] = {}
    for package in ("ayris", "numpy", "onnxruntime", "onnx-asr", "vosk", "sounddevice", "PySide6"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    # В dirty tree один HEAD недостаточен для повторения измерений.
    source = {
        p.relative_to(root).as_posix(): file_hash(p)
        for p in sorted((root / "src" / "ayris").rglob("*.py"))
    }
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "git_head": git.stdout.strip() if git.returncode == 0 else None,
        "source_sha256": fingerprint(source),
        "source_files": source,
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_bytes": psutil.virtual_memory().total,
        "versions": versions,
        "clock": "perf_counter_ns",
        "clock_resolution_s": time.get_clock_info("perf_counter").resolution,
        "source_scope": "collector_disk_not_loaded_app" if capture else "measured_components_disk",
        "audio_hardware": "requires_trial_annotation" if capture else "not_exercised",
        "network": "requires_trial_annotation" if capture else "not_exercised",
        "profile": "unknown_running_app" if capture else "temporary_data_only",
        "mode": "requires_trial_annotation" if capture else "isolated_components",
        "active_models_changed": False,
    }


def make_run(
    scenario: str,
    evidence: str,
    temperature: str,
    config_id: str,
    scope: str,
    trace: PipelineTrace,
    observation: Mapping[str, Any],
    *,
    repeat: int = 0,
) -> dict[str, Any]:
    measurement = trace.measurement()
    intervals = trace_intervals(measurement)
    return {
        "scenario_id": scenario,
        "evidence": evidence,
        "temperature": temperature,
        "config_id": config_id,
        "scope": scope,
        "repeat": repeat,
        "trace": measurement,
        "metrics_ms": intervals.metrics_ms,
        "attempts": list(intervals.attempts),
        "warnings": list(intervals.warnings),
        "observation": dict(observation),
    }


def local_file_runs(repeats: int, config_id: str) -> list[dict[str, Any]]:
    """W07–W11: реальный реестр/файлы, независимая проверка результата через pathlib."""
    from ayris.actions.registry import ActionRegistry
    from ayris.actions.system import files
    from ayris.core.config import FilesActionsConfig
    from ayris.core.events import EventBus

    output = []
    registry = ActionRegistry(
        bus=EventBus(), audit_enabled=lambda: False, is_elevated=lambda: False
    )
    for cls in (files.CreateFolder, files.WriteTextFile, files.ReadTextFile, files.CopyFile):
        registry.add(cls)
    previous_config, previous_backend = files._config, files.get_file_system()
    try:
        files.set_file_system(files.RealFileSystem())
        for scenario in ("W07", "W08", "W09", "W10", "W11"):
            for repeat in range(repeats + 1):
                with tempfile.TemporaryDirectory(prefix="ayris-baseline-") as folder:
                    root = Path(folder).resolve()
                    config = FilesActionsConfig(allowed_dirs=[str(root)])

                    def current_config(value: FilesActionsConfig = config) -> FilesActionsConfig:
                        return value

                    files._config = current_config
                    source, target = root / "note.txt", root / "copy.txt"
                    initial = "первая строка\n" if scenario == "W11" else "проверка Айрис"
                    suffix = "вторая строка"
                    if scenario in {"W09", "W10", "W11"}:
                        source.write_text(initial, encoding="utf-8")
                    cases: dict[str, tuple[str, dict[str, Any]]] = {
                        "W07": ("CreateFolder", {"path": str(root / "baseline")}),
                        "W08": ("WriteTextFile", {"path": str(source), "text": initial}),
                        "W09": ("ReadTextFile", {"path": str(source)}),
                        "W10": ("CopyFile", {"source": str(source), "destination": str(target)}),
                        "W11": (
                            "WriteTextFile",
                            {"path": str(source), "text": suffix, "append": True},
                        ),
                    }
                    action, params = cases[scenario]
                    trace = PipelineTrace(uuid.uuid4().hex)
                    success = False
                    try:
                        result = registry.execute(action, params, request_id=trace.session_id)
                        if scenario == "W07":
                            success = (root / "baseline").is_dir()
                        elif scenario == "W09":
                            success = (
                                result.value == initial
                                and source.read_text(encoding="utf-8") == initial
                            )
                        elif scenario == "W10":
                            success = (
                                source.read_bytes() == target.read_bytes()
                                and source.read_text(encoding="utf-8") == initial
                            )
                        else:
                            success = source.read_text(encoding="utf-8") == (
                                initial + suffix if scenario == "W11" else initial
                            )
                        if success:
                            trace.mark("effect_observed", ok=True)
                    except Exception:
                        trace.outcome = ExecutionResult.ERROR
                    if not success:
                        trace.outcome = ExecutionResult.ERROR
                    trace.finish()
                    output.append(
                        make_run(
                            scenario,
                            "local_effect",
                            "cold" if repeat == 0 else "warm",
                            config_id,
                            "registry_to_file_observation",
                            trace,
                            {"success": success},
                            repeat=repeat,
                        )
                    )
    finally:
        files._config = previous_config
        files.set_file_system(previous_backend)
        registry.shutdown()
    return output


def mock_route_runs(repeats: int, config_id: str) -> list[dict[str, Any]]:
    """Текстовый путь Q05, без STT, TTS, аккаунтов и действий рабочего стола."""
    from ayris.core.config import Settings
    from ayris.core.events import EventBus
    from ayris.core.pipeline import Pipeline
    from ayris.core.pipeline_states import ManualScheduler
    from ayris.nlu.quick_replies import QuickReplies

    settings = Settings.model_validate(
        {
            "ai": {"free_chat": False, "llm_understanding": False, "fallback_to_llm": False},
            "voice": {"wake": {"continue_listening": False}},
            "privacy": {"store_history": False, "record_transcript": False},
        }
    )
    output = []
    for address in ("Айрис", "Айлис", "Хайрис"):
        pipeline = Pipeline(
            EventBus(),
            settings=settings,
            scheduler=ManualScheduler(),
            quick_replies=QuickReplies(entries={"помурчи": "Мур-мур-мур."}),
        )
        try:
            for repeat in range(repeats + 1):
                result = pipeline.run_text(f"{address}, помурчи")
                measurement = pipeline.measurements()[-1]
                parsed = trace_intervals(measurement)
                output.append(
                    {
                        "scenario_id": "Q05",
                        "evidence": "mock",
                        "temperature": "cold" if repeat == 0 else "warm",
                        "config_id": config_id,
                        "scope": f"text_quick_reply_{address}",
                        "repeat": repeat,
                        "trace": measurement,
                        "metrics_ms": parsed.metrics_ms,
                        "attempts": list(parsed.attempts),
                        "warnings": list(parsed.warnings),
                        "observation": {
                            "success": result.ok
                            and result.intent == "quick_reply"
                            and result.spoken == "Мур-мур-мур."
                        },
                    }
                )
        finally:
            pipeline.close()
    return output


def replay_runs(
    manifest: Path,
    engine_name: str,
    model: Path,
    repeats: int,
    config_id: str,
    catalogue_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Явно указанные записи; один cold load + повторы warm для каждого клипа.

    Cold означает новый экземпляр движка, а не очищенный файловый кеш ОС и не
    старт приложения. Точность — WER/exact; успешность команды здесь неизвестна.
    """
    from ayris.audio.stt.base import AudioBuffer, SttOptions
    from ayris.audio.stt.gigaam_engine import GigaAmEngine
    from ayris.audio.stt.vosk_engine import VoskSttEngine

    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("манифест WAV должен быть непустым списком")
    engine_class = {"gigaam": GigaAmEngine, "vosk": VoskSttEngine}[engine_name]
    model_files = {
        p.relative_to(model).as_posix(): file_hash(p)
        for p in sorted(model.rglob("*"))
        if p.is_file()
    }
    if not model_files:
        raise ValueError("папка модели пуста")
    details: dict[str, Any] = {
        "engine": engine_name,
        "model_sha256": fingerprint(model_files),
        "model_files": model_files,
        "threads": 1,
        "language": "ru",
        "clips": [],
    }
    output = []
    seen = set()
    clips = []
    for row in rows:
        if (
            row.get("evidence") not in {"synthetic_replay", "recorded_replay"}
            or row.get("scenario_id") not in catalogue_ids
            or not re.fullmatch(r"[a-z0-9_]{1,40}", str(row.get("id", "")))
            or row["id"] in seen
            or not isinstance(row.get("reference"), str)
        ):
            raise ValueError("нужны уникальный id клипа, scenario_id, evidence и reference")
        seen.add(row["id"])
        path = (manifest.parent / row["path"]).resolve()
        audio = AudioBuffer.from_wav(path)
        details["clips"].append(
            {
                "id": row["id"],
                "sha256": file_hash(path),
                "duration_ms": audio.duration_ms,
                "sample_rate": audio.sample_rate,
                "reference_sha256": fingerprint(row["reference"]),
                "evidence": row["evidence"],
            }
        )
        clips.append((row, audio))
    model_config = fingerprint({"config": config_id, "model": details})
    for row, audio in clips:
        engine = engine_class()
        try:
            for repeat in range(repeats + 1):
                trace = PipelineTrace(uuid.uuid4().hex)
                observation: dict[str, Any] = {}
                try:
                    with trace.bound():
                        if repeat == 0:
                            with trace.span("model_load"):
                                engine.load(model, SttOptions(language="ru", threads=1))
                        with trace.segment(repeat + 1):
                            trace.mark("audio_submitted")
                            with trace.span("stt_inference"):
                                result = engine.transcribe(audio)
                            trace.mark("text_ready")
                    observation = word_errors(row["reference"], result.text)
                except Exception as exc:
                    trace.outcome = ExecutionResult.ERROR
                    # Тип, без строки исключения: в ней может быть путь/личный текст.
                    observation = {"error_type": type(exc).__name__}
                trace.finish()
                output.append(
                    make_run(
                        row["scenario_id"],
                        row["evidence"],
                        "cold" if repeat == 0 else "warm",
                        model_config,
                        f"stt_{engine_name}_{row['id']}",
                        trace,
                        observation,
                        repeat=repeat,
                    )
                )
                if trace.outcome is ExecutionResult.ERROR:
                    break
        finally:
            engine.unload()
    details["config_id"] = model_config
    return output, details


def measure_overhead(*, batches: int = 25, per_batch: int = 100) -> dict[str, Any]:
    """Парные батчи on/off, порядок чередуется; это микробенчмарк, не latency речи."""
    values: dict[str, list[float]] = {"enabled_ms": [], "disabled_ms": [], "export_ms": []}
    for batch in range(batches + 1):
        for enabled in (False, True) if batch % 2 else (True, False):
            started = time.perf_counter_ns()
            for _ in range(per_batch):
                trace = PipelineTrace("a" * 32, timing_enabled=enabled)
                with trace.bound():
                    for _ in range(10):
                        with trace.span("stt"):
                            trace.mark("text_ready")
                trace.finish()
            elapsed = (time.perf_counter_ns() - started) / 1e6 / per_batch
            if batch:
                values["enabled_ms" if enabled else "disabled_ms"].append(elapsed)
    # Экспорт отдельно фиксируется на включённой трассе, независимо от порядка пары.
    trace = PipelineTrace("b" * 32)
    for _ in range(30):
        trace.mark("text_ready")
    trace.finish()
    for _ in range(batches):
        started = time.perf_counter_ns()
        for _ in range(per_batch):
            json.dumps(trace.measurement())
        values["export_ms"].append((time.perf_counter_ns() - started) / 1e6 / per_batch)
    return {
        "batches": batches,
        "per_batch": per_batch,
        "marks_per_request": 32,
        "scope": "create_bind_10_spans_10_marks_finish",
        "unit": "ms_per_request",
        "distributions": {k: distribution(v) for k, v in values.items()},
        "paired_overhead_ms": [
            a - b for a, b in zip(values["enabled_ms"], values["disabled_ms"], strict=True)
        ],
        "memory_limit_marks": 512,
        "export_in_request_path": False,
    }


def report_markdown(data: Mapping[str, Any], catalogue: Sequence[Mapping[str, Any]]) -> str:
    groups = summarize_runs(data["runs"])
    env = data["environment"]
    lines = [
        "# Baseline Ayris",
        "",
        f"Дата UTC: {data['environment']['created_utc']}",
        "",
        "Виды доказательства и холодные/тёплые запуски не объединены. "
        "p95 — nearest-rank только при N ≥ 20.",
        "Фактический звук, wake, обрезание начала и ложные активации "
        "требуют размеченного физического опыта.",
        "Приёмка задачи 74 и сравнение со Станцией этим отчётом не подтверждаются.",
        "",
        f"Среда: Python {env.get('python', 'не указан')}; {env.get('os', 'не указана')}; "
        f"CPU {env.get('cpu', 'не указан')}.",
        f"Режим: {data.get('configuration', {}).get('mode', 'не указан')}. "
        f"Источники: `{env.get('source_sha256', 'не указан')}`.",
        f"HEAD: `{env.get('git_head', 'не указан')}`. "
        f"Область версии: {env.get('source_scope', 'не указана')}.",
        "",
        "| Сценарий / область | Доказательство | Запуск | N | Метрика | "
        "Медиана, мс | p95, мс | min…max, мс |",
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    primary = (
        "endpoint_to_effect",
        "endpoint_to_sound",
        "endpoint_to_driver",
        "request_to_effect",
        "request_lifecycle",
        "stt_roundtrip_union",
        "stt_inference_union",
        "model_load_union",
    )
    for group in groups:
        for name in primary:
            metric = group["metrics_ms"].get(name)
            if metric is None:
                continue
            p95 = f"{metric['p95']:.3f}" if metric["p95"] is not None else "—"
            lines.append(
                f"| {group['scenario_id']} / {group['scope']} | {group['evidence']} | "
                f"{group['temperature']} | {metric['n']} | {name} | {metric['median']:.3f} | "
                f"{p95} | {metric['min']:.3f}…{metric['max']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Качество",
            "",
            "| Сценарий / область | Доказательство / запуск | Успех / размечено | WER | Exact |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for group in groups:
        quality = group["quality"]
        success = quality["success"]
        rate = f"{success['count']}/{success['n']}" if success["n"] else "не измерено"
        wer = f"{quality['wer']:.1%}" if quality["wer"] is not None else "—"
        exact = quality["transcript_exact"]
        exact_rate = f"{exact['count']}/{exact['n']}" if exact["n"] else "—"
        lines.append(
            f"| {group['scenario_id']} / {group['scope']} | {group['evidence']} / "
            f"{group['temperature']} | {rate} | {wer} | {exact_rate} |"
        )
    speech_groups = [
        g
        for g in groups
        if g["quality"]["wake_missed"]["n"]
        or g["quality"]["onset_clipped"]["n"]
        or g["quality"]["negative_trials"]
    ]
    if speech_groups:
        lines.extend(
            [
                "",
                "| Сценарий / запуск | Пропуски wake | Обрезанное начало | "
                "Ложные активации/час | Экспозиция, с |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for group in speech_groups:
            quality = group["quality"]
            counts = [
                f"{quality[k]['count']}/{quality[k]['n']}" if quality[k]["n"] else "—"
                for k in ("wake_missed", "onset_clipped")
            ]
            far = quality["false_activations_per_hour"]
            far_text = f"{far:.3f}" if far is not None else "—"
            lines.append(
                f"| {group['scenario_id']} / {group['evidence']} / {group['temperature']} | "
                f"{counts[0]} | {counts[1]} | {far_text} | {quality['negative_exposure_s']} |"
            )
    if data.get("overhead"):
        lines.extend(
            [
                "",
                "## Накладные расходы",
                "",
                "Микробенчмарк: 32 отметки на запрос; экспорт измерен отдельно. "
                "Единица — мс/запрос.",
                "",
                "| Режим | N батчей | Медиана | p95 | min…max |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, metric in data["overhead"]["distributions"].items():
            p95 = f"{metric['p95']:.6f}" if metric["p95"] is not None else "—"
            lines.append(
                f"| {name} | {metric['n']} | {metric['median']:.6f} | {p95} | "
                f"{metric['min']:.6f}…{metric['max']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Покрытие",
            "",
            "| Сценарий | Доступное измерение | Физический путь |",
            "|---|---|---|",
        ]
    )
    for scenario in catalogue:
        selected = [r for r in data["runs"] if r["scenario_id"] == scenario["id"]]
        evidence = ", ".join(sorted({r["evidence"] for r in selected})) or "не измерено"
        physical = (
            "есть наблюдения; см. raw"
            if any(r["evidence"] == "physical" for r in selected)
            else "не измерен"
        )
        lines.append(f"| {scenario['id']} | {evidence} | {physical} |")
    lines.extend(
        [
            "",
            "Сырые значения, предупреждения и конфигурации: raw.json. "
            "Полные групповые распределения: summary.json.",
            "Cold в локальных пробах — первый вызов компонента; файловый кеш ОС не очищался.",
            "Повторы одного синтетического клипа показывают разброс вычисления, "
            "а не разнообразие живой речи.",
            "",
        ]
    )
    return "\n".join(lines)


def save_report(output: Path, data: dict[str, Any], catalogue: Sequence[Mapping[str, Any]]) -> None:
    """Создать новый результат, не перезаписывать прежнюю выборку."""
    if type(data.get("schema")) is not int or data["schema"] != SCHEMA:
        raise ValueError("ожидается raw schema=1")
    # Не доверять старому кешу метрик в raw.json при команде report.
    runs = []
    for row in data["runs"]:
        run = dict(row)
        trace = run.get("trace")
        parsed = trace_intervals(trace) if trace is not None else None
        run.update(
            metrics_ms=parsed.metrics_ms if parsed else {},
            attempts=list(parsed.attempts) if parsed else [],
            warnings=list(parsed.warnings) if parsed else ["request_trace_unavailable"],
        )
        runs.append(run)
    data = {**data, "runs": runs}
    groups = summarize_runs(runs)
    markdown = report_markdown(data, catalogue)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("raw.json", data), ("summary.json", groups)):
        (output / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    (output / "REPORT.md").write_text(markdown, encoding="utf-8")


def capture_measurements(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Принять только числовой экспорт; чужие поля (включая stt_raw) отбросить."""
    from ayris.core.pipeline_trace import TimingMark

    rows = payload.get("measurements")
    if (
        type(payload.get("schema")) is not int
        or payload["schema"] != 1
        or not isinstance(rows, list)
        or len(rows) > 100
    ):
        raise ValueError("неверный экспорт measurements")
    clean = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("неверная трасса")
        trace_intervals(row)
        request_id = row.get("request_id", "")
        if not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-f]{1,64}", request_id):
            raise ValueError("request_id должен быть непрозрачным ID")
        if request_id in seen:
            raise ValueError("повтор request_id в захвате")
        seen.add(request_id)
        marks = [dict(TimingMark.from_json(point).as_json()) for point in row["marks"]]
        outcome = ExecutionResult(row["outcome"])
        dropped = row.get("dropped_marks", 0)
        if type(dropped) is not int or dropped < 0:
            raise ValueError("invalid dropped_marks")
        clean.append(
            {
                "schema": 1,
                "request_id": request_id,
                "clock": "perf_counter_ns",
                "outcome": outcome.value,
                "dropped_marks": dropped,
                "marks": marks,
            }
        )
    return clean


def import_observations(
    capture: Mapping[str, Any], manifest: Mapping[str, Any], catalogue_ids: set[str]
) -> dict[str, Any]:
    """Связать явно размеченный опыт с захватом; пропущенный wake может не иметь trace.

    Физические timestamps принимает только объявленный perf_counter_ns этой же
    загрузки ОС. Внешнюю шкалу сначала калибруют, погрешность сохраняют отдельно.
    Со слов пользователя можно оценить качество, но нельзя получить latency.
    """
    import math

    from ayris.core.baseline_metrics import EVIDENCE, TEMPERATURES
    from ayris.core.pipeline_trace import TimingMark

    if (
        type(manifest.get("schema")) is not int
        or manifest["schema"] != 1
        or not capture.get("capture_id")
        or manifest.get("capture_id") != capture["capture_id"]
    ):
        raise ValueError("разметка должна ссылаться на capture_id этого захвата")
    traces = {t["request_id"]: t for t in capture_measurements(capture)}
    config = manifest.get("configuration")
    if not isinstance(config, dict) or not all(
        config.get(k) for k in ("mode", "models", "conditions")
    ):
        raise ValueError("укажите configuration: mode, models, conditions")
    # Разметка вводится явно; произвольные поля и расшифровки не копируются.
    configuration = {
        k: config[k] for k in ("mode", "models", "conditions", "hardware") if k in config
    }
    config_id = fingerprint(configuration)
    trials = manifest.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("нужен непустой список trials")
    runs, used = [], set()
    for repeat, trial in enumerate(trials):
        if not isinstance(trial, dict):
            raise ValueError("trial должен быть объектом")
        if (
            trial.get("scenario_id") not in catalogue_ids
            or trial.get("evidence") not in EVIDENCE
            or trial.get("temperature") not in TEMPERATURES
        ):
            raise ValueError("неверные scenario_id, evidence или temperature")
        request_id = trial.get("request_id")
        trace = None
        if request_id is not None:
            if request_id not in traces or request_id in used:
                raise ValueError("request_id отсутствует в захвате или размечен дважды")
            used.add(request_id)
            trace = dict(traces[request_id])
            trace["marks"] = list(trace["marks"])
        raw = trial.get("observation", {})
        if not isinstance(raw, dict):
            raise ValueError("observation должен быть объектом")
        observation = {}
        for key in ("success", "wake_missed", "onset_clipped", "transcript_exact"):
            if key in raw:
                if type(raw[key]) is not bool:
                    raise ValueError(f"{key} должен быть bool")
                observation[key] = raw[key]
        for key in ("word_errors", "reference_words", "false_activations"):
            if key in raw:
                if type(raw[key]) is not int or raw[key] < 0:
                    raise ValueError(f"{key} должен быть неотрицательным целым")
                observation[key] = raw[key]
        if "negative_exposure_s" in raw:
            value = raw["negative_exposure_s"]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("negative_exposure_s должен быть конечным и положительным")
            observation["negative_exposure_s"] = value
        if ("false_activations" in observation) != ("negative_exposure_s" in observation):
            raise ValueError("для ложных активаций нужны и счётчик, и длительность")
        observed_marks = trial.get("marks", [])
        if observed_marks:
            calibration = trial.get("calibration", {})
            uncertainty = calibration.get("uncertainty_ms")
            if (
                trace is None
                or trial["evidence"] not in {"physical", "local_effect"}
                or not capture.get("clock_domain")
                or calibration.get("clock_domain") != capture.get("clock_domain")
                or calibration.get("clock") != "perf_counter_ns"
                or calibration.get("method") not in {"same_host", "calibrated"}
                or type(uncertainty) not in (int, float)
                or not math.isfinite(uncertainty)
                or uncertainty < 0
            ):
                raise ValueError("отметкам эффекта/звука нужна trace и калибровка часов")
            observation["timing_uncertainty_ms"] = uncertainty
            observation["clock_method"] = calibration["method"]
            existing = {p["name"] for p in trace["marks"]}
            for point in observed_marks:
                name = point.get("name")
                if name not in {"effect_observed", "first_sound_observed"} or name in existing:
                    raise ValueError("можно добавить по одной отметке эффекта и физического звука")
                if name == "first_sound_observed" and trial["evidence"] != "physical":
                    raise ValueError("звук требует physical evidence")
                validated = TimingMark.from_json(point)
                start = next(
                    (p["at_ns"] for p in trace["marks"] if p["name"] == "request_started"), 0
                )
                if validated.at_ns < start:
                    raise ValueError("наблюдение не может предшествовать запросу")
                trace["marks"].append(dict(validated.as_json()))
                existing.add(name)
        if trial["evidence"] == "user_report" and trace is not None:
            raise ValueError(
                "user_report не даёт инструментальных задержек; request_id оставьте null"
            )
        metrics = trace_intervals(trace) if trace is not None else None
        runs.append(
            {
                "scenario_id": trial["scenario_id"],
                "evidence": trial["evidence"],
                "temperature": trial["temperature"],
                "config_id": config_id,
                "scope": "observed_voice_trial",
                "repeat": repeat,
                "trace": trace,
                "metrics_ms": metrics.metrics_ms if metrics else {},
                "attempts": list(metrics.attempts) if metrics else [],
                "warnings": list(metrics.warnings) if metrics else ["request_trace_unavailable"],
                "observation": observation,
            }
        )
    return {
        "schema": 1,
        "environment": capture["environment"],
        "configuration": configuration,
        "config_id": config_id,
        "capture_id": capture["capture_id"],
        "runs": runs,
    }
