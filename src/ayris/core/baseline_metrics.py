"""Локальные измерения: интервалы одного запроса, статистика и качество речи.

Модуль ничего не записывает и не отправляет. Сырые отметки остаются главным
источником: отсутствующая граница не превращается в нулевую задержку.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from ayris.core.pipeline_trace import TimingMark

P95_MIN_N = 20
EVIDENCE = frozenset(
    {"mock", "synthetic_replay", "recorded_replay", "local_effect", "physical", "user_report"}
)
TEMPERATURES = frozenset({"cold", "warm", "unknown"})


@dataclass(frozen=True)
class Intervals:
    """Результат разбора одного запроса; attempts сохраняет каждый повтор."""

    metrics_ms: dict[str, float]
    attempts: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]


def _union(intervals: Iterable[tuple[int, int]]) -> int:
    total = 0
    end = -1
    for left, right in sorted(intervals):
        total += max(0, right - max(left, end))
        end = max(end, right)
    return total


def _exclusive(outer: Sequence[tuple[int, int]], inner: Sequence[tuple[int, int]]) -> int:
    overlap = [(max(a, c), min(b, d)) for a, b in outer for c, d in inner if max(a, c) < min(b, d)]
    return _union(outer) - _union(overlap)


def trace_intervals(trace: Mapping[str, Any]) -> Intervals:
    """Не складывать вложенные вызовы; попытки привязаны к RPC и поколению.

    ``speech_ended`` — решение VAD; физический конец речи сюда не подставляется.
    ``first_audio_submitted`` — возврат write, а не первый звук в комнате.
    """
    if (
        type(trace.get("schema")) is not int
        or trace["schema"] != 1
        or trace.get("clock") != "perf_counter_ns"
    ):
        raise ValueError("ожидается schema=1, clock=perf_counter_ns")
    marks = trace.get("marks")
    if not isinstance(marks, list) or len(marks) > 512:
        raise ValueError("marks должен содержать не более 512 отметок")
    warnings: list[str] = []
    dropped = trace.get("dropped_marks", 0)
    if type(dropped) is not int or dropped < 0:
        raise ValueError("неверный счётчик dropped_marks")
    if dropped:
        warnings.append("truncated_trace")
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for point in marks:
        if not isinstance(point, dict) or not isinstance(point.get("name"), str):
            raise ValueError("неверная отметка")
        TimingMark.from_json(point)
        by_name[point["name"]].append(point)
    for points in by_name.values():
        points.sort(key=lambda p: p["at_ns"])

    def key(point: Mapping[str, Any]) -> tuple[Any, ...]:
        return tuple(
            point.get(k, default)
            for k, default in (
                ("lane", ""),
                ("rpc_id", 0),
                ("generation", 0),
                ("attempt", 0),
                ("link_id", ""),
                ("segment_id", 0),
            )
        )

    attempts: list[dict[str, Any]] = []
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    metrics: dict[str, float] = {}

    def pair(start_name: str, end_name: str, label: str, *, segment: bool = False) -> None:
        starts: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        ends: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for point in by_name[start_name]:
            starts[("", 0, 0, 0, "", point.get("segment_id", 0)) if segment else key(point)].append(
                point
            )
        for point in by_name[end_name]:
            ends[("", 0, 0, 0, "", point.get("segment_id", 0)) if segment else key(point)].append(
                point
            )
        for identity in sorted(starts.keys() | ends.keys()):
            left, right = starts[identity], ends[identity]
            if len(left) != 1 or len(right) != 1:
                warnings.append(f"unpaired:{label}")
                continue
            a, b = left[0]["at_ns"], right[0]["at_ns"]
            if b < a:
                warnings.append(f"negative:{label}")
                continue
            spans[label].append((a, b))
            attempts.append(
                {
                    "metric": label,
                    "lane": identity[0],
                    "rpc_id": identity[1],
                    "generation": identity[2],
                    "attempt": identity[3],
                    "link_id": identity[4],
                    "segment_id": identity[5],
                    "start_ns": a,
                    "end_ns": b,
                    "ms": (b - a) / 1e6,
                    "ok": right[0].get("ok"),
                }
            )

    for name in (
        "stt",
        "llm",
        "action",
        "action_dispatch",
        "route",
        "tts",
        "model_load",
        "stt_inference",
        "provider_attempt",
        "macro",
        "tts_attempt",
        "tts_model_load",
        "tts_synthesis",
    ):
        pair(f"{name}_start", f"{name}_end", name)
    for start, end, label in (
        ("rpc_submitted", "worker_started", "rpc_queue"),
        ("worker_started", "worker_finished", "worker_service"),
        ("worker_finished", "rpc_received", "rpc_return"),
        ("tts_enqueued", "tts_dequeued", "tts_queue"),
        ("macro_enqueued", "macro_dequeued", "macro_queue"),
        ("action_enqueued", "action_dequeued", "action_queue"),
        ("tts_dequeued", "first_pcm", "tts_first_pcm"),
        ("first_pcm", "first_audio_submitted", "pcm_to_driver"),
        ("first_audio_submitted", "playback_finished", "playback_after_submit"),
    ):
        pair(start, end, label)
    pair("speech_ended", "audio_submitted", "endpoint_to_stt_submit", segment=True)
    pair("audio_submitted", "text_ready", "stt_roundtrip", segment=True)
    for name, intervals in spans.items():
        metrics[f"{name}_union"] = _union(intervals) / 1e6
    if spans.get("route"):
        inner = [
            span
            for name in ("llm", "action_dispatch", "action", "tts", "macro")
            for span in spans[name]
        ]
        metrics["route_exclusive"] = _exclusive(spans["route"], inner) / 1e6

    def delta(start: str, end: str, label: str, *, last: bool = False) -> None:
        if by_name[start] and by_name[end]:
            candidates = by_name[start]
            if start == "speech_ended":
                selected = by_name["command_audio_selected"]
                if selected:
                    segment_id = selected[-1].get("segment_id", 0)
                    candidates = [p for p in candidates if p.get("segment_id", 0) == segment_id]
                elif len(candidates) != 1:
                    warnings.append("ambiguous_command_endpoint")
                    return
                if not candidates:
                    warnings.append("command_endpoint_missing")
                    return
            a = candidates[-1 if start == "speech_ended" else 0]["at_ns"]
            b = by_name[end][-1 if last else 0]["at_ns"]
            if b >= a:
                metrics[label] = (b - a) / 1e6
            else:
                warnings.append(f"negative:{label}")

    for start, end, label in (
        ("request_started", "request_finished", "request_lifecycle"),
        ("speech_ended", "first_audio_submitted", "endpoint_to_driver"),
        ("speech_ended", "first_sound_observed", "endpoint_to_sound"),
        ("speech_ended", "effect_observed", "endpoint_to_effect"),
        ("request_started", "effect_observed", "request_to_effect"),
        ("request_started", "first_sound_observed", "request_to_sound"),
        ("request_started", "first_audio_submitted", "request_to_driver"),
        ("music_command_detected", "effect_observed", "music_detection_to_effect"),
        ("wake", "audio_submitted", "wake_to_stt_submit"),
        ("wake", "speech_started", "wake_to_speech_detection"),
    ):
        delta(start, end, label)
    delta("request_started", "playback_finished", "request_to_playback_end", last=True)
    pair("speech_started", "speech_ended", "detected_speech", segment=True)
    if spans.get("detected_speech"):
        metrics["detected_speech_union"] = _union(spans["detected_speech"]) / 1e6
    # Не объединять TTFT с готовым ответом pool/nonstreaming клиента.
    for point in by_name["first_model_text"]:
        starts = [p for p in by_name["worker_started"] if key(p)[:3] == key(point)[:3]]
        if starts and point["at_ns"] >= starts[0]["at_ns"]:
            name = "model_ttft" if point.get("streaming") is True else "model_first_available_text"
            value = (point["at_ns"] - starts[0]["at_ns"]) / 1e6
            attempts.append(
                {
                    "metric": name,
                    "ms": value,
                    "rpc_id": point.get("rpc_id", 0),
                    "generation": point.get("generation", 0),
                }
            )
            metrics.setdefault(name, value)
    values = [p.get("value_ms") for p in by_name["endpoint_silence"]]
    valid = [
        float(v)
        for v in values
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
    ]
    if valid:
        metrics["endpoint_silence"] = sum(valid)
    if not by_name["request_finished"]:
        warnings.append("request_not_finished")
    if not by_name["first_sound_observed"]:
        warnings.append("physical_sound_unmeasured")
    if not by_name["effect_observed"]:
        warnings.append("effect_unmeasured")
    if any(p.get("ok") is False for p in by_name["macro_result"]):
        warnings.append("macro_failed")
    if any(p.get("ok") is False for p in by_name["action_result"]):
        warnings.append("action_failed")
    return Intervals(metrics, tuple(attempts), tuple(sorted(set(warnings))))


def distribution(values: Iterable[float]) -> dict[str, Any]:
    """Nearest-rank p95 при N>=20; сырые значения сохраняются при любом N."""
    source = list(values)
    if any(type(v) not in (int, float) for v in source):
        raise ValueError("измерения должны быть числами")
    data = [float(v) for v in source]
    if any(not math.isfinite(v) or v < 0 for v in data):
        raise ValueError("измерения должны быть конечными и неотрицательными")
    ordered = sorted(data)
    return {
        "n": len(data),
        "raw": data,
        "median": median(data) if data else None,
        "min": min(data) if data else None,
        "max": max(data) if data else None,
        "p95": ordered[math.ceil(0.95 * len(data)) - 1] if len(data) >= P95_MIN_N else None,
        "p95_min_n": P95_MIN_N,
    }


def word_errors(reference: str, recognized: str) -> dict[str, Any]:
    """WER без записи речи; регистр, ё/е и пунктуация нормализованы.

    Это оценка расшифровки, не акустического wake. Пропуск имени/начала оценивается
    отдельно только при размеченной записи, без догадок по тексту модели.
    """
    a, b = [re.findall(r"\w+", t.casefold().replace("ё", "е")) for t in (reference, recognized)]
    row = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        next_row = [i]
        for j, other in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[j - 1] + 1, row[j - 1] + (word != other)))
        row = next_row
    return {
        "word_errors": row[-1],
        "reference_words": len(a),
        "wer": row[-1] / len(a) if a else None,
        "transcript_exact": a == b,
    }


def quality_summary(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Знаменатель — наблюдения с разметкой, не все запуски подряд."""
    result: dict[str, Any] = {}
    for key in ("success", "wake_missed", "onset_clipped", "transcript_exact"):
        values = [p[key] for p in observations if isinstance(p.get(key), bool)]
        result[key] = {
            "n": len(values),
            "count": sum(values),
            "rate": sum(values) / len(values) if values else None,
        }

    def count(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    labelled_words = [
        p for p in observations if count(p.get("reference_words")) and count(p.get("word_errors"))
    ]
    words = sum(p["reference_words"] for p in labelled_words)
    errors = sum(p["word_errors"] for p in labelled_words)
    result["wer"] = errors / words if words else None
    result["reference_words"] = words
    result["word_errors"] = errors
    labelled_negatives = [
        p
        for p in observations
        if count(p.get("false_activations"))
        and isinstance(p.get("negative_exposure_s"), int | float)
        and not isinstance(p["negative_exposure_s"], bool)
        and math.isfinite(p["negative_exposure_s"])
        and p["negative_exposure_s"] > 0
    ]
    exposure = sum(p["negative_exposure_s"] for p in labelled_negatives)
    false_activations = sum(p["false_activations"] for p in labelled_negatives)
    result["false_activations_per_hour"] = false_activations * 3600 / exposure if exposure else None
    result["negative_exposure_s"] = exposure
    result["false_activations"] = false_activations
    result["negative_trials"] = len(labelled_negatives)
    return result


def summarize_runs(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Раздельно сценарий, вид доказательства, модель/режим и cold/warm."""
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for run in runs:
        if run.get("evidence") not in EVIDENCE or run.get("temperature") not in TEMPERATURES:
            raise ValueError("укажите evidence и temperature для каждого запуска")
        identity = tuple(
            str(run.get(k, ""))
            for k in ("scenario_id", "evidence", "temperature", "config_id", "scope")
        )
        if not all(identity):
            raise ValueError("не хватает идентификаторов запуска")
        groups[identity].append(run)
    output = []
    for identity, rows in sorted(groups.items()):
        all_metrics: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            trace = row.get("trace")
            if row["evidence"] == "user_report" and trace is not None:
                raise ValueError("user_report не содержит инструментальные задержки")
            # Сырые отметки — источник истины и при повторной генерации отчёта.
            metrics = trace_intervals(trace).metrics_ms if trace is not None else {}
            for name, value in metrics.items():
                all_metrics[name].append(value)
        output.append(
            {
                "scenario_id": identity[0],
                "evidence": identity[1],
                "temperature": identity[2],
                "config_id": identity[3],
                "scope": identity[4],
                "n": len(rows),
                "metrics_ms": {
                    name: distribution(values) for name, values in sorted(all_metrics.items())
                },
                "quality": quality_summary([r.get("observation", {}) for r in rows]),
            }
        )
    return output
