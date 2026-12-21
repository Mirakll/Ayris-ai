"""Измеритель: корреляция, честные границы, приватность и воспроизводимые пробы."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from ayris.core.baseline import (
    capture_measurements,
    import_observations,
    load_catalogue,
    local_file_runs,
    mock_route_runs,
    save_report,
)
from ayris.core.baseline_metrics import (
    distribution,
    quality_summary,
    summarize_runs,
    trace_intervals,
    word_errors,
)
from ayris.core.pipeline_trace import (
    PipelineTrace,
    Stage,
    TimingMark,
    current_segment_id,
    current_trace,
    find_trace,
)
from ayris.core.request_scope import RequestScope, current_lifetime, current_scope

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def point(name: str, ms: int, **kwargs: Any) -> dict[str, Any]:
    return dict(TimingMark(name, ms * 1_000_000, **kwargs).as_json())


def measurement(*marks: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": 1,
        "request_id": "a" * 12,
        "clock": "perf_counter_ns",
        "outcome": "ok",
        "marks": list(marks),
        "dropped_marks": 0,
    }


def test_trace_context_and_segments_do_not_leak_between_threads() -> None:
    traces = [PipelineTrace("a" * 12), PipelineTrace("b" * 12)]

    def run(index: int) -> None:
        trace = traces[index]
        assert current_trace() is None
        with trace.bound(), trace.segment(index + 1):
            assert current_trace() is trace
            assert current_segment_id() == index + 1
            for _ in range(30):
                with trace.span("stt"):
                    trace.mark("text_ready")
        assert current_trace() is None
        assert current_segment_id() == 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))
    for index, trace in enumerate(traces):
        assert find_trace(trace.session_id) is trace
        assert {p.segment_id for p in trace.marks if p.name == "text_ready"} == {index + 1}
        assert [p.attempt for p in trace.marks if p.name == "stt_start"] == list(range(1, 31))


def test_numeric_export_has_no_speech_or_slots_and_is_bounded() -> None:
    trace = PipelineTrace(
        "личный request",
        stt_raw="секретная речь",
        answer="приватный ответ",
        slots={"path": "личный путь"},
    )
    trace.mark("tts_enqueued", link_id="секретный sound-id")
    trace.finish()
    trace.finish()
    trace.mark("playback_finished", link_id="секретный sound-id", ok=False)
    assert sum(p.name == "request_finished" for p in trace.marks) == 1
    encoded = json.dumps(trace.measurement(), ensure_ascii=False)
    assert all(text not in encoded for text in ("секрет", "приватный", "личный"))
    assert trace.marks[-1].name == "playback_finished"
    for _ in range(600):
        trace.mark("text_ready")
    assert len(trace.marks) == 512
    assert trace.dropped_marks > 0
    assert "truncated_trace" in trace_intervals(trace.measurement()).warnings


def test_stage_clock_is_not_advanced_by_numeric_instrumentation() -> None:
    values = iter((1.0, 2.0, 2.125, 3.0))
    trace = PipelineTrace("a", clock=lambda: next(values), mark_clock=lambda: 42)
    with trace.stage(Stage.STT):
        trace.mark("text_ready")
    trace.finish()
    assert trace.total_ms == 2000
    assert trace.duration_of(Stage.STT) == 125
    assert all(p.at_ns == 42 for p in trace.marks)


def test_disabled_timing_preserves_stage_timings() -> None:
    trace = PipelineTrace("a", timing_enabled=False, request_generation=7)
    with trace.bound(), trace.stage(Stage.STT):
        assert current_trace() is trace
        assert current_lifetime() is trace.lifetime
        assert current_scope() == RequestScope("a", 7)
        trace.mark("text_ready")
    trace.finish()
    assert current_trace() is None
    assert current_lifetime() is None
    assert trace.marks == []
    assert len(trace.stages) == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"at_ns": True},
        {"at_ns": -1},
        {"at_ns": "2"},
        {"attempt": False},
        {"value_ms": float("nan")},
        {"value_ms": float("inf")},
        {"value_ms": -1},
        {"name": []},
        {"name": "personal text"},
        {"lane": []},
        {"lane": "personal text"},
        {"link_id": "private path"},
        {"ok": "yes"},
        {"streaming": 1},
    ],
)
def test_import_rejects_bad_numeric_or_private_marks(bad: dict[str, Any]) -> None:
    data = {**point("request_started", 0), **bad}
    with pytest.raises(ValueError):
        TimingMark.from_json(data)


def test_nested_intervals_retries_and_rpc_generations_are_not_summed_twice() -> None:
    trace = measurement(
        point("request_started", 0),
        point("route_start", 0, attempt=1),
        point("llm_start", 10, attempt=1),
        point("provider_attempt_start", 10, attempt=1),
        point("provider_attempt_end", 30, attempt=1, ok=False),
        point("provider_attempt_start", 35, attempt=2),
        point("provider_attempt_end", 70, attempt=2, ok=True),
        point("llm_end", 70, attempt=1),
        point("route_end", 100, attempt=1),
        point("request_finished", 100),
    )
    for generation, offset in ((1, 0), (2, 40)):
        for name, delta in (
            ("rpc_submitted", 0),
            ("worker_started", 5),
            ("worker_finished", 20),
            ("rpc_received", 22),
        ):
            trace["marks"].append(
                point(name, offset + delta, rpc_id=1, generation=generation, lane="llm")
            )
    result = trace_intervals(trace)
    assert result.metrics_ms["route_union"] == 100
    assert result.metrics_ms["route_exclusive"] == 40
    assert result.metrics_ms["provider_attempt_union"] == 55
    assert result.metrics_ms["rpc_queue_union"] == 10
    assert result.metrics_ms["worker_service_union"] == 30
    attempts = [p for p in result.attempts if p["metric"] == "provider_attempt"]
    assert {(p["attempt"], p["ok"]) for p in attempts} == {(1, False), (2, True)}


def test_recalculated_attempts_are_stable_across_hash_seeds() -> None:
    script = """
import json
from ayris.core.baseline_metrics import trace_intervals
marks = []
for attempt in (4, 2, 3, 1):
    for name, offset in (("provider_attempt_start", 0), ("provider_attempt_end", 1)):
        marks.append({"name": name, "at_ns": (attempt * 10 + offset) * 1000000,
                      "lane": "llm", "rpc_id": attempt, "generation": 1,
                      "attempt": attempt})
trace = {"schema": 1, "clock": "perf_counter_ns", "marks": marks}
print(json.dumps(trace_intervals(trace).attempts, sort_keys=True))
"""
    reports = [
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            check=True,
            timeout=20,
        ).stdout
        for seed in ("1", "4")
    ]
    assert reports[0] == reports[1]
    assert len(json.loads(reports[0])) == 4


def test_endpoint_uses_the_selected_command_not_the_wake_only_segment() -> None:
    result = trace_intervals(
        measurement(
            point("request_started", 0),
            point("speech_ended", 100, segment_id=1),
            point("audio_submitted", 110, segment_id=1),
            point("text_ready", 120, segment_id=1),
            point("speech_started", 200, segment_id=2),
            point("speech_ended", 400, segment_id=2),
            point("audio_submitted", 405, segment_id=2),
            point("text_ready", 430, segment_id=2),
            point("command_audio_selected", 431, segment_id=2),
            point("first_audio_submitted", 500),
            point("request_finished", 600),
        )
    )
    assert result.metrics_ms["endpoint_to_driver"] == 100
    assert result.metrics_ms["endpoint_to_stt_submit_union"] == 15
    assert result.metrics_ms["stt_roundtrip_union"] == 35
    assert result.metrics_ms["detected_speech_union"] == 200
    assert "endpoint_to_sound" not in result.metrics_ms


def test_ambiguous_or_negative_endpoints_do_not_become_zero_latency() -> None:
    result = trace_intervals(
        measurement(
            point("speech_ended", 100, segment_id=1),
            point("speech_ended", 400, segment_id=2),
            point("first_audio_submitted", 500),
            point("stt_start", 20),
            point("stt_end", 10),
        )
    )
    assert "endpoint_to_driver" not in result.metrics_ms
    assert "stt_union" not in result.metrics_ms
    assert {"ambiguous_command_endpoint", "negative:stt", "request_not_finished"} <= set(
        result.warnings
    )


@pytest.mark.parametrize(
    "streaming,name", [(True, "model_ttft"), (False, "model_first_available_text")]
)
def test_streaming_first_text_is_separate_from_complete_response(
    streaming: bool, name: str
) -> None:
    result = trace_intervals(
        measurement(
            point("worker_started", 10, lane="llm", rpc_id=3, generation=2),
            point("first_model_text", 80, lane="llm", rpc_id=3, generation=2, streaming=streaming),
        )
    )
    assert result.metrics_ms[name] == 70
    assert ("model_ttft" in result.metrics_ms) is streaming


def test_small_samples_keep_raw_values_without_p95() -> None:
    assert distribution(range(19))["p95"] is None
    assert distribution(range(20))["p95"] == 18
    assert distribution([2, 9, 3]) == {
        "n": 3,
        "raw": [2.0, 9.0, 3.0],
        "median": 3,
        "min": 2,
        "max": 9,
        "p95": None,
        "p95_min_n": 20,
    }
    for invalid in ([True], [float("inf")], [-1], ["2"]):
        with pytest.raises(ValueError):
            distribution(invalid)


def test_quality_denominators_do_not_treat_unobserved_trials_as_success() -> None:
    quality = quality_summary(
        [
            {"success": True, "wake_missed": False},
            {"success": False},
            {},
            {"false_activations": 2, "negative_exposure_s": 1800},
            {"false_activations": 300},
            {"false_activations": 10, "negative_exposure_s": float("nan")},
            {"success": 1, "reference_words": 4, "word_errors": 1},
        ]
    )
    assert quality["success"] == {"n": 2, "count": 1, "rate": 0.5}
    assert quality["wake_missed"]["n"] == 1
    assert quality["onset_clipped"]["rate"] is None
    assert quality["false_activations_per_hour"] == 4
    assert quality["negative_trials"] == 1
    assert quality["wer"] == 0.25
    assert word_errors("Айрис, включи мою волну!", "АЙРИС включи волну")["word_errors"] == 1
    assert word_errors("Ёлка", "елка.")["transcript_exact"] is True


def test_summary_separates_evidence_temperature_and_config_and_recomputes_metrics() -> None:
    base = {
        "scenario_id": "V01",
        "evidence": "mock",
        "temperature": "warm",
        "config_id": "a",
        "scope": "test",
        "trace": measurement(point("request_started", 0), point("request_finished", 10)),
        "metrics_ms": {"invented_latency": 0},
        "observation": {},
    }
    groups = summarize_runs(
        [
            base,
            {**base, "evidence": "physical"},
            {**base, "temperature": "cold"},
            {**base, "config_id": "b"},
        ]
    )
    assert len(groups) == 4
    assert all(g["metrics_ms"]["request_lifecycle"]["raw"] == [10] for g in groups)
    assert all("invented_latency" not in g["metrics_ms"] for g in groups)
    with pytest.raises(ValueError, match="user_report"):
        summarize_runs([{**base, "evidence": "user_report"}])


def test_safe_component_runner_observes_files_and_mock_route(tmp_path: Path) -> None:
    from ayris.actions.system import files

    backend, config = files.get_file_system(), files._config
    rows = local_file_runs(1, "a")
    assert files.get_file_system() is backend
    assert files._config is config
    assert len(rows) == 10
    assert all(r["observation"]["success"] for r in rows)
    assert all(
        r["evidence"] == "local_effect" and "request_to_effect" in r["metrics_ms"] for r in rows
    )
    assert {r["temperature"] for r in rows} == {"cold", "warm"}
    mocks = mock_route_runs(1, "a")
    assert len(mocks) == 6
    assert all(r["observation"]["success"] and r["evidence"] == "mock" for r in mocks)
    catalogue = load_catalogue(ROOT / "resources/benchmarks/scenarios.json")
    assert len(catalogue) == 50
    output = tmp_path / "result"
    save_report(
        output,
        {"schema": 1, "runs": rows + mocks, "environment": {"created_utc": "test"}},
        catalogue,
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert all(g["quality"]["success"]["rate"] == 1 for g in summary)
    with pytest.raises(FileExistsError):
        save_report(
            output, {"schema": 1, "runs": [], "environment": {"created_utc": "test"}}, catalogue
        )


def capture_fixture() -> dict[str, Any]:
    return {
        "schema": 1,
        "capture_id": "b" * 32,
        "clock_domain": "boot-qpc",
        "environment": {"created_utc": "test"},
        "measurements": [
            measurement(
                point("request_started", 0),
                point("speech_ended", 100, segment_id=1),
                point("request_finished", 200),
            )
        ],
    }


def manifest_fixture() -> dict[str, Any]:
    return {
        "schema": 1,
        "capture_id": "b" * 32,
        "configuration": {"mode": "hybrid", "models": {"stt": "test"}, "conditions": "тихо"},
        "trials": [
            {
                "scenario_id": "V01",
                "request_id": "a" * 12,
                "temperature": "warm",
                "evidence": "physical",
                "observation": {"success": True},
                "calibration": {
                    "clock": "perf_counter_ns",
                    "clock_domain": "boot-qpc",
                    "method": "same_host",
                    "uncertainty_ms": 2,
                },
                "marks": [point("effect_observed", 180), point("first_sound_observed", 160)],
            }
        ],
    }


def test_capture_strips_private_text_preserves_zero_and_rejects_duplicate_ids() -> None:
    capture = capture_fixture()
    capture["measurements"][0]["stt_raw"] = "секрет"
    capture["measurements"][0]["marks"][0]["text"] = "секрет"
    clean = capture_measurements(capture)
    assert clean[0]["marks"][0]["at_ns"] == 0
    assert "секрет" not in json.dumps(clean, ensure_ascii=False)
    capture["measurements"].append(deepcopy(capture["measurements"][0]))
    with pytest.raises(ValueError, match="повтор"):
        capture_measurements(capture)


def test_physical_import_preserves_uncertainty_and_trials_without_wake() -> None:
    manifest = manifest_fixture()
    manifest["trials"].extend(
        [
            {
                "scenario_id": "V01",
                "request_id": None,
                "temperature": "warm",
                "evidence": "physical",
                "observation": {"wake_missed": True, "success": False},
            },
            {
                "scenario_id": "M07",
                "request_id": None,
                "temperature": "warm",
                "evidence": "physical",
                "observation": {"false_activations": 0, "negative_exposure_s": 60},
            },
        ]
    )
    data = import_observations(capture_fixture(), manifest, {"V01", "M07"})
    assert data["runs"][0]["metrics_ms"]["endpoint_to_sound"] == 60
    assert data["runs"][0]["observation"]["timing_uncertainty_ms"] == 2
    assert data["runs"][1]["metrics_ms"] == {}
    assert data["runs"][1]["observation"]["wake_missed"] is True


@pytest.mark.parametrize(
    "change", ["clock", "uncertainty", "user_report", "duplicate", "exposure", "bool"]
)
def test_invalid_physical_annotations_are_rejected(change: str) -> None:
    manifest = manifest_fixture()
    trial = manifest["trials"][0]
    if change == "clock":
        trial["calibration"]["clock_domain"] = "another-boot"
    elif change == "uncertainty":
        trial["calibration"]["uncertainty_ms"] = float("nan")
    elif change == "user_report":
        trial["evidence"] = "user_report"
    elif change == "duplicate":
        manifest["trials"].append(deepcopy(trial))
    elif change == "exposure":
        trial["observation"]["false_activations"] = 1
    else:
        trial["observation"]["success"] = "yes"
    with pytest.raises(ValueError):
        import_observations(capture_fixture(), manifest, {"V01"})


def test_user_report_keeps_quality_but_has_no_latency() -> None:
    manifest = manifest_fixture()
    manifest["trials"] = [
        {
            "scenario_id": "V01",
            "evidence": "user_report",
            "temperature": "unknown",
            "observation": {"onset_clipped": True, "text": "личная речь"},
        }
    ]
    data = import_observations(capture_fixture(), manifest, {"V01"})
    assert data["runs"][0]["metrics_ms"] == {}
    assert data["runs"][0]["observation"] == {"onset_clipped": True}
