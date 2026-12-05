"""Тихий offline AEC-бенчмарк на WAV, без открытия устройств и скачивания весов.

Смеси построены свёрткой с заданным FIR, а не записаны в комнате. JSON явно
отделяет эти результаты от акустической приёмки. Эталон проходит штатный
EchoCanceller; WER считает штатный GigaAM на clean / mixture / output.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ayris.audio.aec import AecSettings, EchoCanceller
from ayris.audio.aec_native import library_path
from ayris.audio.render_reference import RenderPacket

RATE = 16000
FRAME = 160
SECONDS = 66
ORIGIN = 100.0
Array = NDArray[np.float64]


@dataclass(frozen=True)
class Scenario:
    name: str
    source: str = "music"
    render_rms: float = 0.15
    delay_ms: int = 20
    actual_drift_ppm: int = 0
    reference_drift_ppm: int = 0
    capture_gain: float = 1.0
    pause: bool = False
    cold_double_talk: bool = False


SCENARIOS = (
    Scenario("speech_continuous", source="speech"),
    Scenario("tts_bursts", source="bursts"),
    Scenario("speech_and_music", source="both"),
    Scenario("music_low", render_rms=0.05),
    Scenario("music_medium"),
    Scenario("music_double_talk_cold", cold_double_talk=True),
    Scenario("music_high", render_rms=0.30),
    Scenario("music_pause_resume", pause=True),
    Scenario("music_delay_100ms", delay_ms=100),
    Scenario("music_delay_300ms", delay_ms=300),
    Scenario("music_drift_tracked", actual_drift_ppm=500, reference_drift_ppm=500),
    Scenario("music_drift_untracked", actual_drift_ppm=500),
    Scenario("capture_clipping", render_rms=0.30, capture_gain=4.0),
    Scenario("render_clipping", render_rms=0.65),
    Scenario("near_only", source="none"),
)


def pcm16(values: Array) -> bytes:
    """Та же сатурация int16 применяется к reference и входу микрофона."""
    return np.clip(np.rint(values * 32768), -32768, 32767).astype("<i2").tobytes()


def samples(pcm: bytes) -> Array:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768


def read_wav(path: Path) -> Array:
    with wave.open(str(path), "rb") as reader:
        if (reader.getframerate(), reader.getsampwidth(), reader.getnchannels()) != (RATE, 2, 1):
            raise ValueError(f"Нужен PCM16 mono 16000 Гц: {path}")
        return samples(reader.readframes(reader.getnframes()))


def file_record(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def scaled(values: Array, rms: float) -> Array:
    current = float(np.sqrt(np.mean(values**2)))
    if current <= 1e-9:
        raise ValueError("Пустой или тихий исходный WAV")
    return values * (rms / current)


def repeat(values: Array, count: int) -> Array:
    return np.tile(values, math.ceil(count / len(values)))[:count]


def quality(target: Array, observed: Array) -> dict[str, float]:
    """Без подгонки gain/lag: нулевой выход не может пройти как сохранённая речь."""
    power = float(np.sum(target**2))
    observed_power = float(np.sum(observed**2))
    dot = float(np.dot(target, observed))
    return {
        "snr_db": round(
            10 * math.log10((power + 1e-15) / (float(np.sum((observed - target) ** 2)) + 1e-15)), 3
        ),
        "correlation": round(dot / math.sqrt(max(1e-30, power * observed_power)), 5),
        "near_gain": round(dot / max(1e-15, power), 5),
    }


def word_error(reference: str, hypothesis: str) -> dict[str, int | float]:
    def words(text: str) -> list[str]:
        return re.findall(r"[\w]+", text.casefold().replace("ё", "е"))

    expected, actual = words(reference), words(hypothesis)
    row = list(range(len(actual) + 1))
    for index, word in enumerate(expected, 1):
        previous, row = row, [index]
        for column, value in enumerate(actual, 1):
            row.append(
                min(row[-1] + 1, previous[column] + 1, previous[column - 1] + (word != value))
            )
    return {"errors": row[-1], "words": len(expected), "wer": row[-1] / max(1, len(expected))}


def build_signals(
    scenario: Scenario,
    corpus: dict[str, Array],
    music: Array,
) -> tuple[dict[str, Array], Array, Array, list[dict[str, Any]], list[tuple[str, int, int]]]:
    count = SECONDS * RATE
    speech = repeat(
        np.concatenate(
            (
                corpus["dict01_clean"],
                np.zeros(RATE // 4),
                corpus["dict02_clean"],
                np.zeros(RATE // 4),
            )
        ),
        count,
    )
    render = {"tts": np.zeros(count), "ym": np.zeros(count)}
    intervals: list[tuple[str, int, int]] = []
    if scenario.source in {"speech", "both"}:
        render["tts"] = scaled(speech, scenario.render_rms)
        intervals.append(("tts", 0, count))
    if scenario.source in {"music", "both"}:
        render["ym"] = scaled(repeat(music, count), scenario.render_rms)
        if scenario.pause:
            # Настоящие idle/active, а не нули внутри бесконечного output stream.
            for start, end in ((0, 14), (18, 40), (43, SECONDS)):
                intervals.append(("ym", start * RATE, end * RATE))
            render["ym"][14 * RATE : 18 * RATE] = 0
            render["ym"][40 * RATE : 43 * RATE] = 0
        else:
            intervals.append(("ym", 0, count))
    if scenario.source == "bursts":
        # Короткие TTS по 1–3 секунды с отдельными эпохами и паузой 0,6 с.
        offset, index = 0, 0
        while offset < count:
            clip = scaled(corpus[f"cmd{index % 12 + 1:02d}_clean"], scenario.render_rms)
            end = min(count, offset + math.ceil(len(clip) / FRAME) * FRAME)
            copied = min(len(clip), end - offset)
            render["tts"][offset : offset + copied] = clip[:copied]
            intervals.append(("tts", offset, end))
            offset, index = end + int(0.6 * RATE), index + 1
    render = {name: samples(pcm16(values)) for name, values in render.items()}
    near = np.zeros(count)
    segments = []
    for index in range(12):
        key = f"cmd{index + 1:02d}_clean"
        clip = scaled(corpus[key], 0.065)
        start = round(((0.5 if scenario.cold_double_talk else 26) + index * 3.1) * RATE)
        end = start + len(clip)
        near[start:end] = clip
        segments.append(
            {
                "key": key,
                "start": start / RATE,
                "end": end / RATE,
                "slice_start": max(0, start - 3200),
                "slice_end": min(count, end + 5600),
            }
        )
    # Target не клиппируем: иначе потеря пиков микрофона скрылась бы в эталоне.
    near = near * scenario.capture_gain
    echo = np.zeros(count)
    # Фиксированная синтетическая комната. Два разных линейных пути колонок.
    taps = ((0, 0.62), (7, -0.24), (23, 0.18), (47, 0.10), (83, -0.07))
    for name, values in render.items():
        drifted = np.interp(
            np.arange(count) / (1 + scenario.actual_drift_ppm / 1e6),
            np.arange(count),
            values,
            left=0,
            right=0,
        )
        for extra_ms, gain in taps:
            delay = round((scenario.delay_ms + extra_ms + (3 if name == "ym" else 0)) * RATE / 1000)
            echo[delay:] += gain * drifted[: count - delay]
    microphone = samples(pcm16(echo * scenario.capture_gain + near))
    return render, near, microphone, segments, intervals


def reference_packets(
    render: dict[str, Array],
    intervals: list[tuple[str, int, int]],
    drift_ppm: int,
) -> list[RenderPacket]:
    packets = []
    speed = 1 + drift_ppm / 1e6
    for name, values in render.items():
        packets.append(RenderPacket(name, 1, 1, ORIGIN - 0.1, RATE, 1, reason="output_idle"))
        epoch = 1
        for source, start, end in intervals:
            if source != name:
                continue
            epoch += 1
            packets.append(
                RenderPacket(
                    name, epoch, 1, ORIGIN + start / RATE * speed, RATE, 1, reason="output_active"
                )
            )
            sequence = 1
            for offset in range(start, end, FRAME):
                block = values[offset : min(end, offset + FRAME)]
                sequence += 1
                packets.append(
                    RenderPacket(
                        name,
                        epoch,
                        sequence,
                        ORIGIN + offset / RATE * speed,
                        RATE,
                        1,
                        pcm16(block),
                        duration=len(block) / RATE * speed,
                        latency=0.04,
                    )
                )
            packets.append(
                RenderPacket(
                    name,
                    epoch,
                    sequence + 1,
                    ORIGIN + end / RATE * speed,
                    RATE,
                    1,
                    reason="output_idle",
                )
            )
    return sorted(packets, key=lambda item: (item.start, item.epoch, item.sequence, item.source))


def process(
    microphone: Array,
    packets: list[RenderPacket],
    settings: AecSettings,
) -> tuple[Array, dict[str, Any]]:
    canceller = EchoCanceller(settings)
    if canceller.status()["state"] != "awaiting_reference":
        raise RuntimeError(str(canceller.status()))
    output = bytearray()
    timings = []
    reasons: dict[str, int] = {}
    cursor = 0
    try:
        for offset in range(0, len(microphone), FRAME):
            timestamp = ORIGIN + offset / RATE
            # Commit готов после write; идеальная оценка DAC с latency=40 мс.
            # Доставка не раньше завершения блока, capture отложен holdback.
            ready = timestamp + settings.holdback_ms / 1000
            while cursor < len(packets):
                packet = packets[cursor]
                if packet.start + packet.duration - packet.latency > ready:
                    break
                canceller.enqueue([packet])
                cursor += 1
            started = time.perf_counter()
            output.extend(canceller.process(pcm16(microphone[offset : offset + FRAME]), timestamp))
            timings.append((time.perf_counter() - started) * 1000)
            status = canceller.status()
            reason = str(status["reason"])
            reasons[reason] = reasons.get(reason, 0) + 1
        diagnostics = canceller.status()
        diagnostics.update(
            process_p99_ms=round(float(np.percentile(timings, 99)), 3),
            process_median_ms=round(float(np.median(timings)), 3),
            reasons_by_frame=reasons,
            same_length=len(output) == len(microphone) * 2,
        )
        return samples(bytes(output)), diagnostics
    finally:
        canceller.close()


def measure(
    scenario: Scenario,
    corpus: dict[str, Array],
    music: Array,
    settings: AecSettings,
    refs: dict[str, str],
    engine: Any,
    clean_transcripts: dict[str, str],
) -> dict[str, Any]:
    from ayris.audio.stt.base import AudioBuffer

    render, near, microphone, segments, intervals = build_signals(scenario, corpus, music)
    output, diagnostics = process(
        microphone, reference_packets(render, intervals, scenario.reference_drift_ppm), settings
    )
    echo_results = []
    for start, end in ((0.5, 3.0), (18.0, 22.0), (23.0, 25.0)):
        region = slice(round(start * RATE), round(end * RATE))
        before = float(np.sum(microphone[region] ** 2))
        after = float(np.sum(output[region] ** 2))
        echo_results.append(
            {
                "seconds": [start, end],
                "erle_db": (
                    round(10 * math.log10((before + 1e-15) / (after + 1e-15)), 3)
                    if before > 1e-9
                    else None
                ),
            }
        )
    # Метрики считаются на всём окне речи, включая паузы между словами.
    talk = np.zeros(len(near), dtype=np.bool_)
    transcripts = []
    total_words = 0
    errors = {name: 0 for name in ("clean", "before", "after")}
    for segment in segments:
        start, end = round(segment["start"] * RATE), round(segment["end"] * RATE)
        talk[start:end] = True
        if engine is None:
            continue
        region = slice(segment["slice_start"], segment["slice_end"])
        texts = {"clean": clean_transcripts[segment["key"]]}
        for name, values in (("before", microphone), ("after", output)):
            texts[name] = engine.transcribe(
                AudioBuffer(pcm16(values[region]), sample_rate=RATE)
            ).text
        expected = refs[segment["key"]]
        metrics = {name: word_error(expected, text) for name, text in texts.items()}
        total_words += int(metrics["clean"]["words"])
        for name, result in metrics.items():
            errors[name] += int(result["errors"])
        utterance = slice(start, end)
        transcripts.append(
            {
                **segment,
                "expected": expected,
                "texts": texts,
                "metrics": metrics,
                "quality_before": quality(near[utterance], microphone[utterance]),
                "quality_after": quality(near[utterance], output[utterance]),
            }
        )
    return {
        "scenario": asdict(scenario),
        "seconds": SECONDS,
        "echo_windows": [] if scenario.cold_double_talk else echo_results,
        "double_talk_before": quality(near[talk], microphone[talk]),
        "double_talk_after": quality(near[talk], output[talk]),
        "near_clipped_samples": int(np.count_nonzero(np.abs(near) >= 32767 / 32768)),
        "pcm_sha256": {
            name: hashlib.sha256(pcm16(values)).hexdigest()
            for name, values in {
                **render,
                "near": near,
                "microphone": microphone,
                "output": output,
            }.items()
        },
        "diagnostics": diagnostics,
        "recognition": {
            "tested": engine is not None,
            "words": total_words,
            "wer": (
                {name: round(value / max(1, total_words), 5) for name, value in errors.items()}
                if engine is not None
                else None
            ),
            "segments": transcripts,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--music", required=True, type=Path)
    parser.add_argument("--stt-model", type=Path, help="Локальная папка GigaAM, без сети")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--scenario", action="append", choices=[item.name for item in SCENARIOS])
    args = parser.parse_args(argv)
    paths = sorted(args.corpus.glob("*_clean.wav"))
    corpus = {path.stem: read_wav(path) for path in paths}
    refs_path = args.corpus / "refs.json"
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    music = read_wav(args.music)
    settings = AecSettings(mode="speex", driver_aec="off")
    report: dict[str, Any] = {
        "schema": 1,
        "kind": "synthetic_fir_speech_music",
        "physical_acceptance": False,
        "limitations": [
            "Синтетическая FIR-комната; не запись реального микрофона",
            "Один синтезированный русский голос, mono reference 16 кГц",
            "Точные near-end границы известны бенчмарку; VAD/wake/GUI не участвуют",
            "DAC timestamp моделируется; PortAudio/IPC/акустика здесь не измеряются",
            "WER без нормализации чисел, casefold/ё→е/удаление пунктуации",
        ],
        "settings": asdict(settings),
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": {
            name: importlib.metadata.version(name) for name in ("numpy", "onnx-asr", "onnxruntime")
        },
        "script": file_record(Path(__file__)),
        "backend": file_record(library_path()),
        "code": [
            file_record(Path(sys.modules[name].__file__))
            for name in (
                "ayris.audio.aec",
                "ayris.audio.aec_native",
                "ayris.audio.render_reference",
                "ayris.audio.clock",
            )
        ],
        "inputs": [file_record(path) for path in [refs_path, *paths, args.music]],
        "fir": {
            "taps_ms_gain": [[0, 0.62], [7, -0.24], [23, 0.18], [47, 0.10], [83, -0.07]],
            "ym_extra_delay_ms": 3,
            "near_rms_before_capture_gain": 0.065,
        },
        "results": [],
    }
    engine = None
    clean = {}
    if args.stt_model is not None:
        from ayris.audio.stt.base import AudioBuffer, SttOptions
        from ayris.audio.stt.gigaam_engine import GigaAmEngine

        report["stt"] = {
            "engine": "gigaam",
            "threads": 1,
            "gpu": "cpu",
            "files": [
                file_record(path) for path in sorted(args.stt_model.iterdir()) if path.is_file()
            ],
        }
        engine = GigaAmEngine()
        engine.load(args.stt_model, SttOptions(threads=1, gpu="cpu"))
        for key, values in corpus.items():
            if key.startswith("cmd"):
                clean[key] = engine.transcribe(
                    AudioBuffer(pcm16(scaled(values, 0.065)), sample_rate=RATE)
                ).text
    args.report.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        for scenario in SCENARIOS:
            if args.scenario and scenario.name not in args.scenario:
                continue
            result = measure(scenario, corpus, music, settings, refs, engine, clean)
            report["results"].append(result)
            report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            args.report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                json.dumps(
                    {
                        "scenario": scenario.name,
                        "late_erle_db": (
                            result["echo_windows"][1]["erle_db"] if result["echo_windows"] else None
                        ),
                        "snr_before": result["double_talk_before"]["snr_db"],
                        "snr_after": result["double_talk_after"]["snr_db"],
                        "correlation": result["double_talk_after"]["correlation"],
                        "wer": result["recognition"]["wer"],
                        "resets": result["diagnostics"]["resets"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        if engine is not None:
            engine.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
