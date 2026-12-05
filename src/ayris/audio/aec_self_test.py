"""Тихая проверка настоящей DLL и интеграции, без устройств, профиля и GUI."""

from __future__ import annotations

import hashlib
import math
import random
import time
from array import array
from pathlib import Path
from typing import Any

from ayris.audio.aec import AecSettings, EchoCanceller
from ayris.audio.aec_native import library_path
from ayris.audio.aec_route import StreamRoute
from ayris.audio.aec_webrtc import BACKEND, PROCESS_DELAY_SAMPLES, runtime_path
from ayris.audio.render_reference import RenderPacket


def run_self_test() -> dict[str, Any]:
    """Оба поставляемых DSP; синтетические результаты не выдают допуск."""
    reports = [_run_backend(mode) for mode in ("speex", "webrtc")]
    return {
        "schema": 2,
        "ok": all(report["ok"] for report in reports),
        "physical_acceptance": False,
        "backends": reports,
    }


def _run_backend(mode: str) -> dict[str, Any]:
    """Синтетическое линейное эхо и double-talk через штатный EchoCanceller.

    Проверяется обработка, а не только загрузка экспортов. Четыре независимых
    эталона не сводятся в mono. Никаких акустических обещаний этот smoke не даёт.
    """
    report: dict[str, Any] = {
        "schema": 1,
        "ok": False,
        "backend": BACKEND if mode == "webrtc" else "speexdsp-1.2.1",
        "physical_acceptance": False,
    }
    canceller: EchoCanceller | None = None
    try:
        path = (runtime_path() if mode == "webrtc" else library_path()).resolve()
        report["library"] = str(path)
        report["library_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        canceller = EchoCanceller(AecSettings(mode=mode, driver_aec="off"))
        if canceller.status()["state"] != "awaiting_reference":
            raise RuntimeError(str(canceller.status()["reason"]))
        rng = random.Random(20261108)
        rate, seconds = 16000, 24
        channels = [
            array("h", (rng.randint(-6500, 6500) for _ in range(rate * seconds))) for _ in range(4)
        ]
        # Speex сохраняет прежний линейный noise-smoke. Полный AEC3 включает
        # residual suppression и проверяется речеподобным сигналом.
        near = (
            _voiced_signal(rate, seconds)
            if mode == "webrtc"
            else array("h", (rng.randint(-4500, 4500) for _ in range(rate * seconds)))
        )
        microphone = array("h")
        target = array("h")
        for index in range(rate * seconds):
            echo = sum(
                gain * channels[channel][index - delay]
                for channel, gain, delay in (
                    (0, 0.48, 320),
                    (1, -0.27, 389),
                    (2, 0.35, 480),
                    (3, 0.19, 553),
                )
                if index >= delay
            )
            value = near[index] if index >= 21 * rate else 0
            target.append(value)
            microphone.append(round(echo + value))
        output = array("h")
        timings: list[float] = []
        next_render = 0
        ended = False
        sequences = {"tts": 0, "ym": 0}

        def route(channels: int) -> StreamRoute | None:
            # Метаданные синтетические: никакое устройство smoke не открывает.
            if mode != "webrtc":
                return None
            return StreamRoute(
                "1" * 32,
                "2" * 64,
                0,
                time.perf_counter(),
                rate,
                channels,
                "int16",
                True,
                "reported_effects_off",
            )

        for offset in range(0, len(microphone), 160):
            canceller.set_capture_route(route(1))
            # Эмулируем доставку render за время capture holdback.
            while next_render < min(len(microphone), offset + 1600):
                for name, first in (("tts", 0), ("ym", 2)):
                    samples = array("h")
                    for index in range(next_render, next_render + 160):
                        samples.extend((channels[first][index], channels[first + 1][index]))
                    sequences[name] += 1
                    canceller.enqueue(
                        [
                            RenderPacket(
                                name,
                                1,
                                sequences[name],
                                100 + next_render / rate,
                                rate,
                                2,
                                samples.tobytes(),
                                duration=0.01,
                                route=route(2),
                            )
                        ]
                    )
                next_render += 160
            if next_render == len(microphone) and not ended:
                ended = True
                for name in ("tts", "ym"):
                    sequences[name] += 1
                    canceller.enqueue(
                        [
                            RenderPacket(
                                name,
                                1,
                                sequences[name],
                                100 + seconds,
                                rate,
                                2,
                                reason="output_idle",
                                route=route(2),
                            )
                        ]
                    )
            before = time.perf_counter()
            cleaned = canceller.process(
                microphone[offset : offset + 160].tobytes(), 100 + offset / rate
            )
            timings.append((time.perf_counter() - before) * 1000)
            output.frombytes(cleaned)
        echo_slice = slice(18 * rate, 20 * rate)
        early_slice = slice(4 * rate, 6 * rate)
        talk_slice = slice(22 * rate, 23 * rate)
        # Фиксированная задержка WOLA AEC3: сравниваем одни и те же samples.
        # Не ищем лучший лаг по double-talk — задержка задана ABI и отдельно
        # проверяется near-only импульсом/шумом без render.
        delay = PROCESS_DELAY_SAMPLES if mode == "webrtc" else 0
        aligned = output[delay:]

        def power(values: Any) -> float:
            return sum(float(value) ** 2 for value in values) + 1e-12

        before_error = [
            a - b for a, b in zip(microphone[talk_slice], target[talk_slice], strict=True)
        ]
        after_error = [a - b for a, b in zip(aligned[talk_slice], target[talk_slice], strict=True)]
        near_power = power(target[talk_slice])
        erle = 10 * math.log10(power(microphone[echo_slice]) / power(aligned[echo_slice]))
        snr_before = 10 * math.log10(near_power / power(before_error))
        snr_after = 10 * math.log10(near_power / power(after_error))
        correlation = sum(
            a * b for a, b in zip(aligned[talk_slice], target[talk_slice], strict=True)
        ) / math.sqrt(power(aligned[talk_slice]) * near_power)
        timings.sort()
        report.update(
            erle_db=round(erle, 3),
            near_signal=(
                "synthetic_voiced_bursts_v1" if mode == "webrtc" else "stationary_white_noise"
            ),
            algorithmic_delay_samples=delay,
            early_erle_db=round(
                10 * math.log10(power(microphone[early_slice]) / power(aligned[early_slice])), 3
            ),
            echo_measurement_seconds=[18, 20],
            double_talk_snr_before_db=round(snr_before, 3),
            double_talk_snr_after_db=round(snr_after, 3),
            near_end_correlation=round(correlation, 5),
            process_p99_ms=round(timings[int(len(timings) * 0.99)], 3),
            same_length=len(output) == len(microphone),
            diagnostics=canceller.status(),
        )
        report["ok"] = (
            erle >= 12
            and snr_after >= snr_before + 5
            and correlation >= 0.90
            and len(output) == len(microphone)
            and canceller.status()["state"] != "fault"
        )
        if not report["ok"]:
            report["error"] = "DSP не прошёл пороги синтетической проверки"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if canceller is not None:
            canceller.close()
    return report


def _voiced_signal(rate: int, seconds: int) -> array[int]:
    """Детерминированные звонкие слоги; это не записанный голос человека.

    Белый стационарный шум годится для проверки линейного фильтра, но AEC3
    оценивает его как фон и намеренно подавляет. Для проверки сохранения речи
    нужны меняющиеся основной тон, гармоники и паузы. Пороги SNR/correlation
    одинаковы для обоих backend; остаточное подавление AEC3 остаётся включено.
    """
    phase = 0.0
    result: array[int] = array("h")
    for index in range(rate * seconds):
        t = index / rate
        phase += 2 * math.pi * (155 + 25 * math.sin(2 * math.pi * 2.3 * t)) / rate
        envelope = max(0.0, math.sin(2 * math.pi * 3.1 * t)) ** 0.5
        value = 4200 * envelope * sum(math.sin(k * phase) / k for k in range(1, 9))
        result.append(round(value))
    return result


def write_report(report: dict[str, Any], destination: Path | None = None) -> str:
    """JSON доступен и у windowed exe, у которого stdout может отсутствовать."""
    import json

    content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if destination is not None:
        destination.write_text(content, encoding="utf-8")
    return content
