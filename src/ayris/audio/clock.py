"""Часы PCM: QPC на Windows Python 3.11/3.12, общие для процессов.

time.monotonic() на этих версиях использует GetTickCount64 с шагом 15,6 мс.
Он годится для таймаутов, но разрушает согласование кадров AEC по 10 мс.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from time import perf_counter


class RenderClock:
    """Оценить скорость DAC по наклону, не путать глубину очереди с дрейфом.

    Возвраты блокирующих writes привязаны к потреблённым samples с постоянным
    смещением очереди. Регрессия за последние несколько секунд исключает это
    смещение. Начальные неблокирующие writes не являются наблюдениями DAC.
    Плавная коррекция скорости не создаёт дыр в опубликованных PCM spans.
    """

    def __init__(self) -> None:
        self._samples_seconds = 0.0
        self._observations: deque[tuple[float, float]] = deque(maxlen=256)
        self._updated = 0.0
        self._speed = 1.0

    def duration(self, nominal: float, before: float, after: float) -> float:
        """Вернуть длительность span; вызывается после успешного write."""
        self._samples_seconds += nominal
        if after - before > nominal * 0.5:
            self._observations.append((self._samples_seconds, after))
            while (
                len(self._observations) > 2
                and self._samples_seconds - self._observations[0][0] > 4.0
            ):
                self._observations.popleft()
            first_sample, first_time = self._observations[0]
            if self._samples_seconds - first_sample >= 2.0 and after - self._updated >= 0.25:
                # Вычитаем локальное начало до суммирования: QPC может быть
                # большим, а разность меток меньше нескольких секунд.
                points = [(x - first_sample, y - first_time) for x, y in self._observations]
                count = len(points)
                mean_x = sum(x for x, _ in points) / count
                mean_y = sum(y for _, y in points) / count
                variance = sum((x - mean_x) ** 2 for x, _ in points)
                slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / variance
                target = max(0.999, min(1.001, slope))
                self._speed += (target - self._speed) * 0.1
                self._updated = after
        return nominal * self._speed


class CaptureClock:
    """Оценка sample clock с ограниченной коррекцией callback jitter.

    Некоторые WASAPI устройства отдают ADC == currentTime. Поэтому даже QPC
    не заменяет непрерывную шкалу samples. Разрыв >50 мс или overflow начинает
    новую шкалу; медленная коррекция ограничена 1000 ppm. Это оценка времени ADC,
    а не гарантия аппаратной метки; неизвестное время остаётся NaN.
    """

    def __init__(self) -> None:
        self._end = 0.0

    def timestamp(
        self, adc: float, current: float, frames: int, rate: int, discontinuity: bool
    ) -> float:
        """Вернуть начало блока на общей шкале perf_counter, без DSP и ожиданий."""
        if not (
            math.isfinite(adc)
            and math.isfinite(current)
            and 0 < adc <= current
            and current - adc <= 2.0
            and frames > 0
            and rate > 0
        ):
            self._end = 0.0
            return float("nan")
        observed = perf_counter() - (current - adc)
        duration = frames / rate
        return self._estimate(observed, duration, discontinuity)

    def _estimate(self, observed: float, duration: float, discontinuity: bool) -> float:
        """Согласовать известную метку с непрерывной шкалой samples."""
        if not self._end or discontinuity or abs(observed - self._end) > 0.05:
            start = observed
        else:
            correction = max(-duration * 0.001, min(duration * 0.001, observed - self._end))
            start = self._end + correction
        self._end = start + duration
        return start


class LegacyWasapiCaptureClock(CaptureClock):
    """Исправить знак padding в WASAPI PortAudio 19.7.0.

    Используется только с blocksize=0: bufferProcessor не переносит input
    samples между host batches. Split callbacks одного batch имеют одинаковый
    currentTime, ADC растёт на длительность предыдущих callbacks. Поэтому
    отражаем только исходный padding, сохраняя положительный sample offset.
    stream.time связывает часы PortAudio с QPC до запуска capture; задержка
    выполнения Python callback не становится задержкой захвата.
    """

    def __init__(self) -> None:
        super().__init__()
        self._offset = float("nan")
        self._current = 0.0
        self._adc = 0.0
        self._elapsed = 0.0

    def synchronize(self, read_time: Callable[[], float]) -> None:
        """Оценить PA→QPC offset по самому короткому из пяти чтений."""
        observations = []
        for _ in range(5):
            before = perf_counter()
            try:
                pa_time = read_time()
            except Exception:
                continue
            after = perf_counter()
            if math.isfinite(pa_time) and pa_time > 0 and 0 <= after - before <= 0.002:
                observations.append((after - before, (before + after) / 2 - pa_time))
        self._offset = min(observations)[1] if observations else float("nan")

    def timestamp(
        self, adc: float, current: float, frames: int, rate: int, discontinuity: bool
    ) -> float:
        """Вернуть corrected ADC, сохранив offsets NonAdaptingProcess."""
        valid = (
            math.isfinite(self._offset)
            and math.isfinite(adc)
            and math.isfinite(current)
            and adc > 0
            and current > 0
            and frames > 0
            and rate > 0
        )
        if valid and current == self._current:
            valid = abs(adc - self._adc - self._elapsed) <= 0.000001
        elif valid:
            valid = current > self._current and 0 <= adc - current <= 2.0
            if valid:
                self._current, self._adc, self._elapsed = current, adc, 0.0
        if not valid:
            self._end = self._elapsed = 0.0
            self._current = current if math.isfinite(current) and current > 0 else 0.0
            self._adc = float("nan")
            return float("nan")
        observed = current - (self._adc - current) + self._elapsed + self._offset
        duration = frames / rate
        self._elapsed += duration
        return self._estimate(observed, duration, discontinuity)
