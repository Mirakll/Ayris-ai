"""Защита метрик AEC от ложного успеха при уничтожении near-end речи."""

from __future__ import annotations

import numpy as np
import pytest
from scripts.measure_aec import quality, word_error

pytestmark = pytest.mark.unit


def test_silence_has_zero_correlation_and_gain_despite_zero_echo():
    target = np.array([0.1, -0.2, 0.3, -0.4])
    measured = quality(target, np.zeros_like(target))
    assert measured["snr_db"] == pytest.approx(0, abs=0.001)
    assert measured["correlation"] == 0
    assert measured["near_gain"] == 0


def test_correlation_alone_does_not_hide_near_end_attenuation():
    target = np.array([0.1, -0.2, 0.3, -0.4])
    measured = quality(target, target * 0.1)
    assert measured["correlation"] == 1
    assert measured["near_gain"] == pytest.approx(0.1)
    assert measured["snr_db"] < 1


def test_known_additive_error_is_measured_without_gain_or_time_fitting():
    target = np.array([0.5, 0.5, -0.5, -0.5])
    noise = np.array([0.1, -0.1, 0.1, -0.1])
    measured = quality(target, target + noise)
    assert measured["snr_db"] == pytest.approx(13.979, abs=0.001)
    assert measured["near_gain"] == 1


def test_wer_counts_far_end_insertions_beyond_one_hundred_percent():
    measured = word_error("включи музыку", "погода сегодня хорошая и солнце светит")
    assert measured == {"errors": 6, "words": 2, "wer": 3.0}


def test_wer_normalization_does_not_silently_equate_numbers():
    assert word_error("Ещё громче!", "еще ГРОМЧЕ")["errors"] == 0
    assert word_error("на двадцать процентов", "на 20 процентов")["errors"] == 1
