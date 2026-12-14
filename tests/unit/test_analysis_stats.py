import numpy as np
import pytest

from triage.analysis.stats import half_width, paired_bootstrap_diff, wilson_interval
from triage.models.evaluate import f2_urgent


def test_wilson_known_value() -> None:
    low, high = wilson_interval(8, 60)
    assert low == pytest.approx(0.0691, abs=1e-3)
    assert high == pytest.approx(0.2417, abs=1e-3)


def test_wilson_extremes_stay_in_unit_interval() -> None:
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = wilson_interval(10, 10)
    assert 0.0 < low < high <= 1.0
    assert wilson_interval(0, 10)[0] == 0.0


def test_half_width() -> None:
    assert half_width((0.2, 0.6)) == pytest.approx(0.2)


def test_paired_bootstrap_identical_predictions_has_zero_difference() -> None:
    truth = np.array(["urgente", "normal", "atencao", "urgente"] * 20)
    pred = np.array(["urgente", "normal", "normal", "atencao"] * 20)
    assert paired_bootstrap_diff(truth, pred, pred, f2_urgent, n=50, seed=1) == (0.0, 0.0)


def test_paired_bootstrap_detects_better_model() -> None:
    truth = np.array(["urgente", "normal"] * 50)
    good = truth.copy()
    bad = np.array(["normal", "normal"] * 50)
    low, high = paired_bootstrap_diff(truth, good, bad, f2_urgent, n=100, seed=1)
    assert 0.9 < low <= high <= 1.0
