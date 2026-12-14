import pytest

from triage.models.evaluate import (
    bootstrap_ci,
    compute_metrics,
    f2_urgent,
    recall_urgent,
    urgent_as_normal_rate,
)

Y_TRUE = ["urgente", "urgente", "urgente", "urgente", "normal", "atencao", "atencao", "normal"]
Y_PRED = ["urgente", "urgente", "normal", "atencao", "normal", "atencao", "urgente", "normal"]


def test_known_metrics() -> None:
    metrics = compute_metrics(Y_TRUE, Y_PRED)

    # urgente: TP=2, FN=2, FP=1 -> precisão 2/3, recall 1/2, F2 = 5PR/(4P+R)
    assert metrics["recall_urgent"] == pytest.approx(0.5)
    assert metrics["precision_urgent"] == pytest.approx(2 / 3)
    assert metrics["f2_urgent"] == pytest.approx(5 * (2 / 3) * 0.5 / (4 * (2 / 3) + 0.5))
    assert metrics["accuracy"] == pytest.approx(5 / 8)
    assert metrics["urgent_as_normal_rate"] == pytest.approx(0.25)
    assert metrics["confusion_order"] == ["normal", "atencao", "urgente"]
    assert metrics["confusion_matrix"] == [[2, 0, 0], [0, 1, 1], [1, 1, 2]]


def test_urgent_as_normal_without_urgent() -> None:
    assert urgent_as_normal_rate(["normal"], ["normal"]) == 0.0


def test_bootstrap_is_deterministic_and_brackets_estimate() -> None:
    low, high = bootstrap_ci(Y_TRUE, Y_PRED, recall_urgent, n=200, seed=1)

    assert (low, high) == bootstrap_ci(Y_TRUE, Y_PRED, recall_urgent, n=200, seed=1)
    assert 0.0 <= low <= 0.5 <= high <= 1.0
    assert bootstrap_ci(Y_TRUE, Y_PRED, f2_urgent, n=50, seed=2) != (0.0, 0.0)


def test_bootstrap_perfect_predictions() -> None:
    assert bootstrap_ci(Y_TRUE, Y_TRUE, recall_urgent, n=50, seed=3) == (1.0, 1.0)
