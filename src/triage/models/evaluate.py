"""Métricas de avaliação e intervalo de confiança por bootstrap."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)

from triage.config import BOOTSTRAP_ITERATIONS, CI_LEVEL, DEFAULT_SEED, F_BETA
from triage.labels import LABEL_VALUES, Label

URGENT = [Label.URGENT.value]
CLASS_ORDER = list(LABEL_VALUES)
"""Ordem das linhas/colunas da matriz de confusão: normal, atencao, urgente."""

Labels = Sequence[str] | np.ndarray
MetricFn = Callable[[Labels, Labels], float]


def f2_urgent(y_true: Labels, y_pred: Labels) -> float:
    """F2 da classe urgente."""
    return float(
        fbeta_score(y_true, y_pred, beta=F_BETA, labels=URGENT, average="macro", zero_division=0)
    )


def recall_urgent(y_true: Labels, y_pred: Labels) -> float:
    """Recall da classe urgente."""
    return float(recall_score(y_true, y_pred, labels=URGENT, average="macro", zero_division=0))


def precision_urgent(y_true: Labels, y_pred: Labels) -> float:
    """Precisão da classe urgente."""
    return float(precision_score(y_true, y_pred, labels=URGENT, average="macro", zero_division=0))


def urgent_as_normal_rate(y_true: Labels, y_pred: Labels) -> float:
    """Fração dos urgentes verdadeiros classificados como normal (o erro mais grave)."""
    truth = np.asarray(y_true)
    urgent = truth == Label.URGENT.value
    if not urgent.any():
        return 0.0
    return float((np.asarray(y_pred)[urgent] == Label.NORMAL.value).mean())


def compute_metrics(y_true: Labels, y_pred: Labels) -> dict[str, Any]:
    """Métricas do problema: F2/recall/precisão de urgente, F1 macro, acurácia, confusão."""
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    return {
        "f2_urgent": f2_urgent(y_true, y_pred),
        "recall_urgent": recall_urgent(y_true, y_pred),
        "precision_urgent": precision_urgent(y_true, y_pred),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": matrix.tolist(),
        "confusion_order": CLASS_ORDER,
        "urgent_as_normal_rate": urgent_as_normal_rate(y_true, y_pred),
    }


def bootstrap_ci(
    y_true: Labels,
    y_pred: Labels,
    metric_fn: MetricFn,
    n: int = BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """IC percentil (95%) de ``metric_fn`` por bootstrap das amostras (determinístico)."""
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(truth), size=len(truth))
        scores[i] = metric_fn(truth[idx], pred[idx])
    tail = (1 - CI_LEVEL) / 2 * 100
    low, high = np.percentile(scores, [tail, 100 - tail])
    return float(low), float(high)
