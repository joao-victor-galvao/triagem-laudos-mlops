"""Estatística auxiliar das análises: intervalo de Wilson e bootstrap pareado."""

import math
from collections.abc import Callable

import numpy as np

from triage.config import BOOTSTRAP_ITERATIONS, CI_LEVEL, DEFAULT_SEED, WILSON_Z
from triage.models.evaluate import Labels

PairedMetric = Callable[[Labels, Labels], float]


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Intervalo de Wilson (95% por padrão) para uma proporção; ``(0, 0)`` se ``n`` for 0."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def half_width(interval: tuple[float, float]) -> float:
    """Meia largura de um intervalo."""
    return (interval[1] - interval[0]) / 2


def paired_bootstrap_diff(
    y_true: Labels,
    pred_a: Labels,
    pred_b: Labels,
    metric_fn: PairedMetric,
    *,
    n: int = BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """IC percentil de ``metric(a) - metric(b)`` reamostrando os **mesmos** laudos nos dois."""
    truth, first, second = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(truth), size=len(truth))
        diffs[i] = metric_fn(truth[idx], first[idx]) - metric_fn(truth[idx], second[idx])
    tail = (1 - CI_LEVEL) / 2 * 100
    low, high = np.percentile(diffs, [tail, 100 - tail])
    return float(low), float(high)
