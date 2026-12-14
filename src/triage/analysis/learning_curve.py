"""Curva de aprendizado: o mesmo pipeline do campeão com 25/50/75/100% do treino.

Os subconjuntos são aninhados, estratificados e agrupados por hash do texto (as mesmas ondas
do pipeline, com outras frações). O limiar é re-tunado por CV dentro de cada fração, como no
treino; o holdout só mede.
"""

from typing import Any

import pandas as pd

from triage.analysis.common import ChampionSpec, cv_and_holdout
from triage.config import BOOTSTRAP_ITERATIONS, LEARNING_CURVE_FRACTIONS, LEARNING_CURVE_STRONG_GAIN
from triage.data.split import assign_waves


def learning_curve(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    spec: ChampionSpec,
    *,
    seed: int,
    fractions: tuple[float, ...] = LEARNING_CURVE_FRACTIONS,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    """Pontos da curva (CV e holdout por fração) e o veredito "ainda subindo forte?"."""
    steps = assign_waves(train, seed, fractions)
    points = []
    for index, fraction in enumerate(fractions, start=1):
        subset = train[(steps <= index).to_numpy()].reset_index(drop=True)
        point = cv_and_holdout(subset, holdout, spec, seed=seed, n_bootstrap=n_bootstrap)
        points.append({"fraction": fraction, **point})
    return {
        "candidate": spec.candidate,
        "hyperparameters": spec.params,
        "points": points,
        "assessment": assess_curve(points),
    }


def assess_curve(points: list[dict[str, Any]]) -> dict[str, Any]:
    """Ganho do penúltimo ao último ponto (CV e holdout) e se passa do critério de "forte"."""
    previous, last = points[-2], points[-1]
    cv_gain = last["cv"]["f2_urgent_mean"] - previous["cv"]["f2_urgent_mean"]
    holdout_gain = last["holdout"]["f2_urgent"] - previous["holdout"]["f2_urgent"]
    return {
        "from_fraction": previous["fraction"],
        "to_fraction": last["fraction"],
        "cv_f2_gain": cv_gain,
        "holdout_f2_gain": holdout_gain,
        "strong_gain_threshold": LEARNING_CURVE_STRONG_GAIN,
        "still_rising_strongly": bool(cv_gain >= LEARNING_CURVE_STRONG_GAIN),
    }
