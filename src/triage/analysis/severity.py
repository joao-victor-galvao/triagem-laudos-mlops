"""Sensibilidade à regra de gravidade: o mesmo candidato com e sem ela.

Os conjuntos de urgentes diferem (sem a regra há mais urgentes), então os **números** não são
comparáveis entre as versões; o que se compara é a **conclusão** (o ML supera o baseline? o
recall e o F2 ficam em faixas parecidas? o erro grave continua zero?).
"""

from typing import Any

import pandas as pd

from triage.analysis.baseline import baseline_gain
from triage.analysis.common import ChampionSpec, cv_and_holdout
from triage.config import BOOTSTRAP_ITERATIONS, COL_LABEL
from triage.labels import Label


def _version(
    train: pd.DataFrame, holdout: pd.DataFrame, spec: ChampionSpec, seed: int, n_bootstrap: int
) -> dict[str, Any]:
    result = cv_and_holdout(train, holdout, spec, seed=seed, n_bootstrap=n_bootstrap)
    gain = baseline_gain(train, holdout, spec, seed=seed, n_bootstrap=n_bootstrap)
    result["baseline"] = gain
    result["holdout_urgent"] = int((holdout[COL_LABEL] == Label.URGENT.value).sum())
    return result


def severity_sensitivity(
    with_rule: tuple[pd.DataFrame, pd.DataFrame],
    without_rule: tuple[pd.DataFrame, pd.DataFrame],
    spec: ChampionSpec,
    *,
    seed: int,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    """Treina e mede o candidato com e sem a regra (pares ``(treino, holdout)`` rotulados)."""
    on = _version(*with_rule, spec, seed, n_bootstrap)
    off = _version(*without_rule, spec, seed, n_bootstrap)
    return {
        "with_severity": on,
        "without_severity": off,
        "conclusion_holds": _same_conclusion(on, off),
    }


def _overlap(first: list[float], second: list[float]) -> bool:
    return max(first[0], second[0]) <= min(first[1], second[1])


def _same_conclusion(on: dict[str, Any], off: dict[str, Any]) -> bool:
    """A conclusão qualitativa é a mesma nas duas versões de rótulo?

    Sim quando: (1) o ML supera o baseline no critério do plano nas duas; e (2) os IC 95% do F2 e
    do recall urgente no holdout se sobrepõem (não há diferença detectável). A taxa de urgente
    previsto como normal é reportada à parte (é um achado, não parte do critério).
    """
    ci_on, ci_off = on["holdout"]["ci95"], off["holdout"]["ci95"]
    return bool(
        on["baseline"]["passes_criterion"]
        and off["baseline"]["passes_criterion"]
        and _overlap(ci_on["f2_urgent"], ci_off["f2_urgent"])
        and _overlap(ci_on["recall_urgent"], ci_off["recall_urgent"])
    )
