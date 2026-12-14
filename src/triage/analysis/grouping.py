"""Duplicados e o efeito do split agrupado: CV agrupada x CV ingênua (``StratifiedKFold``)."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from triage.analysis.common import ChampionSpec, champion_estimator, cv_probas
from triage.config import COL_GROUP, COL_LABEL, COL_TEXT, CV_FOLDS, NAIVE_CV_SEEDS
from triage.models.train import make_folds, score_oof, tune_threshold


def duplicate_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Quantos laudos têm texto idêntico ao de outro (por grupo de hash) e em quais classes."""
    sizes = df.groupby(COL_GROUP)[COL_GROUP].transform("size")
    duplicated = df[sizes > 1]
    return {
        "n_reports": len(df),
        "n_unique_texts": int(df[COL_GROUP].nunique()),
        "n_reports_in_duplicated_groups": len(duplicated),
        "n_duplicated_groups": int(duplicated[COL_GROUP].nunique()),
        "largest_group": int(sizes.max()),
        "duplicated_by_class": {
            str(k): int(v) for k, v in duplicated[COL_LABEL].value_counts().sort_index().items()
        },
        "share_in_duplicated_groups": float(len(duplicated) / len(df)),
    }


def _scores(
    estimator: Any,  # noqa: ANN401 - qualquer estimador do sklearn
    texts: pd.Series,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    probas = cv_probas(estimator, texts, y, folds)
    classes = sorted(set(y))
    return score_oof(y, probas, classes, tune_threshold(y, probas, classes), folds)


def grouped_vs_naive(
    train: pd.DataFrame,
    spec: ChampionSpec,
    *,
    seeds: tuple[int, ...] = NAIVE_CV_SEEDS,
) -> dict[str, Any]:
    """CV do campeão com folds agrupados (usado no treino) e ingênuos, por semente.

    O limiar é re-tunado em cada esquema. A diferença (ingênuo menos agrupado) mede quanto o
    vazamento de duplicados infla a métrica.
    """
    texts = train[COL_TEXT].reset_index(drop=True)
    y = train[COL_LABEL].to_numpy()
    groups = train[COL_GROUP].to_numpy()
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        estimator = champion_estimator(spec, seed)
        grouped = _scores(estimator, texts, y, make_folds(texts, y, groups, seed, CV_FOLDS))
        naive_folds = list(
            StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed).split(texts, y)
        )
        naive = _scores(estimator, texts, y, naive_folds)
        rows.append({"seed": seed, "grouped": grouped, "naive": naive})
    inflation = [r["naive"]["f2_urgent_mean"] - r["grouped"]["f2_urgent_mean"] for r in rows]
    f1_gap = [r["naive"]["f1_macro"] - r["grouped"]["f1_macro"] for r in rows]
    return {
        "duplicates": duplicate_stats(train),
        "per_seed": rows,
        "f2_inflation_mean": float(np.mean(inflation)),
        "f2_inflation_std": float(np.std(inflation)),
        "f1_macro_inflation_mean": float(np.mean(f1_gap)),
        "f1_macro_inflation_std": float(np.std(f1_gap)),
        "grouped_f2_mean": float(np.mean([r["grouped"]["f2_urgent_mean"] for r in rows])),
        "naive_f2_mean": float(np.mean([r["naive"]["f2_urgent_mean"] for r in rows])),
    }
