"""Ganho do modelo de ML sobre o baseline de regras (CV e holdout, com IC pareado)."""

from typing import Any

import pandas as pd

from triage.analysis.common import ChampionSpec, champion_estimator, cv_probas
from triage.analysis.stats import paired_bootstrap_diff
from triage.config import (
    BASELINE_MIN_GAIN,
    BOOTSTRAP_ITERATIONS,
    COL_GROUP,
    COL_LABEL,
    COL_TEXT,
    CV_FOLDS,
    DEFAULT_URGENT_THRESHOLD,
)
from triage.models.baseline_rules import RuleBasedClassifier
from triage.models.evaluate import f2_urgent
from triage.models.train import (
    decide_values,
    fit_final,
    make_folds,
    score_oof,
    tune_threshold,
)


def baseline_gain(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    spec: ChampionSpec,
    *,
    seed: int,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    """F2 urgente do ML menos o do baseline, na CV do treino e no holdout (IC pareado)."""
    texts = train[COL_TEXT].reset_index(drop=True)
    y = train[COL_LABEL].to_numpy()
    folds = make_folds(texts, y, train[COL_GROUP].to_numpy(), seed, CV_FOLDS)
    classes = sorted(set(y))
    estimator = champion_estimator(spec, seed)
    ml_probas = cv_probas(estimator, texts, y, folds)
    rules = RuleBasedClassifier().fit(texts)
    rule_probas = rules.predict_proba(texts)
    ml_cv = score_oof(y, ml_probas, classes, tune_threshold(y, ml_probas, classes), folds)
    rules_cv = score_oof(y, rule_probas, classes, DEFAULT_URGENT_THRESHOLD, folds)

    model = fit_final(estimator, train)
    truth = holdout[COL_LABEL].to_numpy()
    ml_pred = decide_values(
        model.predict_proba(holdout[COL_TEXT]), list(model.classes_), spec.threshold
    )
    rule_pred = rules.predict(holdout[COL_TEXT])
    ml_f2, rule_f2 = f2_urgent(truth, ml_pred), f2_urgent(truth, rule_pred)
    interval = paired_bootstrap_diff(truth, ml_pred, rule_pred, f2_urgent, n=n_bootstrap, seed=seed)
    gain_cv = ml_cv["f2_urgent_mean"] - rules_cv["f2_urgent_mean"]
    return {
        "cv": {"ml": ml_cv, "baseline": rules_cv, "f2_gain": gain_cv},
        "holdout": {
            "ml_f2_urgent": ml_f2,
            "baseline_f2_urgent": rule_f2,
            "f2_gain": ml_f2 - rule_f2,
            "f2_gain_ci95": interval,
        },
        "criterion_min_gain": BASELINE_MIN_GAIN,
        "passes_criterion": bool(
            ml_f2 - rule_f2 >= BASELINE_MIN_GAIN and gain_cv >= BASELINE_MIN_GAIN
        ),
    }
