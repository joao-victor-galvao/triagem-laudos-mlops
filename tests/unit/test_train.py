import numpy as np
import pandas as pd
import pytest

from synthetic import make_raw
from triage.data.preprocess import build_dataset
from triage.data.split import make_splits, select_wave
from triage.models import train
from triage.models.train import (
    CandidateResult,
    candidate_specs,
    evaluate_on_holdout,
    fit_final,
    select_champion,
    train_candidates,
    tune_threshold,
)

SMALL_GRIDS = {
    "logreg": {"clf__C": [1, 10]},
    "linearsvc": {"clf__estimator__C": [0.3]},
    "complement_nb": {"clf__alpha": [0.3, 1]},
    "random_forest": {"clf__n_estimators": [15], "clf__max_depth": [None]},
}


@pytest.fixture
def split_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = build_dataset(make_raw((120, 140, 60)))
    return select_wave(dataset, make_splits(dataset, seed=42), 3)


def _result(name: str, f2: float) -> CandidateResult:
    return CandidateResult(name, object(), {}, 0.5, {"f2_urgent_mean": f2})  # type: ignore[arg-type]


def test_pipelines_are_onnx_friendly() -> None:
    for spec in candidate_specs(42).values():
        tfidf = spec.factory(42).named_steps["tfidf"]
        assert tfidf.tokenizer is None
        assert tfidf.preprocessor is None
        assert tfidf.token_pattern == r"(?u)\b\w\w+\b"
        assert tfidf.ngram_range == (1, 2)
        assert tfidf.min_df == 2
        assert tfidf.sublinear_tf


def test_select_champion_picks_best() -> None:
    results = {"logreg": _result("logreg", 0.70), "random_forest": _result("random_forest", 0.80)}

    assert select_champion(results) == "random_forest"


def test_select_champion_tie_prefers_simplest() -> None:
    results = {
        "random_forest": _result("random_forest", 0.801),
        "linearsvc": _result("linearsvc", 0.800),
        "complement_nb": _result("complement_nb", 0.799),
        "logreg": _result("logreg", 0.797),
    }

    assert select_champion(results) == "logreg"


def test_tune_threshold_finds_separating_value() -> None:
    y = np.array(["urgente"] * 5 + ["normal"] * 15)
    classes = ["atencao", "normal", "urgente"]
    probas = np.zeros((20, 3))
    probas[:5, 2] = 0.2
    probas[5:, 2] = 0.05
    probas[:, 1] = 1 - probas[:, 2]

    assert tune_threshold(y, probas, classes) == pytest.approx(0.2)


def test_end_to_end_training_on_synthetic_data(
    split_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, holdout = split_data

    outcome = train_candidates(
        train_df,
        seed=42,
        grids=SMALL_GRIDS,
        n_splits=3,
    )

    assert set(outcome.results) == {"logreg", "linearsvc", "complement_nb", "random_forest"}
    assert outcome.champion in outcome.results
    assert outcome.baseline.name == "baseline_rules"
    for result in outcome.results.values():
        assert 0.05 <= result.threshold <= 0.95
        assert 0.0 <= result.cv["f2_urgent_mean"] <= 1.0
        assert set(result.to_dict()) >= {"name", "best_params", "threshold", "cv"}
    # Os dados sintéticos são separáveis: o ML deve ser quase perfeito.
    assert outcome.results[outcome.champion].cv["f2_urgent_mean"] > 0.9

    champion = outcome.results[outcome.champion]
    model = fit_final(champion.estimator, train_df)
    metrics = evaluate_on_holdout(model, champion.threshold, holdout, seed=42, n_bootstrap=50)
    assert metrics["f2_urgent"] > 0.9
    low, high = metrics["ci95"]["f2_urgent"]
    assert low <= metrics["f2_urgent"] <= high + 1e-9
    assert metrics["n_samples"] == len(holdout)


def test_candidate_subset_and_baseline_threshold(
    split_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, _ = split_data

    outcome = train_candidates(
        train_df, seed=42, candidates=["complement_nb"], grids=SMALL_GRIDS, n_splits=3
    )

    assert list(outcome.results) == ["complement_nb"]
    assert outcome.baseline.threshold == train.DEFAULT_URGENT_THRESHOLD
