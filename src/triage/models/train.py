"""Treino dos candidatos: busca de hiperparâmetros agrupada, limiar de urgente e seleção.

Tudo aqui usa **apenas o treino** (validação cruzada agrupada). O holdout só é tocado em
:func:`evaluate_on_holdout`, uma vez, depois que o campeão está escolhido.

Os pipelines usam ``TfidfVectorizer`` com tokenizador e ``token_pattern`` padrão, sem
``preprocessor`` customizado: é o que permite converter o modelo para ONNX (Etapa 4).
"""

import logging
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from triage.config import (
    BOOTSTRAP_ITERATIONS,
    COL_GROUP,
    COL_LABEL,
    COL_TEXT,
    CV_FOLDS,
    DEFAULT_URGENT_THRESHOLD,
    LOGREG_MAX_ITER,
    RF_N_ESTIMATORS,
    SIMPLICITY_ORDER,
    SVC_CALIBRATION_CV,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    THRESHOLD_GRID,
    TIE_TOLERANCE,
)
from triage.inference.decision import decide
from triage.models.baseline_rules import RuleBasedClassifier
from triage.models.evaluate import (
    bootstrap_ci,
    compute_metrics,
    f2_urgent,
    precision_urgent,
    recall_urgent,
    urgent_as_normal_rate,
)

logger = logging.getLogger(__name__)

# scikit-learn 1.10 renomeou `C` para `alpha` na LogisticRegression (alpha = 1/C). Mantemos `C`
# na grade (conversão ONNX e leitura mais comum) e silenciamos só este aviso conhecido.
warnings.filterwarnings("ignore", message=r"'C' was deprecated", category=FutureWarning)

BASELINE_NAME = "baseline_rules"

Grid = dict[str, list[Any]]


@dataclass(frozen=True)
class CandidateSpec:
    """Candidato: nome, fábrica do pipeline e grade de hiperparâmetros."""

    name: str
    factory: Callable[[int], Pipeline]
    grid: Grid


@dataclass
class CandidateResult:
    """Resultado de um candidato na validação cruzada do treino."""

    name: str
    estimator: BaseEstimator
    best_params: dict[str, Any]
    threshold: float
    cv: dict[str, float]
    grid_f2: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Versão serializável (sem o estimador)."""
        return {
            "name": self.name,
            "best_params": self.best_params,
            "threshold": self.threshold,
            "grid_f2_urgent": self.grid_f2,
            "cv": self.cv,
        }


@dataclass
class TrainingOutcome:
    """Candidatos avaliados, baseline e campeão escolhido."""

    results: dict[str, CandidateResult]
    baseline: CandidateResult
    champion: str


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=TFIDF_NGRAM_RANGE, min_df=TFIDF_MIN_DF, sublinear_tf=True)


def _pipeline(classifier: BaseEstimator) -> Pipeline:
    return Pipeline([("tfidf", _tfidf()), ("clf", classifier)])


def candidate_specs(seed: int) -> dict[str, CandidateSpec]:
    """Os quatro candidatos de ML com suas grades completas."""
    return {
        "logreg": CandidateSpec(
            "logreg",
            lambda s: _pipeline(
                LogisticRegression(
                    class_weight="balanced", max_iter=LOGREG_MAX_ITER, random_state=s
                )
            ),
            {"clf__C": [0.3, 1, 3, 10]},
        ),
        "linearsvc": CandidateSpec(
            "linearsvc",
            lambda s: _pipeline(
                CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", random_state=s), cv=SVC_CALIBRATION_CV
                )
            ),
            {"clf__estimator__C": [0.1, 0.3, 1]},
        ),
        "complement_nb": CandidateSpec(
            "complement_nb", lambda s: _pipeline(ComplementNB()), {"clf__alpha": [0.1, 0.3, 1]}
        ),
        "random_forest": CandidateSpec(
            "random_forest",
            lambda s: _pipeline(
                RandomForestClassifier(
                    n_estimators=RF_N_ESTIMATORS,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=s,
                )
            ),
            {"clf__max_depth": [None, 40], "clf__min_samples_leaf": [1, 2]},
        ),
    }


def make_folds(
    texts: pd.Series, labels: np.ndarray, groups: np.ndarray, seed: int, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds de ``StratifiedGroupKFold`` (determinísticos), reutilizados em toda a seleção."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(texts, labels, groups))


def decide_values(probas: np.ndarray, classes: Sequence[str], threshold: float) -> list[str]:
    """Como :func:`decide`, mas devolvendo strings simples (para as métricas)."""
    return [label.value for label in decide(probas, classes, threshold)]


def tune_threshold(y_true: np.ndarray, probas: np.ndarray, classes: Sequence[str]) -> float:
    """Limiar de P(urgente) que maximiza o F2 urgente; empate vai para o mais próximo de 0,5."""

    def key(threshold: float) -> tuple[float, float]:
        pred = decide_values(probas, classes, threshold)
        return f2_urgent(y_true, pred), -abs(threshold - DEFAULT_URGENT_THRESHOLD)

    return max(THRESHOLD_GRID, key=key)


def score_oof(
    y_true: np.ndarray,
    probas: np.ndarray,
    classes: Sequence[str],
    threshold: float,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Métricas da CV com o limiar: F2 por fold (média/dp) e métricas das predições agregadas."""
    pred = np.asarray(decide_values(probas, classes, threshold))
    per_fold = [f2_urgent(y_true[test], pred[test]) for _, test in folds]
    return {
        "f2_urgent_mean": float(np.mean(per_fold)),
        "f2_urgent_std": float(np.std(per_fold)),
        "recall_urgent": recall_urgent(y_true, pred),
        "precision_urgent": precision_urgent(y_true, pred),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "urgent_as_normal_rate": urgent_as_normal_rate(y_true, pred),
    }


def _oof_probas(
    estimator: BaseEstimator,
    texts: pd.Series,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    return np.asarray(cross_val_predict(estimator, texts, y, cv=folds, method="predict_proba"))


def evaluate_candidate(
    name: str,
    estimator: BaseEstimator,
    texts: pd.Series,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    tune: bool = True,
    best_params: dict[str, Any] | None = None,
    grid_f2: float | None = None,
) -> CandidateResult:
    """Probabilidades fora da amostra (CV agrupada), limiar ajustado e métricas da CV."""
    probas = _oof_probas(estimator, texts, y, folds)
    classes = sorted(set(y))
    threshold = tune_threshold(y, probas, classes) if tune else DEFAULT_URGENT_THRESHOLD
    cv = score_oof(y, probas, classes, threshold, folds)
    return CandidateResult(name, estimator, best_params or {}, threshold, cv, grid_f2)


def search_candidate(
    spec: CandidateSpec,
    texts: pd.Series,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    seed: int,
    grid: Grid | None = None,
) -> CandidateResult:
    """Escolhe hiperparâmetros por F2 urgente na CV agrupada e ajusta o limiar."""
    search = GridSearchCV(
        spec.factory(seed),
        grid if grid is not None else spec.grid,
        scoring=make_scorer(f2_urgent),
        cv=folds,
        refit=False,
    )
    search.fit(texts, y)
    best = clone(spec.factory(seed)).set_params(**search.best_params_)
    return evaluate_candidate(
        spec.name,
        best,
        texts,
        y,
        folds,
        best_params=dict(search.best_params_),
        grid_f2=float(search.best_score_),
    )


def select_champion(
    results: Mapping[str, CandidateResult], tolerance: float = TIE_TOLERANCE
) -> str:
    """Maior F2 urgente médio na CV; empate (< tolerância) vai para o mais simples."""
    best = max(result.cv["f2_urgent_mean"] for result in results.values())
    tied = [n for n, r in results.items() if best - r.cv["f2_urgent_mean"] < tolerance]
    return min(tied, key=SIMPLICITY_ORDER.index)


def train_candidates(
    train: pd.DataFrame,
    *,
    seed: int,
    candidates: Sequence[str] | None = None,
    grids: Mapping[str, Grid] | None = None,
    n_splits: int = CV_FOLDS,
) -> TrainingOutcome:
    """Avalia baseline e candidatos na CV agrupada do treino e escolhe o campeão.

    Args:
        train: DataFrame com ``text``, ``label`` e ``group`` (a onda de treino).
        seed: semente das divisões e dos modelos.
        candidates: subconjunto de candidatos (padrão: todos).
        grids: substitui a grade de hiperparâmetros de candidatos específicos (usado em testes).
        n_splits: nº de folds da CV agrupada.
    """
    texts = train[COL_TEXT].reset_index(drop=True)
    y = train[COL_LABEL].to_numpy()
    folds = make_folds(texts, y, train[COL_GROUP].to_numpy(), seed, n_splits)
    specs = candidate_specs(seed)
    results: dict[str, CandidateResult] = {}
    for name in candidates or list(specs):
        logger.info("Treinando candidato '%s' (busca de hiperparâmetros + limiar).", name)
        results[name] = search_candidate(
            specs[name], texts, y, folds, seed=seed, grid=(grids or {}).get(name)
        )
    baseline = evaluate_candidate(BASELINE_NAME, RuleBasedClassifier(), texts, y, folds, tune=False)
    return TrainingOutcome(results, baseline, select_champion(results))


def fit_final(estimator: BaseEstimator, train: pd.DataFrame) -> BaseEstimator:
    """Re-treina um estimador (clone) na onda inteira."""
    model = clone(estimator)
    model.fit(train[COL_TEXT], train[COL_LABEL])
    return model


def evaluate_on_holdout(
    model: Any,  # noqa: ANN401 - qualquer estimador com predict_proba/classes_
    threshold: float,
    holdout: pd.DataFrame,
    *,
    seed: int,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    """Métricas no holdout com IC 95% (bootstrap) para F2 e recall de urgente."""
    y_true = holdout[COL_LABEL].to_numpy()
    probas = model.predict_proba(holdout[COL_TEXT])
    y_pred = np.asarray(decide_values(probas, list(model.classes_), threshold))
    metrics = compute_metrics(y_true, y_pred)
    metrics["ci95"] = {
        "f2_urgent": bootstrap_ci(y_true, y_pred, f2_urgent, n_bootstrap, seed),
        "recall_urgent": bootstrap_ci(y_true, y_pred, recall_urgent, n_bootstrap, seed),
    }
    metrics["n_samples"] = len(holdout)
    return metrics
