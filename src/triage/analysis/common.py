"""Carga de dados e do campeão compartilhada pelas análises."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_predict

from triage.config import (
    ANALYSIS_REPORTS_SUBDIR,
    COL_GROUP,
    COL_LABEL,
    COL_TEXT,
    CV_FOLDS,
    MAX_WAVE,
    METADATA_FILENAME,
    SPLITS_FILENAME,
    Settings,
)
from triage.data.ingest import download_reports, load_reports
from triage.data.preprocess import build_dataset
from triage.data.split import make_splits, select_wave
from triage.models.evaluate import recall_urgent
from triage.models.registry import dump_json
from triage.models.train import (
    candidate_specs,
    decide_values,
    evaluate_on_holdout,
    fit_final,
    make_folds,
    score_oof,
    tune_threshold,
)
from triage.orchestration.steps import read_json


@dataclass(frozen=True)
class ChampionSpec:
    """Candidato campeão: nome, hiperparâmetros e limiar (lidos do ``metadata.json``)."""

    candidate: str
    params: dict[str, Any]
    threshold: float


def champion_spec(settings: Settings) -> ChampionSpec:
    """Lê candidato, hiperparâmetros e limiar do campeão versionado."""
    meta = read_json(settings.champion_path / METADATA_FILENAME)
    return ChampionSpec(meta["candidate"], dict(meta["hyperparameters"]), float(meta["threshold"]))


def champion_estimator(spec: ChampionSpec, seed: int) -> BaseEstimator:
    """Pipeline novo (sem treinar) com a família e os hiperparâmetros do campeão."""
    pipeline = candidate_specs(seed)[spec.candidate].factory(seed)
    pipeline.set_params(**spec.params)
    return pipeline


def load_raw(settings: Settings) -> pd.DataFrame:
    """Laudos brutos (usa a cópia local de ``data/raw``; baixa do Kaggle só se faltar)."""
    return load_reports(download_reports(settings.raw_dir))


def load_splits(settings: Settings, dataset: pd.DataFrame) -> pd.DataFrame:
    """``splits.parquet`` do pipeline ou, se faltar, o mesmo split recalculado (determinístico)."""
    path = settings.processed_dir / SPLITS_FILENAME
    if path.is_file():
        return pd.read_parquet(path)
    return make_splits(dataset, settings.seed)


def load_train_holdout(
    settings: Settings, raw: pd.DataFrame, *, use_severity: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treino completo (onda final) e holdout, com os rótulos da versão pedida.

    O split (pertinência por ``uid``) é sempre o do pipeline, calculado com a regra de gravidade
    ligada: o holdout é o **mesmo** conjunto de laudos nas duas versões de rótulo.
    """
    reference = build_dataset(raw, use_severity=True)
    splits = load_splits(settings, reference)
    dataset = reference if use_severity else build_dataset(raw, use_severity=False)
    return select_wave(dataset, splits, MAX_WAVE)


def output_dir(settings: Settings) -> Path:
    """Pasta dos resultados (criada sob demanda)."""
    path = settings.reports_dir / ANALYSIS_REPORTS_SUBDIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_result(settings: Settings, name: str, result: dict[str, Any]) -> Path:
    """Grava ``reports/dataset/<name>.json``."""
    path = output_dir(settings) / f"{name}.json"
    dump_json(result, path)
    return path


def cv_probas(
    estimator: BaseEstimator,
    texts: pd.Series,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Probabilidades fora da amostra nos folds dados."""
    return np.asarray(cross_val_predict(estimator, texts, y, cv=folds, method="predict_proba"))


def cv_and_holdout(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    spec: ChampionSpec,
    *,
    seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """CV agrupada com limiar re-tunado + holdout (IC 95%) do campeão para um treino dado.

    A CV decide o limiar (como no treino); o holdout só mede o resultado final.
    """
    texts = train[COL_TEXT].reset_index(drop=True)
    y = train[COL_LABEL].to_numpy()
    folds = make_folds(texts, y, train[COL_GROUP].to_numpy(), seed, CV_FOLDS)
    estimator = champion_estimator(spec, seed)
    probas = cv_probas(estimator, texts, y, folds)
    classes = sorted(set(y))
    threshold = tune_threshold(y, probas, classes)
    cv = score_oof(y, probas, classes, threshold, folds)
    pred = np.asarray(decide_values(probas, classes, threshold))
    recalls = [recall_urgent(y[test], pred[test]) for _, test in folds]
    cv["recall_urgent_fold_mean"] = float(np.mean(recalls))
    cv["recall_urgent_fold_std"] = float(np.std(recalls))
    model = fit_final(estimator, train)
    holdout_metrics = evaluate_on_holdout(
        model, threshold, holdout, seed=seed, n_bootstrap=n_bootstrap
    )
    return {
        "n_train": len(train),
        "n_urgent": int((y == "urgente").sum()),
        "threshold": threshold,
        "cv": cv,
        "holdout": holdout_metrics,
    }
