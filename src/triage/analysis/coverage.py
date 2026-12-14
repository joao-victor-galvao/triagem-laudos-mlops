"""Cobertura do dataset: comprimento dos laudos, seções presentes e dependência da impressão.

O teste de dependência é **descritivo**: avalia o campeão já treinado (sem retreinar) em
holdout só com ``findings`` ou só com ``impression``. O modelo viu o texto concatenado, então o
texto parcial é uma mudança de distribuição: o resultado é um limite inferior da informação que
cada seção carrega, não uma medida exata.
"""

from typing import Any

import numpy as np
import pandas as pd

from triage.config import (
    BOOTSTRAP_ITERATIONS,
    COL_FINDINGS,
    COL_IMPRESSION,
    COL_LABEL,
    COL_TEXT,
    COL_UID,
    LENGTH_QUANTILES,
    SHORT_TEXT_WORDS,
)
from triage.models.evaluate import bootstrap_ci, compute_metrics, f2_urgent, recall_urgent
from triage.models.train import decide_values
from triage.text import clean_text


def _words(texts: pd.Series) -> pd.Series:
    return texts.map(lambda text: len(text.split()))


def _has(raw: pd.DataFrame, column: str) -> pd.Series:
    """Coluna presente (não vazia depois da limpeza)."""
    return raw[column].fillna("").astype(str).map(clean_text) != ""


def length_and_sections(dataset: pd.DataFrame, raw: pd.DataFrame) -> dict[str, Any]:
    """Distribuição de comprimento (palavras) por classe e presença das seções."""
    words = _words(dataset[COL_TEXT])
    quantiles = {str(q): float(words.quantile(q)) for q in LENGTH_QUANTILES}
    by_class = {
        str(label): {
            "n": len(part),
            "median_words": float(_words(part[COL_TEXT]).median()),
            "short_share": float((_words(part[COL_TEXT]) <= SHORT_TEXT_WORDS).mean()),
        }
        for label, part in dataset.groupby(COL_LABEL)
    }
    sections = raw[raw[COL_UID].isin(dataset[COL_UID])].set_index(COL_UID)
    sections = sections.loc[dataset[COL_UID]]
    has_findings, has_impression = _has(sections, COL_FINDINGS), _has(sections, COL_IMPRESSION)
    impression_only = ~has_findings & has_impression
    return {
        "n_reports": len(dataset),
        "words_quantiles": quantiles,
        "words_mean": float(words.mean()),
        "by_class": by_class,
        "short_text_threshold_words": SHORT_TEXT_WORDS,
        "short_share": float((words <= SHORT_TEXT_WORDS).mean()),
        "impression_only": {
            "n": int(impression_only.sum()),
            "share": float(impression_only.mean()),
            "by_class": {
                str(k): int(v)
                for k, v in dataset.loc[impression_only.to_numpy(), COL_LABEL]
                .value_counts()
                .sort_index()
                .items()
            },
        },
        "findings_only_share": float((has_findings & ~has_impression).mean()),
    }


def _metrics(y: np.ndarray, pred: np.ndarray, n_bootstrap: int, seed: int) -> dict[str, Any]:
    result = compute_metrics(y, pred)
    result["ci95"] = {
        "f2_urgent": bootstrap_ci(y, pred, f2_urgent, n_bootstrap, seed),
        "recall_urgent": bootstrap_ci(y, pred, recall_urgent, n_bootstrap, seed),
    }
    return {
        k: result[k]
        for k in ("f2_urgent", "recall_urgent", "precision_urgent", "urgent_as_normal_rate", "ci95")
    }


def section_dependence(
    model: Any,  # noqa: ANN401 - estimador com predict_proba/classes_
    threshold: float,
    holdout: pd.DataFrame,
    raw: pd.DataFrame,
    *,
    seed: int,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    """Campeão no holdout com o texto completo, só ``findings`` e só ``impression``.

    Só entram laudos com as duas seções presentes, para os três cenários usarem os mesmos laudos.
    """
    sections = raw.set_index(COL_UID).loc[holdout[COL_UID]]
    both = (_has(sections, COL_FINDINGS) & _has(sections, COL_IMPRESSION)).to_numpy()
    subset = holdout[both].reset_index(drop=True)
    parts = sections[both]
    variants = {
        "full": subset[COL_TEXT],
        "findings_only": parts[COL_FINDINGS].fillna("").astype(str).map(clean_text),
        "impression_only": parts[COL_IMPRESSION].fillna("").astype(str).map(clean_text),
    }
    y = subset[COL_LABEL].to_numpy()
    result: dict[str, Any] = {"n_reports": len(subset), "n_urgent": int((y == "urgente").sum())}
    for name, texts in variants.items():
        probas = model.predict_proba(texts.reset_index(drop=True))
        pred = np.asarray(decide_values(probas, list(model.classes_), threshold))
        result[name] = _metrics(y, pred, n_bootstrap, seed)
    return result
