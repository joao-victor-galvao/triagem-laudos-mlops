"""Concordância entre o rótulo MeSH (com ou sem regra de gravidade) e o do LLM."""

from collections import Counter
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from triage.analysis.second_labeler import COL_LLM_LABEL, llm_to_urgency
from triage.config import COL_LABEL, COL_LLM_REPORT_ID, COL_MESH, COL_UID, DROP_TERMS
from triage.data.labeling import parse_mesh
from triage.labels import LABEL_VALUES, Label

TOP_TERMS = 10
_DROP = frozenset(term.casefold() for term in DROP_TERMS)


def merge_labels(dataset: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    """Junta o rótulo MeSH (``label``) ao do LLM (``llm_label``) por ``uid`` = ``report_id``."""
    converted = pd.DataFrame(
        {COL_LLM_REPORT_ID: llm[COL_LLM_REPORT_ID], COL_LLM_LABEL: llm_to_urgency(llm)}
    )
    merged = dataset[[COL_UID, COL_LABEL]].merge(
        converted, left_on=COL_UID, right_on=COL_LLM_REPORT_ID, how="inner"
    )
    return merged.drop(columns=COL_LLM_REPORT_ID)


def top_mesh_terms(raw: pd.DataFrame, uids: list[int], n: int = TOP_TERMS) -> dict[str, int]:
    """Termos MeSH mais frequentes (laudos que os contêm) entre os ``uids`` dados."""
    subset = raw[raw[COL_UID].isin(uids)]
    counts: Counter[str] = Counter()
    for mesh in subset[COL_MESH].fillna("").astype(str):
        terms = {term for term, _ in parse_mesh(mesh)} - _DROP - {"normal"}
        counts.update(terms)
    return dict(counts.most_common(n))


def agreement_report(merged: pd.DataFrame, raw: pd.DataFrame) -> dict[str, Any]:
    """Concordância geral, kappa, matriz 3x3 e discordâncias do eixo urgente."""
    mesh, llm = merged[COL_LABEL], merged[COL_LLM_LABEL]
    labels = list(LABEL_VALUES)
    matrix = confusion_matrix(mesh, llm, labels=labels)
    urgent = Label.URGENT.value
    mesh_urgent, llm_urgent = mesh == urgent, llm == urgent
    attention_vs_normal = (mesh == Label.ATTENTION.value) & (llm == Label.NORMAL.value)
    return {
        "n": len(merged),
        "accuracy": float((mesh == llm).mean()),
        "kappa": float(cohen_kappa_score(mesh, llm, labels=labels)),
        "confusion_order": labels,
        "confusion_matrix_mesh_rows_llm_cols": matrix.tolist(),
        "urgent_axis": {
            "both_urgent": int((mesh_urgent & llm_urgent).sum()),
            "mesh_only": int((mesh_urgent & ~llm_urgent).sum()),
            "llm_only": int((~mesh_urgent & llm_urgent).sum()),
            "neither": int((~mesh_urgent & ~llm_urgent).sum()),
            "kappa_binary": float(cohen_kappa_score(mesh_urgent, llm_urgent)),
        },
        "mesh_attention_llm_normal": {
            "n": int(attention_vs_normal.sum()),
            "top_mesh_terms": top_mesh_terms(
                raw, merged.loc[attention_vs_normal, COL_UID].tolist()
            ),
        },
    }
