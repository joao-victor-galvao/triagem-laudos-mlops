"""Segundo rotulador (LLM, CheXpert-14): download opcional, leitura e conversão em urgência.

Conversão (a mesma do PLANO §2.5): urgente = algum de pneumotórax, derrame, edema, consolidação,
pneumonia ou fratura marcado ``present``; normal = ``No Finding`` presente e nenhum outro achado
presente; atenção = o resto. Achados ``uncertain`` não contam como presentes.
"""

import logging
from pathlib import Path

import pandas as pd

from triage.config import (
    COL_LLM_REPORT_ID,
    LLM_KAGGLE_DATASET,
    LLM_LABEL_COLUMNS,
    LLM_LABELS_FILENAME,
    LLM_NO_FINDING,
    LLM_PRESENT,
    LLM_URGENT_FINDINGS,
)
from triage.labels import Label

logger = logging.getLogger(__name__)

COL_LLM_LABEL = "llm_label"


def _existing(external_dir: Path) -> Path | None:
    for name in (LLM_LABELS_FILENAME, f"{LLM_LABELS_FILENAME}.zip"):
        candidate = external_dir / name
        if candidate.is_file():
            return candidate
    return None


def _download_from_kaggle(external_dir: Path) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: PLC0415 - só autentica se baixar

    api = KaggleApi()
    api.authenticate()
    external_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_file(LLM_KAGGLE_DATASET, LLM_LABELS_FILENAME, path=str(external_dir))


def download_llm_labels(external_dir: Path) -> Path:
    """Garante o CSV de rótulos do LLM em ``external_dir`` (baixa só se faltar).

    Raises:
        FileNotFoundError: se o download terminar sem produzir o arquivo esperado.
    """
    existing = _existing(external_dir)
    if existing is not None:
        logger.info("Rótulos do LLM já presentes (%s); download pulado.", existing.name)
        return existing
    logger.info("Baixando %s do Kaggle (%s).", LLM_LABELS_FILENAME, LLM_KAGGLE_DATASET)
    _download_from_kaggle(external_dir)
    downloaded = _existing(external_dir)
    if downloaded is None:
        msg = f"Download concluído, mas {LLM_LABELS_FILENAME} não apareceu em {external_dir}."
        raise FileNotFoundError(msg)
    return downloaded


def load_llm_labels(path: Path) -> pd.DataFrame:
    """Lê o CSV (só chave e colunas de achado), uma linha por ``report_id``."""
    columns = [COL_LLM_REPORT_ID, LLM_NO_FINDING, *LLM_LABEL_COLUMNS]
    frame = pd.read_csv(path, usecols=columns)
    return frame.drop_duplicates(COL_LLM_REPORT_ID).reset_index(drop=True)


def llm_to_urgency(llm: pd.DataFrame) -> pd.Series:
    """Converte os achados CheXpert-14 em ``normal`` / ``atencao`` / ``urgente``."""
    present = llm[list(LLM_LABEL_COLUMNS)] == LLM_PRESENT
    urgent = (llm[list(LLM_URGENT_FINDINGS)] == LLM_PRESENT).any(axis=1)
    normal = (llm[LLM_NO_FINDING] == LLM_PRESENT) & ~present.any(axis=1)
    labels = pd.Series(Label.ATTENTION.value, index=llm.index, dtype="object")
    labels[normal] = Label.NORMAL.value
    labels[urgent] = Label.URGENT.value
    return labels.rename(COL_LLM_LABEL)
