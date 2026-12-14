"""Ingestão: download (Kaggle) ou cópia local dos laudos da Indiana University."""

import hashlib
import logging
from pathlib import Path

import pandas as pd

from triage.config import KAGGLE_DATASET, RAW_FILENAME

logger = logging.getLogger(__name__)

HASH_CHUNK_BYTES = 1 << 20


def _existing_file(raw_dir: Path) -> Path | None:
    """Retorna o arquivo bruto já presente em ``raw_dir`` (``.csv`` ou ``.csv.zip``)."""
    for name in (RAW_FILENAME, f"{RAW_FILENAME}.zip"):
        candidate = raw_dir / name
        if candidate.is_file():
            return candidate
    return None


def _download_from_kaggle(raw_dir: Path) -> None:
    """Baixa só ``indiana_reports.csv`` do dataset (a credencial vem de ``~/.kaggle``)."""
    # Importação tardia: a biblioteca só é necessária (e só autentica) se houver download.
    from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: PLC0415

    api = KaggleApi()
    api.authenticate()
    raw_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_file(KAGGLE_DATASET, RAW_FILENAME, path=str(raw_dir))


def download_reports(raw_dir: Path) -> Path:
    """Garante o arquivo de laudos em ``raw_dir`` e devolve seu caminho.

    Se o arquivo já existe (``.csv`` ou ``.csv.zip``), nada é baixado.

    Raises:
        FileNotFoundError: se o download terminar sem produzir o arquivo esperado.
    """
    existing = _existing_file(raw_dir)
    if existing is not None:
        logger.info("Arquivo bruto já presente (%s); download pulado.", existing.name)
        return existing
    logger.info("Baixando %s do Kaggle (%s).", RAW_FILENAME, KAGGLE_DATASET)
    _download_from_kaggle(raw_dir)
    downloaded = _existing_file(raw_dir)
    if downloaded is None:
        msg = f"Download concluído, mas {RAW_FILENAME}(.zip) não apareceu em {raw_dir}."
        raise FileNotFoundError(msg)
    return downloaded


def load_reports(path: Path) -> pd.DataFrame:
    """Lê o CSV de laudos, zipado (``.zip``) ou não."""
    if path.suffix == ".zip":
        return pd.read_csv(path, compression="zip")
    return pd.read_csv(path)


def file_sha256(path: Path) -> str:
    """SHA-256 do arquivo (compõe o identificador da versão do modelo)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()
