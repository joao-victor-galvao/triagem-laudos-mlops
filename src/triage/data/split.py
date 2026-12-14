"""Conjunto de avaliação fixo (holdout) e ondas cumulativas de treino, sempre agrupados.

Grupo = hash do texto limpo: laudos idênticos nunca ficam em lados diferentes de um split.

Ondas: dentro de cada classe, os grupos são ordenados por um hash com a semente e entram na
onda ``k`` enquanto o nº de laudos já alocados da classe ficar abaixo da fração cumulativa
``WAVE_FRACTIONS[k]``. É determinístico, estratificado (cada classe é fatiada na mesma
proporção) e cumulativo (a onda ``k`` contém a ``k-1``).
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from triage.config import (
    COL_GROUP,
    COL_LABEL,
    COL_UID,
    DATASET_FILENAME,
    HOLDOUT_FOLDS,
    SPLIT_HOLDOUT,
    SPLIT_TRAIN,
    SPLITS_FILENAME,
    WAVE_FRACTIONS,
    WAVES_FILENAME,
)

logger = logging.getLogger(__name__)

WAVE_COLUMN = "wave"
SPLIT_COLUMN = "split"
DATA_HASH_KEY = "data_hash"


def data_hash(df: pd.DataFrame) -> str:
    """Hash do conteúdo que determina o split: pares (uid, grupo), independente do rótulo.

    Assim o mesmo holdout vale para treinos com e sem a regra de gravidade.
    """
    pairs = sorted(zip(df[COL_UID].astype(int), df[COL_GROUP], strict=True))
    return hashlib.sha256(repr(pairs).encode("utf-8")).hexdigest()


def holdout_mask(df: pd.DataFrame, seed: int) -> pd.Series:
    """Marca (True) as linhas do holdout: um fold de ``StratifiedGroupKFold(5)``."""
    splitter = StratifiedGroupKFold(n_splits=HOLDOUT_FOLDS, shuffle=True, random_state=seed)
    _, test_idx = next(splitter.split(df, df[COL_LABEL], groups=df[COL_GROUP]))
    mask = pd.Series(False, index=df.index)
    mask.iloc[test_idx] = True
    return mask


def _group_order_key(group: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{group}".encode(), usedforsecurity=False).hexdigest()


def _assign_class_waves(
    rows_per_group: pd.Series, seed: int, fractions: tuple[float, ...]
) -> dict[str, int]:
    """Mapeia grupo -> onda para os grupos de uma única classe."""
    ordered = sorted(rows_per_group.index, key=lambda group: _group_order_key(group, seed))
    total = int(rows_per_group.sum())
    waves: dict[str, int] = {}
    allocated = 0
    for group in ordered:
        wave = next(k for k, frac in enumerate(fractions, start=1) if allocated < frac * total)
        waves[group] = wave
        allocated += int(rows_per_group[group])
    return waves


def assign_waves(
    train: pd.DataFrame, seed: int, fractions: tuple[float, ...] = WAVE_FRACTIONS
) -> pd.Series:
    """Atribui a cada linha do treino a menor onda que a contém (1..len(fractions))."""
    waves: dict[str, int] = {}
    for _, part in train.groupby(COL_LABEL):
        waves.update(_assign_class_waves(part.groupby(COL_GROUP).size(), seed, fractions))
    return train[COL_GROUP].map(waves).astype("Int64")


def make_splits(
    df: pd.DataFrame, seed: int, fractions: tuple[float, ...] = WAVE_FRACTIONS
) -> pd.DataFrame:
    """Gera ``uid, split, wave`` (``wave`` é nulo no holdout)."""
    is_holdout = holdout_mask(df, seed)
    splits = pd.DataFrame(
        {
            COL_UID: df[COL_UID].to_numpy(),
            SPLIT_COLUMN: is_holdout.map({True: SPLIT_HOLDOUT, False: SPLIT_TRAIN}).to_numpy(),
            WAVE_COLUMN: pd.array([pd.NA] * len(df), dtype="Int64"),
        }
    )
    train = df[~is_holdout]
    waves = assign_waves(train, seed, fractions)
    splits.loc[~is_holdout.to_numpy(), WAVE_COLUMN] = waves.to_numpy()
    return splits


def wave_counts(df: pd.DataFrame, splits: pd.DataFrame, n_waves: int) -> dict[str, Any]:
    """Contagens por classe do holdout e de cada onda (cumulativa)."""
    merged = df.merge(splits, on=COL_UID)
    holdout = merged[merged[SPLIT_COLUMN] == SPLIT_HOLDOUT]
    counts: dict[str, Any] = {"holdout": _class_counts(holdout), "waves": {}}
    for wave in range(1, n_waves + 1):
        subset = merged[(merged[SPLIT_COLUMN] == SPLIT_TRAIN) & (merged[WAVE_COLUMN] <= wave)]
        counts["waves"][str(wave)] = _class_counts(subset)
    return counts


def _class_counts(part: pd.DataFrame) -> dict[str, int]:
    counts = {str(k): int(v) for k, v in part[COL_LABEL].value_counts().items()}
    return {"total": len(part), **dict(sorted(counts.items()))}


def _reusable(splits_path: Path, waves_path: Path, expected_hash: str) -> bool:
    if not (splits_path.is_file() and waves_path.is_file()):
        return False
    state = json.loads(waves_path.read_text(encoding="utf-8"))
    return bool(state.get(DATA_HASH_KEY) == expected_hash)


def load_or_create_splits(
    df: pd.DataFrame, *, processed_dir: Path, state_dir: Path, seed: int
) -> pd.DataFrame:
    """Reutiliza ``splits.parquet`` se o hash dos dados bater; senão cria e persiste.

    Persiste também ``dataset.parquet`` e ``waves.json``. O holdout, uma vez criado, não muda
    enquanto os dados (uid + grupo) forem os mesmos.
    """
    splits_path = processed_dir / SPLITS_FILENAME
    waves_path = state_dir / WAVES_FILENAME
    current_hash = data_hash(df)
    processed_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_dir / DATASET_FILENAME, index=False)
    if _reusable(splits_path, waves_path, current_hash):
        logger.info("Split existente reutilizado (hash dos dados confere).")
        splits = pd.read_parquet(splits_path)
        _refresh_counts(df, splits, waves_path)
        return splits
    logger.info("Criando novo split (holdout + ondas).")
    splits = make_splits(df, seed)
    splits.to_parquet(splits_path, index=False)
    state = {
        DATA_HASH_KEY: current_hash,
        "seed": seed,
        "fractions": list(WAVE_FRACTIONS),
        **wave_counts(df, splits, len(WAVE_FRACTIONS)),
    }
    waves_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return splits


def select_wave(
    df: pd.DataFrame, splits: pd.DataFrame, wave: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve (treino cumulativo até a onda, holdout)."""
    merged = df.merge(splits, on=COL_UID)
    train = merged[(merged[SPLIT_COLUMN] == SPLIT_TRAIN) & (merged[WAVE_COLUMN] <= wave)]
    holdout = merged[merged[SPLIT_COLUMN] == SPLIT_HOLDOUT]
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def _refresh_counts(df: pd.DataFrame, splits: pd.DataFrame, waves_path: Path) -> None:
    """Recalcula as contagens por classe com os rótulos atuais (a pertinência fica congelada)."""
    state = json.loads(waves_path.read_text(encoding="utf-8"))
    state.update(wave_counts(df, splits, len(WAVE_FRACTIONS)))
    waves_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def holdout_hash(df: pd.DataFrame, splits: pd.DataFrame) -> str:
    """Identidade do conjunto de avaliação: hash dos pares (uid, rótulo) do holdout.

    Diferente de :func:`data_hash`, inclui o rótulo: duas versões só são comparáveis no gate se
    foram medidas nos **mesmos laudos com os mesmos rótulos**.
    """
    holdout_uids = splits.loc[splits[SPLIT_COLUMN] == SPLIT_HOLDOUT, COL_UID]
    holdout = df[df[COL_UID].isin(holdout_uids)]
    pairs = sorted(zip(holdout[COL_UID].astype(int), holdout[COL_LABEL], strict=True))
    return hashlib.sha256(repr(pairs).encode("utf-8")).hexdigest()
