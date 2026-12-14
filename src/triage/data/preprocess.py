"""Limpeza de texto e construção do dataset de treino a partir dos laudos brutos."""

import hashlib
import logging
import re

import pandas as pd

from triage.config import (
    ANONYMIZATION_PATTERN,
    COL_FINDINGS,
    COL_GROUP,
    COL_IMPRESSION,
    COL_LABEL,
    COL_MESH,
    COL_TEXT,
    COL_UID,
    DATASET_COLUMNS,
)
from triage.data.labeling import label_from_mesh
from triage.labels import SEVERITY_ORDER, severity_rank

logger = logging.getLogger(__name__)

_ANONYMIZATION = re.compile(ANONYMIZATION_PATTERN)
_WHITESPACE = re.compile(r"\s+")

CONFLICTS_ATTR = "conflicts_resolved"
"""Chave em ``DataFrame.attrs`` com o nº de linhas cujo rótulo foi elevado por conflito."""


def clean_text(text: str) -> str:
    """Limpa um laudo: remove tokens ``XXXX``, põe em minúsculas e colapsa espaços.

    É a **única** função de limpeza do projeto: treino e inferência a usam igual.
    """
    without_tokens = _ANONYMIZATION.sub(" ", text)
    return _WHITESPACE.sub(" ", without_tokens.lower()).strip()


def text_group(clean: str) -> str:
    """Identificador de grupo (SHA-1) de um texto já limpo; textos iguais têm o mesmo grupo."""
    return hashlib.sha1(clean.encode("utf-8"), usedforsecurity=False).hexdigest()


def _join_text(raw: pd.DataFrame) -> pd.Series:
    """Concatena ``findings`` e ``impression`` (NaN vira vazio) e limpa."""
    findings = raw[COL_FINDINGS].fillna("").astype(str)
    impression = raw[COL_IMPRESSION].fillna("").astype(str)
    return (findings + " " + impression).map(clean_text)


def _label_series(raw: pd.DataFrame, *, use_severity: bool) -> pd.Series:
    mesh = raw[COL_MESH].fillna("").astype(str)
    labels = [label_from_mesh(value, use_severity=use_severity) for value in mesh]
    return pd.Series(labels, index=raw.index, dtype="object")


def resolve_conflicts(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Unifica o rótulo de textos idênticos: voto da maioria; empate vai ao mais grave.

    Uma anotação isolada divergente não contamina um grupo grande (49 normais e 1 atenção
    ficam normais). Em empate (ex.: 1 x 1) vale o rótulo mais grave, decisão conservadora.

    Returns:
        O DataFrame ajustado e quantas linhas tiveram o rótulo alterado.
    """
    rank = df[COL_LABEL].map(severity_rank).rename("rank")
    votes = rank.groupby([df[COL_GROUP], rank]).size().rename("votes").reset_index()
    winners = votes.sort_values(["votes", "rank"]).groupby(COL_GROUP).tail(1)
    winning_rank = df[COL_GROUP].map(winners.set_index(COL_GROUP)["rank"])
    changed = int((rank != winning_rank).sum())
    resolved = df.copy()
    resolved[COL_LABEL] = winning_rank.map(lambda value: SEVERITY_ORDER[int(value)].value)
    return resolved, changed


def build_dataset(raw: pd.DataFrame, *, use_severity: bool = True) -> pd.DataFrame:
    """Constrói o dataset ``uid, text, label, group`` a partir dos laudos brutos.

    Só ``findings`` e ``impression`` formam o texto. ``MeSH`` serve apenas ao rótulo; ``Problems``,
    ``indication`` e ``comparison`` nunca chegam ao resultado. O nº de linhas com rótulo
    ajustado por conflito fica em ``result.attrs["conflicts_resolved"]`` e no log.
    """
    frame = pd.DataFrame(
        {
            COL_UID: raw[COL_UID],
            COL_TEXT: _join_text(raw),
            COL_LABEL: _label_series(raw, use_severity=use_severity),
        }
    )
    frame = frame[(frame[COL_TEXT] != "") & frame[COL_LABEL].notna()]
    frame[COL_LABEL] = frame[COL_LABEL].map(lambda label: label.value)
    frame[COL_GROUP] = frame[COL_TEXT].map(text_group)
    frame, conflicts = resolve_conflicts(frame)
    logger.info(
        "Dataset: %d laudos rotulados; %d com rótulo ajustado por conflito.", len(frame), conflicts
    )
    result = frame[list(DATASET_COLUMNS)].reset_index(drop=True)
    result.attrs[CONFLICTS_ATTR] = conflicts
    return result
