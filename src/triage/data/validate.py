"""Validação do dataset processado (usada no pipeline e, depois, na DAG)."""

from dataclasses import dataclass, field

import pandas as pd

from triage.config import (
    COL_GROUP,
    COL_LABEL,
    COL_TEXT,
    COL_UID,
    DATASET_COLUMNS,
    MIN_ROWS,
    URGENT_RATIO_RANGE,
)
from triage.labels import LABEL_VALUES, Label


class DataValidationError(ValueError):
    """O dataset violou ao menos uma regra de validação (a mensagem lista todas)."""


@dataclass(frozen=True)
class ValidationReport:
    """Resultado de uma validação bem-sucedida."""

    n_rows: int
    class_counts: dict[str, int]
    urgent_ratio: float
    issues: list[str] = field(default_factory=list)


def _check_schema(df: pd.DataFrame) -> list[str]:
    missing = [column for column in DATASET_COLUMNS if column not in df.columns]
    if missing:
        return [f"colunas ausentes: {', '.join(missing)}"]
    issues = []
    if not pd.api.types.is_integer_dtype(df[COL_UID]):
        issues.append(f"coluna '{COL_UID}' deve ser inteira")
    for column in (COL_TEXT, COL_LABEL, COL_GROUP):
        if not pd.api.types.is_string_dtype(df[column]):
            issues.append(f"coluna '{column}' deve ser texto")
    return issues


def _check_content(df: pd.DataFrame) -> list[str]:
    issues = []
    if len(df) < MIN_ROWS:
        issues.append(f"poucas linhas: {len(df)} (mínimo {MIN_ROWS})")
    empty = int((df[COL_TEXT].str.strip() == "").sum())
    if empty:
        issues.append(f"{empty} laudo(s) com texto vazio")
    unknown = sorted(set(df[COL_LABEL]) - set(LABEL_VALUES))
    if unknown:
        issues.append(f"rótulos desconhecidos: {', '.join(unknown)}")
    absent = sorted(set(LABEL_VALUES) - set(df[COL_LABEL]))
    if absent:
        issues.append(f"classes ausentes: {', '.join(absent)}")
    return issues


def _check_urgent_ratio(df: pd.DataFrame) -> list[str]:
    low, high = URGENT_RATIO_RANGE
    ratio = float((df[COL_LABEL] == Label.URGENT.value).mean()) if len(df) else 0.0
    if low <= ratio <= high:
        return []
    return [f"proporção de urgentes {ratio:.1%} fora da faixa [{low:.0%}, {high:.0%}]"]


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    """Valida esquema, tamanho, classes, proporção de urgentes e textos vazios.

    Raises:
        DataValidationError: com todos os problemas encontrados.
    """
    issues = _check_schema(df)
    if not issues:
        issues = _check_content(df) + _check_urgent_ratio(df)
    if issues:
        raise DataValidationError("Dataset inválido: " + "; ".join(issues))
    counts = {str(k): int(v) for k, v in df[COL_LABEL].value_counts().items()}
    return ValidationReport(
        n_rows=len(df),
        class_counts=counts,
        urgent_ratio=counts.get(Label.URGENT.value, 0) / len(df),
    )
