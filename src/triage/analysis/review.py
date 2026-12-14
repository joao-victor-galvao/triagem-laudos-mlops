"""Revisão manual direcionada das discordâncias no eixo urgente (MeSH x LLM).

O código só amostra os casos, valida o vocabulário da adjudicação e resume o resultado. Nenhum
texto de laudo é gravado: ``manual_review.csv`` tem só IDs, rótulos, termos MeSH, veredito e
código de motivo (o dataset tem licença CC BY-NC-ND).
"""

from typing import Any

import pandas as pd

from triage.analysis.second_labeler import COL_LLM_LABEL
from triage.analysis.stats import wilson_interval
from triage.config import (
    COL_LABEL,
    COL_MESH,
    COL_UID,
    LABEL_NOISE_MAX_RATE,
    REVIEW_COLUMNS,
    REVIEW_DIR_LLM_URGENT,
    REVIEW_DIR_MESH_URGENT,
    REVIEW_DIRECTIONS,
    REVIEW_PER_DIRECTION,
    REVIEW_REASONS,
    REVIEW_VERDICTS,
)
from triage.labels import Label

COL_DIRECTION = "direction"


def discordances(merged: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Casos por direção: MeSH urgente x LLM não urgente, e LLM urgente x MeSH não urgente."""
    urgent = Label.URGENT.value
    mesh_urgent = merged[COL_LABEL] == urgent
    llm_urgent = merged[COL_LLM_LABEL] == urgent
    return {
        REVIEW_DIR_MESH_URGENT: merged[mesh_urgent & ~llm_urgent],
        REVIEW_DIR_LLM_URGENT: merged[~mesh_urgent & llm_urgent],
    }


def sample_cases(
    merged: pd.DataFrame, seed: int, per_direction: int = REVIEW_PER_DIRECTION
) -> pd.DataFrame:
    """Amostra aleatória (semente fixa) de até ``per_direction`` casos por direção."""
    parts = []
    for direction, cases in discordances(merged).items():
        chosen = cases.sample(n=min(per_direction, len(cases)), random_state=seed)
        parts.append(chosen.assign(**{COL_DIRECTION: direction}).sort_values(COL_UID))
    return pd.concat(parts, ignore_index=True)


def assemble_review(
    sample: pd.DataFrame, raw: pd.DataFrame, verdicts: pd.DataFrame
) -> pd.DataFrame:
    """Monta o CSV final: amostra + termos MeSH + veredito e motivo (validados).

    Args:
        sample: saída de :func:`sample_cases`.
        raw: laudos brutos (só a coluna ``MeSH`` é usada).
        verdicts: colunas ``report_id``, ``verdict`` e ``reason_code``.

    Raises:
        ValueError: se faltar veredito para algum caso ou houver valor fora do vocabulário.
    """
    mesh = raw[[COL_UID, COL_MESH]].rename(columns={COL_MESH: "mesh_terms"})
    frame = sample.merge(mesh, on=COL_UID, how="left").rename(
        columns={COL_UID: "report_id", COL_LABEL: "mesh_label"}
    )
    frame = frame.merge(verdicts, on="report_id", how="left")
    review = frame[list(REVIEW_COLUMNS)]
    validate_review(review)
    return review


def validate_review(review: pd.DataFrame) -> None:
    """Confere colunas, vocabulário fechado e ausência de lacunas.

    Raises:
        ValueError: em qualquer violação (o CSV nunca aceita texto livre).
    """
    if list(review.columns) != list(REVIEW_COLUMNS):
        msg = f"Colunas inválidas: {list(review.columns)}; esperado {list(REVIEW_COLUMNS)}."
        raise ValueError(msg)
    allowed = {
        "direction": REVIEW_DIRECTIONS,
        "verdict": REVIEW_VERDICTS,
        "reason_code": REVIEW_REASONS,
    }
    for column, values in allowed.items():
        invalid = set(review[column].dropna()) - set(values)
        if invalid or review[column].isna().any():
            msg = f"Valores inválidos ou ausentes em '{column}': {sorted(invalid)}."
            raise ValueError(msg)


def summarize_review(
    review: pd.DataFrame, population: dict[str, int], both_urgent: int
) -> dict[str, Any]:
    """Contagens por veredito e motivo, taxa de ``llm_correto`` (Wilson) e extrapolação.

    ``population`` traz o total de casos de cada direção. A extrapolação multiplica a taxa de
    ``llm_correto`` da amostra pelo total da direção (com o intervalo de Wilson); é uma estimativa
    **do que a revisão enxerga**: erros em que MeSH e LLM concordam nunca foram lidos.
    """
    validate_review(review)
    llm_wins = review["verdict"] == "llm_correto"
    overall = _rate(int(llm_wins.sum()), len(review))
    by_direction = {}
    for direction in REVIEW_DIRECTIONS:
        part = review[review["direction"] == direction]
        wins = int((part["verdict"] == "llm_correto").sum())
        rate = _rate(wins, len(part))
        total = population[direction]
        open_cases = int(part["verdict"].isin(["llm_correto", "ambiguo"]).sum())
        by_direction[direction] = {
            "n_reviewed": len(part),
            "n_population": total,
            "verdicts": {k: int(v) for k, v in part["verdict"].value_counts().items()},
            "reasons": {k: int(v) for k, v in part["reason_code"].value_counts().items()},
            "llm_correct": rate,
            "llm_correct_or_ambiguous": _rate(open_cases, len(part)),
            "estimated_llm_correct_in_population": {
                "low": rate["ci95"][0] * total,
                "point": rate["rate"] * total,
                "high": rate["ci95"][1] * total,
            },
        }
    return {
        "axis_noise": _axis_noise(by_direction, both_urgent),
        "n_reviewed": len(review),
        "verdicts": {k: int(v) for k, v in review["verdict"].value_counts().items()},
        "reasons": {k: int(v) for k, v in review["reason_code"].value_counts().items()},
        "llm_correct_overall": overall,
        "by_direction": by_direction,
    }


def _rate(successes: int, n: int) -> dict[str, Any]:
    low, high = wilson_interval(successes, n)
    return {
        "successes": successes,
        "n": n,
        "rate": successes / n if n else 0.0,
        "ci95": [low, high],
    }


def _axis_noise(by_direction: dict[str, Any], both_urgent: int) -> dict[str, Any]:
    """Taxa estimada de rótulos claramente errados no eixo urgente.

    Numerador: ``llm_correto`` extrapolado nas duas direções (o MeSH contradito pela leitura).
    Denominador: laudos que algum dos dois rotuladores chama de urgente (união). Os limites do
    intervalo somam os de cada direção (aproximação conservadora, mais larga que a exata).
    """
    parts = [d["estimated_llm_correct_in_population"] for d in by_direction.values()]
    denominator = both_urgent + sum(d["n_population"] for d in by_direction.values())
    estimate = {
        key: sum(part[key] for part in parts) / denominator for key in ("low", "point", "high")
    }
    upper = sum(
        d["llm_correct_or_ambiguous"]["rate"] * d["n_population"] for d in by_direction.values()
    )
    return {
        "denominator_union_urgent": denominator,
        **estimate,
        "upper_scenario_ambiguous_as_error": upper / denominator,
        "criterion_max_rate": LABEL_NOISE_MAX_RATE,
        "point_within_criterion": bool(estimate["point"] <= LABEL_NOISE_MAX_RATE),
        "ci_within_criterion": bool(estimate["high"] <= LABEL_NOISE_MAX_RATE),
    }
