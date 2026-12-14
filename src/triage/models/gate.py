"""Regras do quality gate: um candidato só vira campeão se não piorar nada que importa.

Função pura (sem E/S): recebe resumos de métricas já medidas no holdout e devolve a decisão
com os motivos em PT-BR. A leitura de disco e a gravação do ``gate.json`` ficam em
``triage.orchestration.steps``.
"""

from collections.abc import Callable
from typing import Any

from triage.config import ONNX_PARITY_PENDING_REASON

Summary = dict[str, Any]
ParityCheck = Callable[[], tuple[bool, str]]
"""Hook da paridade ONNX: devolve (aprovado, motivo)."""


def onnx_parity_pending() -> tuple[bool, str]:
    """Hook provisório: a checagem real de paridade ONNX entra na Etapa 4 (hoje sempre aprova)."""
    return True, ONNX_PARITY_PENDING_REASON


def summarize(
    *,
    version: str,
    wave: int | None,
    metrics: dict[str, Any],
    split_hash: str | None,
    reevaluated: bool = False,
) -> Summary:
    """Resumo enxuto de uma versão para o gate (e para o ``gate.json``)."""
    return {
        "version": version,
        "wave": wave,
        "f2_urgent": float(metrics["f2_urgent"]),
        "recall_urgent": float(metrics["recall_urgent"]),
        "urgent_as_normal_rate": float(metrics["urgent_as_normal_rate"]),
        "split_hash": split_hash,
        "reevaluated_on_current_holdout": reevaluated,
    }


def _pct(value: float) -> str:
    return f"{value:.2%}".replace(".", ",")


def _check(ok: bool, message: str, reasons: list[str]) -> bool:
    reasons.append(f"{'OK' if ok else 'FALHA'}: {message}")
    return ok


def decide_gate(
    candidate: Summary,
    champion: Summary | None,
    parity: ParityCheck = onnx_parity_pending,
) -> dict[str, Any]:
    """Decide a promoção.

    Regras (todas precisam passar): (a) F2 urgente do candidato >= o do campeão (empate promove);
    (b) taxa de urgente->normal do candidato <= a do campeão (empate promove); (c) os dois foram
    medidos no mesmo holdout (mesmo ``split_hash``); (d) paridade ONNX (hook da Etapa 4).
    Sem campeão, promove.
    """
    reasons: list[str] = []
    if champion is None:
        reasons.append("OK: não há campeão; a primeira versão é promovida.")
        return {"promote": True, "reasons": reasons, "checks": {"no_champion": True}}
    same_holdout = _check(
        candidate["split_hash"] is not None and candidate["split_hash"] == champion["split_hash"],
        "candidato e campeão medidos no mesmo holdout (split_hash idêntico).",
        reasons,
    )
    f2_ok = _check(
        candidate["f2_urgent"] >= champion["f2_urgent"],
        f"F2 urgente do candidato {candidate['f2_urgent']:.4f} >= campeão "
        f"{champion['f2_urgent']:.4f}.",
        reasons,
    )
    risk_ok = _check(
        candidate["urgent_as_normal_rate"] <= champion["urgent_as_normal_rate"],
        f"urgente->normal do candidato {_pct(candidate['urgent_as_normal_rate'])} <= campeão "
        f"{_pct(champion['urgent_as_normal_rate'])}.",
        reasons,
    )
    parity_ok, parity_reason = parity()
    _check(parity_ok, parity_reason, reasons)
    checks = {
        "same_holdout": same_holdout,
        "f2_urgent": f2_ok,
        "urgent_as_normal": risk_ok,
        "onnx_parity": parity_ok,
    }
    return {"promote": all(checks.values()), "reasons": reasons, "checks": checks}
