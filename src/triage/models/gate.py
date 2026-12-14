"""Regras do quality gate: um candidato só vira campeão se não piorar nada que importa.

Função pura (sem E/S): recebe resumos de métricas já medidas no holdout e devolve a decisão
com os motivos em PT-BR. A leitura de disco e a gravação do ``gate.json`` ficam em
``triage.orchestration.steps``.
"""

from typing import Any

from triage.config import PARITY_MAX_PROB_DIFF, PARITY_MIN_AGREEMENT

Summary = dict[str, Any]
Parity = dict[str, Any] | None
"""Bloco ``parity`` do metadata (ver ``ParityReport`` em ``export_onnx``) ou ``None``."""


def summarize(
    *,
    version: str,
    wave: int | None,
    metrics: dict[str, Any],
    split_hash: str | None,
    reevaluated: bool = False,
    parity: Parity = None,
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
        "onnx_parity": _parity_summary(parity),
    }


def _parity_summary(parity: Parity) -> dict[str, Any] | None:
    if parity is None:
        return None
    keys = ("passed", "class_agreement", "max_abs_prob_diff", "n_samples", "error")
    return {key: parity[key] for key in keys if key in parity}


def _pct(value: float) -> str:
    return f"{value:.2%}".replace(".", ",")


def _check(ok: bool, message: str, reasons: list[str]) -> bool:
    reasons.append(f"{'OK' if ok else 'FALHA'}: {message}")
    return ok


def check_parity_requirement(parity: Parity) -> tuple[bool, str]:
    """Paridade ONNX como requisito: sem ONNX válido ou fora do critério, não promove."""
    if parity is None:
        return False, "paridade ONNX: o candidato não tem ONNX exportado (rode a exportação)."
    if "error" in parity:
        return False, f"paridade ONNX: exportação falhou ({parity['error']})."
    agreement, diff = float(parity["class_agreement"]), float(parity["max_abs_prob_diff"])
    ok = bool(parity["passed"])
    return ok, (
        f"paridade ONNX: concordância de classe {_pct(agreement)} (mínimo "
        f"{_pct(PARITY_MIN_AGREEMENT)}) e diferença máxima de probabilidade {diff:.2e} "
        f"(limite {PARITY_MAX_PROB_DIFF:.0e}) em {parity['n_samples']} laudos."
    )


def decide_gate(candidate: Summary, champion: Summary | None) -> dict[str, Any]:
    """Decide a promoção.

    Regras (todas precisam passar): (a) F2 urgente do candidato >= o do campeão (empate promove);
    (b) taxa de urgente->normal do candidato <= a do campeão (empate promove); (c) os dois foram
    medidos no mesmo holdout (mesmo ``split_hash``); (d) o candidato tem ONNX válido e passa no
    critério de paridade com o scikit-learn. Sem campeão, (a) a (c) não se aplicam, mas (d) sim:
    nenhuma versão sem ONNX equivalente vira campeã.
    """
    reasons: list[str] = []
    parity_ok, parity_reason = check_parity_requirement(candidate.get("onnx_parity"))
    if champion is None:
        reasons.append("OK: não há campeão; critérios de métrica não se aplicam.")
        _check(parity_ok, parity_reason, reasons)
        return {
            "promote": parity_ok,
            "reasons": reasons,
            "checks": {"no_champion": True, "onnx_parity": parity_ok},
        }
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
    _check(parity_ok, parity_reason, reasons)
    checks = {
        "same_holdout": same_holdout,
        "f2_urgent": f2_ok,
        "urgent_as_normal": risk_ok,
        "onnx_parity": parity_ok,
    }
    return {"promote": all(checks.values()), "reasons": reasons, "checks": checks}
