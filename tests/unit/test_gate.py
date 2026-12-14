from typing import Any

import pytest

from triage.models.gate import check_parity_requirement, decide_gate, summarize

HASH = "abc"
GOOD_PARITY = {
    "passed": True,
    "class_agreement": 1.0,
    "max_abs_prob_diff": 1e-7,
    "n_samples": 746,
    "n_disagreements": 0,
}


def _summary(
    f2: float,
    rate: float,
    split_hash: str | None = HASH,
    version: str = "v",
    parity: dict[str, Any] | None = GOOD_PARITY,
) -> Any:
    metrics = {"f2_urgent": f2, "recall_urgent": 0.9, "urgent_as_normal_rate": rate}
    return summarize(version=version, wave=1, metrics=metrics, split_hash=split_hash, parity=parity)


def test_no_champion_promotes() -> None:
    decision = decide_gate(_summary(0.5, 0.1), None)
    assert decision["promote"] is True
    assert "não há campeão" in decision["reasons"][0]


def test_no_champion_still_requires_onnx_parity() -> None:
    decision = decide_gate(_summary(0.5, 0.1, parity=None), None)
    assert decision["promote"] is False
    assert decision["checks"]["onnx_parity"] is False


def test_better_f2_and_lower_risk_promotes() -> None:
    decision = decide_gate(_summary(0.75, 0.01), _summary(0.70, 0.02))
    assert decision["promote"] is True
    assert all(decision["checks"].values())
    assert any("paridade ONNX" in reason for reason in decision["reasons"])


def test_tie_promotes() -> None:
    assert decide_gate(_summary(0.70, 0.02), _summary(0.70, 0.02))["promote"] is True


def test_worse_f2_is_rejected() -> None:
    decision = decide_gate(_summary(0.69, 0.01), _summary(0.70, 0.02))
    assert decision["promote"] is False
    assert decision["checks"]["f2_urgent"] is False
    assert any(reason.startswith("FALHA: F2") for reason in decision["reasons"])


def test_worse_urgent_to_normal_is_rejected_even_with_better_f2() -> None:
    decision = decide_gate(_summary(0.80, 0.03), _summary(0.70, 0.02))
    assert decision["promote"] is False
    assert decision["checks"]["urgent_as_normal"] is False
    assert decision["checks"]["f2_urgent"] is True


@pytest.mark.parametrize("other", ["different", None])
def test_divergent_or_missing_split_hash_is_rejected(other: str | None) -> None:
    decision = decide_gate(_summary(0.9, 0.0), _summary(0.5, 0.5, split_hash=other))
    assert decision["promote"] is False
    assert decision["checks"]["same_holdout"] is False


def test_candidate_without_split_hash_is_rejected() -> None:
    decision = decide_gate(_summary(0.9, 0.0, split_hash=None), _summary(0.5, 0.5, split_hash=None))
    assert decision["promote"] is False


def test_candidate_without_onnx_cannot_be_promoted() -> None:
    decision = decide_gate(_summary(0.9, 0.0, parity=None), _summary(0.5, 0.5))
    assert decision["promote"] is False
    assert decision["checks"]["onnx_parity"] is False
    assert any("não tem ONNX" in reason for reason in decision["reasons"])


def test_candidate_outside_parity_criterion_is_rejected() -> None:
    bad = {**GOOD_PARITY, "passed": False, "class_agreement": 0.97, "max_abs_prob_diff": 0.02}
    decision = decide_gate(_summary(0.9, 0.0, parity=bad), _summary(0.5, 0.5))
    assert decision["promote"] is False
    assert decision["checks"]["onnx_parity"] is False
    assert any(reason.startswith("FALHA: paridade ONNX") for reason in decision["reasons"])


def test_failed_export_is_explicit_in_reasons() -> None:
    ok, reason = check_parity_requirement({"passed": False, "error": "operador sem suporte"})
    assert ok is False
    assert "operador sem suporte" in reason


def test_summarize_keeps_only_parity_essentials() -> None:
    summary = _summary(0.7, 0.0)
    assert summary["onnx_parity"]["passed"] is True
    assert "mean_abs_prob_diff" not in summary["onnx_parity"]
    assert _summary(0.7, 0.0, parity=None)["onnx_parity"] is None
