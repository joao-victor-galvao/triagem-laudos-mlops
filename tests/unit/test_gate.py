from typing import Any

import pytest

from triage.config import ONNX_PARITY_PENDING_REASON
from triage.models.gate import decide_gate, onnx_parity_pending, summarize

HASH = "abc"


def _summary(f2: float, rate: float, split_hash: str | None = HASH, version: str = "v") -> Any:
    metrics = {"f2_urgent": f2, "recall_urgent": 0.9, "urgent_as_normal_rate": rate}
    return summarize(version=version, wave=1, metrics=metrics, split_hash=split_hash)


def test_no_champion_promotes() -> None:
    decision = decide_gate(_summary(0.5, 0.1), None)
    assert decision["promote"] is True
    assert "não há campeão" in decision["reasons"][0]


def test_better_f2_and_lower_risk_promotes() -> None:
    decision = decide_gate(_summary(0.75, 0.01), _summary(0.70, 0.02))
    assert decision["promote"] is True
    assert all(decision["checks"].values())
    assert any(ONNX_PARITY_PENDING_REASON in reason for reason in decision["reasons"])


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


def test_parity_hook_can_veto() -> None:
    decision = decide_gate(
        _summary(0.9, 0.0), _summary(0.5, 0.5), parity=lambda: (False, "paridade falhou")
    )
    assert decision["promote"] is False
    assert decision["checks"]["onnx_parity"] is False


def test_default_parity_hook_always_approves_with_reason() -> None:
    assert onnx_parity_pending() == (True, ONNX_PARITY_PENDING_REASON)
