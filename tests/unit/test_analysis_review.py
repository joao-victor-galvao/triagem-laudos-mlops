import csv
from pathlib import Path

import pandas as pd
import pytest

from synthetic import make_llm, make_raw
from triage.analysis.agreement import merge_labels
from triage.analysis.review import (
    assemble_review,
    discordances,
    sample_cases,
    summarize_review,
    validate_review,
)
from triage.config import (
    REVIEW_COLUMNS,
    REVIEW_DIR_LLM_URGENT,
    REVIEW_DIR_MESH_URGENT,
    REVIEW_FILENAME,
    REVIEW_REASONS,
    REVIEW_VERDICTS,
)
from triage.data.preprocess import build_dataset

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def raw() -> pd.DataFrame:
    return make_raw((60, 60, 40))


@pytest.fixture
def merged(raw: pd.DataFrame) -> pd.DataFrame:
    return merge_labels(build_dataset(raw), make_llm(raw, flip_every=4))


def _verdicts(sample: pd.DataFrame) -> pd.DataFrame:
    verdicts = [REVIEW_VERDICTS[i % 3] for i in range(len(sample))]
    return pd.DataFrame(
        {"report_id": sample["uid"], "verdict": verdicts, "reason_code": REVIEW_REASONS[0]}
    )


def test_sample_is_deterministic_and_balanced(merged: pd.DataFrame) -> None:
    first, second = sample_cases(merged, seed=7, per_direction=5), sample_cases(merged, 7, 5)
    pd.testing.assert_frame_equal(first, second)
    assert first["direction"].value_counts().to_dict() == {
        REVIEW_DIR_MESH_URGENT: 5,
        REVIEW_DIR_LLM_URGENT: 5,
    }


def test_sample_takes_all_cases_when_fewer_than_requested(merged: pd.DataFrame) -> None:
    cases = discordances(merged)
    sample = sample_cases(merged, seed=1, per_direction=10_000)
    assert len(sample) == sum(len(part) for part in cases.values())


def test_assemble_has_only_allowed_columns_and_no_report_text(
    merged: pd.DataFrame, raw: pd.DataFrame
) -> None:
    sample = sample_cases(merged, seed=1, per_direction=4)
    review = assemble_review(sample, raw, _verdicts(sample))
    assert tuple(review.columns) == REVIEW_COLUMNS
    assert "SECRET" not in review.to_csv()
    assert review["mesh_terms"].str.len().max() < 120


def test_assemble_rejects_missing_verdict(merged: pd.DataFrame, raw: pd.DataFrame) -> None:
    sample = sample_cases(merged, seed=1, per_direction=4)
    with pytest.raises(ValueError, match="verdict"):
        assemble_review(sample, raw, _verdicts(sample).iloc[:-1])


def test_validate_rejects_free_text_and_extra_columns(
    merged: pd.DataFrame, raw: pd.DataFrame
) -> None:
    sample = sample_cases(merged, seed=1, per_direction=3)
    review = assemble_review(sample, raw, _verdicts(sample))
    with pytest.raises(ValueError, match="Colunas"):
        validate_review(review.assign(text="laudo"))
    with pytest.raises(ValueError, match="reason_code"):
        validate_review(review.assign(reason_code="texto livre do laudo"))


def test_summary_counts_and_wilson(merged: pd.DataFrame, raw: pd.DataFrame) -> None:
    sample = sample_cases(merged, seed=1, per_direction=6)
    review = assemble_review(sample, raw, _verdicts(sample))
    population = {d: len(p) for d, p in discordances(merged).items()}
    summary = summarize_review(review, population, both_urgent=10)
    assert summary["n_reviewed"] == 12
    assert sum(summary["verdicts"].values()) == 12
    wins = summary["llm_correct_overall"]
    assert wins["successes"] == 4
    assert wins["ci95"][0] < wins["rate"] < wins["ci95"][1]
    noise = summary["axis_noise"]
    assert noise["low"] <= noise["point"] <= noise["high"]
    assert noise["upper_scenario_ambiguous_as_error"] >= noise["point"]


def test_committed_review_csv_has_no_report_text() -> None:
    path = REPO / "reports" / "dataset" / REVIEW_FILENAME
    if not path.is_file():
        pytest.skip("revisão manual ainda não gerada")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == REVIEW_COLUMNS
        rows = list(reader)
    assert len(rows) <= 2 * 30
    assert {row["verdict"] for row in rows} <= set(REVIEW_VERDICTS)
    assert {row["reason_code"] for row in rows} <= set(REVIEW_REASONS)
    assert max(len(row["mesh_terms"]) for row in rows) < 500
