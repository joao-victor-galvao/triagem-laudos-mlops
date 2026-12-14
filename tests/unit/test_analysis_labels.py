from pathlib import Path

import pandas as pd
import pytest

from synthetic import make_llm, make_raw
from triage.analysis import second_labeler
from triage.analysis.agreement import agreement_report, merge_labels, top_mesh_terms
from triage.analysis.second_labeler import COL_LLM_LABEL, download_llm_labels, llm_to_urgency
from triage.config import LLM_LABELS_FILENAME
from triage.data.preprocess import build_dataset


def _llm(**present: str) -> pd.DataFrame:
    base = make_llm(make_raw((1, 1, 1)))
    row = {col: "absent" for col in base.columns}
    row["report_id"] = 1
    row.update(present)
    return pd.DataFrame([row])


def test_urgent_when_an_acute_finding_is_present() -> None:
    assert llm_to_urgency(_llm(Pneumothorax="present")).iloc[0] == "urgente"
    assert (
        llm_to_urgency(_llm(Fracture="present", **{"No Finding": "present"})).iloc[0] == "urgente"
    )


def test_normal_only_without_other_findings() -> None:
    assert llm_to_urgency(_llm(**{"No Finding": "present"})).iloc[0] == "normal"
    both = _llm(**{"No Finding": "present", "Atelectasis": "present"})
    assert llm_to_urgency(both).iloc[0] == "atencao"


def test_uncertain_finding_is_not_urgent() -> None:
    assert llm_to_urgency(_llm(Pneumonia="uncertain")).iloc[0] == "atencao"


def test_download_skips_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / LLM_LABELS_FILENAME).write_text("x", encoding="utf-8")
    monkeypatch.setattr(second_labeler, "_download_from_kaggle", lambda _: pytest.fail("baixou"))
    assert download_llm_labels(tmp_path).name == LLM_LABELS_FILENAME


def test_download_fetches_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(directory: Path) -> None:
        (directory / f"{LLM_LABELS_FILENAME}.zip").write_text("x", encoding="utf-8")

    monkeypatch.setattr(second_labeler, "_download_from_kaggle", fake)
    assert download_llm_labels(tmp_path).name.endswith(".zip")


def test_download_fails_when_nothing_appears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(second_labeler, "_download_from_kaggle", lambda _: None)
    with pytest.raises(FileNotFoundError):
        download_llm_labels(tmp_path)


def test_agreement_is_perfect_when_labelers_match() -> None:
    raw = make_raw((40, 40, 20))
    dataset = build_dataset(raw)
    llm = make_llm(raw, flip_every=None)
    merged = merge_labels(dataset, llm)
    report = agreement_report(merged, raw)
    assert report["n"] == len(dataset)
    assert report["accuracy"] > 0.99
    assert report["kappa"] > 0.99
    assert report["urgent_axis"]["mesh_only"] == report["urgent_axis"]["llm_only"] == 0


def test_agreement_counts_discordances() -> None:
    raw = make_raw((40, 40, 20))
    merged = merge_labels(build_dataset(raw), make_llm(raw, flip_every=5))
    report = agreement_report(merged, raw)
    assert report["accuracy"] < 1.0
    assert sum(sum(row) for row in report["confusion_matrix_mesh_rows_llm_cols"]) == len(merged)
    assert COL_LLM_LABEL in merged.columns


def test_top_mesh_terms_ignores_normal_and_drop_terms() -> None:
    raw = make_raw((5, 5, 5))
    terms = top_mesh_terms(raw, raw["uid"].tolist())
    assert "normal" not in terms
    assert "granuloma" in terms
