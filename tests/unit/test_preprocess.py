import pandas as pd

from synthetic import make_raw
from triage.config import DATASET_COLUMNS
from triage.data.preprocess import CONFLICTS_ATTR, build_dataset, clean_text, resolve_conflicts


def test_clean_text() -> None:
    assert clean_text("  The XXXX  LUNGS\nare XXXXXX clear. ") == "the lungs are clear."
    assert clean_text("Mixed-case XXXX-year-old") == "mixed-case -year-old"


def test_clean_text_is_idempotent() -> None:
    once = clean_text("A  XXXX B")
    assert clean_text(once) == once


def _raw(rows: list[tuple[int, str, object, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["uid", "MeSH", "findings", "impression"])


def test_build_dataset_drops_empty_and_unlabeled() -> None:
    raw = _raw(
        [
            (1, "normal", "Clear lungs.", None),
            (2, "No Indexing", "Something.", None),
            (3, "normal", None, None),
            (4, "Pneumonia", float("nan"), "Right pneumonia."),
        ]
    )

    dataset = build_dataset(raw)

    assert list(dataset["uid"]) == [1, 4]
    assert list(dataset["label"]) == ["normal", "urgente"]
    assert list(dataset.columns) == list(DATASET_COLUMNS)


def test_conflicting_labels_get_most_severe() -> None:
    raw = _raw(
        [
            (1, "normal", "Same text.", ""),
            (2, "Granuloma", "Same text.", ""),
            (3, "Pneumothorax", "Same text.", ""),
            (4, "normal", "Other text.", ""),
        ]
    )

    dataset = build_dataset(raw)

    assert list(dataset["label"]) == ["urgente", "urgente", "urgente", "normal"]
    assert dataset.attrs[CONFLICTS_ATTR] == 2
    assert dataset["group"].nunique() == 2


def test_resolve_conflicts_counts_changes() -> None:
    frame = pd.DataFrame({"label": ["normal", "atencao"], "group": ["g", "g"]})

    resolved, changed = resolve_conflicts(frame)

    assert changed == 1
    assert list(resolved["label"]) == ["atencao", "atencao"]


def test_forbidden_columns_never_reach_features() -> None:
    dataset = build_dataset(make_raw())

    assert set(dataset.columns) == set(DATASET_COLUMNS)
    joined = " ".join(dataset["text"])
    assert "secret" not in joined


def test_severity_flag_changes_label() -> None:
    raw = _raw([(1, "Pleural Effusion/small", "Small effusion.", "")])

    assert build_dataset(raw)["label"].iloc[0] == "atencao"
    assert build_dataset(raw, use_severity=False)["label"].iloc[0] == "urgente"
