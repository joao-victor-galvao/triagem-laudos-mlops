import pandas as pd
import pytest

from triage.data import validate
from triage.data.validate import DataValidationError, validate_dataset


def _frame(n: int = 100, urgent: int = 10) -> pd.DataFrame:
    labels = ["urgente"] * urgent + ["normal"] * ((n - urgent) // 2)
    labels += ["atencao"] * (n - len(labels))
    return pd.DataFrame(
        {
            "uid": list(range(n)),
            "text": [f"texto {i}" for i in range(n)],
            "label": labels,
            "group": [f"g{i}" for i in range(n)],
        }
    )


@pytest.fixture(autouse=True)
def small_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validate, "MIN_ROWS", 50)


def test_valid_dataset_passes() -> None:
    report = validate_dataset(_frame())

    assert report.n_rows == 100
    assert report.class_counts["urgente"] == 10
    assert report.urgent_ratio == pytest.approx(0.10)


def test_missing_column() -> None:
    with pytest.raises(DataValidationError, match="colunas ausentes: group"):
        validate_dataset(_frame().drop(columns="group"))


def test_wrong_dtype() -> None:
    frame = _frame()
    frame["uid"] = frame["uid"].astype(float)

    with pytest.raises(DataValidationError, match="'uid' deve ser inteira"):
        validate_dataset(frame)


def test_too_few_rows() -> None:
    with pytest.raises(DataValidationError, match="poucas linhas: 30"):
        validate_dataset(_frame(n=30, urgent=3))


def test_missing_class() -> None:
    frame = _frame()
    frame["label"] = frame["label"].replace("atencao", "normal")

    with pytest.raises(DataValidationError, match="classes ausentes: atencao"):
        validate_dataset(frame)


@pytest.mark.parametrize("urgent", [1, 40])
def test_urgent_ratio_out_of_range(urgent: int) -> None:
    with pytest.raises(DataValidationError, match="proporção de urgentes"):
        validate_dataset(_frame(urgent=urgent))


def test_empty_text() -> None:
    frame = _frame()
    frame.loc[3, "text"] = "  "

    with pytest.raises(DataValidationError, match="1 laudo"):
        validate_dataset(frame)


def test_unknown_label() -> None:
    frame = _frame()
    frame.loc[0, "label"] = "critico"

    with pytest.raises(DataValidationError, match="rótulos desconhecidos: critico"):
        validate_dataset(frame)
