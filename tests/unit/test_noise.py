import pandas as pd
import pytest

from triage.data.noise import shuffle_labels


def _frame(n: int = 200) -> pd.DataFrame:
    labels = ["normal", "atencao", "urgente", "normal"] * (n // 4)
    return pd.DataFrame({"uid": range(n), "text": ["t"] * n, "label": labels})


def test_zero_noise_is_identity_copy() -> None:
    df = _frame()
    out = shuffle_labels(df, 0.0, seed=1)
    pd.testing.assert_frame_equal(out, df)
    assert out is not df


def test_noise_is_deterministic_and_does_not_mutate_input() -> None:
    df = _frame()
    original = df.copy()
    first = shuffle_labels(df, 0.3, seed=7)
    second = shuffle_labels(df, 0.3, seed=7)
    other = shuffle_labels(df, 0.3, seed=8)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(df, original)
    assert not first["label"].equals(other["label"])


def test_noise_changes_bounded_fraction_and_keeps_class_distribution() -> None:
    df = _frame()
    out = shuffle_labels(df, 0.3, seed=3)

    changed = (out["label"] != df["label"]).sum()
    assert 0 < changed <= round(0.3 * len(df))
    assert out["label"].value_counts().to_dict() == df["label"].value_counts().to_dict()
    assert out["text"].equals(df["text"])


@pytest.mark.parametrize("fraction", [-0.1, 0.51, 1.0])
def test_noise_out_of_range_is_rejected(fraction: float) -> None:
    with pytest.raises(ValueError, match="label_noise"):
        shuffle_labels(_frame(), fraction, seed=1)
