import json
from pathlib import Path

import pandas as pd
import pytest

from synthetic import make_raw
from triage.data.preprocess import build_dataset
from triage.data.split import (
    assign_waves,
    data_hash,
    load_or_create_splits,
    make_splits,
    select_wave,
    wave_counts,
)


@pytest.fixture
def dataset() -> pd.DataFrame:
    return build_dataset(make_raw((120, 140, 50)))


def test_groups_never_cross_train_and_holdout(dataset: pd.DataFrame) -> None:
    splits = make_splits(dataset, seed=42)
    merged = dataset.merge(splits, on="uid")

    sides = merged.groupby("group")["split"].nunique()
    assert (sides == 1).all()
    assert set(merged["split"]) == {"train", "holdout"}


def test_holdout_is_roughly_stratified(dataset: pd.DataFrame) -> None:
    splits = make_splits(dataset, seed=42)
    merged = dataset.merge(splits, on="uid")

    overall = merged["label"].value_counts(normalize=True)
    holdout = merged[merged["split"] == "holdout"]["label"].value_counts(normalize=True)
    assert 0.12 < (merged["split"] == "holdout").mean() < 0.30
    for label in overall.index:
        assert abs(overall[label] - holdout[label]) < 0.08


def test_waves_are_cumulative_and_exclude_holdout(dataset: pd.DataFrame) -> None:
    splits = make_splits(dataset, seed=42)

    sizes = []
    uids: list[set[int]] = []
    for wave in (1, 2, 3):
        train, holdout = select_wave(dataset, splits, wave)
        sizes.append(len(train))
        uids.append(set(train["uid"]))
        assert not set(train["uid"]) & set(holdout["uid"])
        assert set(train["group"]).isdisjoint(holdout["group"])
    assert uids[0] < uids[1] < uids[2]
    assert sizes[0] / sizes[2] == pytest.approx(0.5, abs=0.08)
    assert sizes[1] / sizes[2] == pytest.approx(0.75, abs=0.08)
    holdout_rows = splits[splits["split"] == "holdout"]
    assert holdout_rows["wave"].isna().all()
    assert set(splits["wave"].dropna().unique()) == {1, 2, 3}


def test_waves_are_stratified(dataset: pd.DataFrame) -> None:
    splits = make_splits(dataset, seed=42)
    train, _ = select_wave(dataset, splits, 1)
    full, _ = select_wave(dataset, splits, 3)

    ratio = train["label"].value_counts() / full["label"].value_counts()
    assert ratio.between(0.35, 0.65).all()


def test_split_is_deterministic(dataset: pd.DataFrame) -> None:
    first = make_splits(dataset, seed=42)
    second = make_splits(dataset, seed=42)
    other = make_splits(dataset, seed=7)

    pd.testing.assert_frame_equal(first, second)
    assert not first["split"].equals(other["split"])


def test_assign_waves_custom_fractions(dataset: pd.DataFrame) -> None:
    waves = assign_waves(dataset, seed=1, fractions=(1.0,))

    assert (waves == 1).all()


def test_reuses_split_when_hash_matches(dataset: pd.DataFrame, tmp_path: Path) -> None:
    kwargs = {"processed_dir": tmp_path / "p", "state_dir": tmp_path / "s", "seed": 42}
    first = load_or_create_splits(dataset, **kwargs)  # type: ignore[arg-type]
    # Mesmo hash: com outra semente, o holdout NÃO pode mudar.
    second = load_or_create_splits(dataset, **{**kwargs, "seed": 7})  # type: ignore[arg-type]

    pd.testing.assert_frame_equal(first, second)
    state = json.loads((tmp_path / "s" / "waves.json").read_text(encoding="utf-8"))
    assert state["data_hash"] == data_hash(dataset)
    assert set(state["waves"]) == {"1", "2", "3"}
    assert (tmp_path / "p" / "dataset.parquet").is_file()


def test_recreates_split_when_data_changes(dataset: pd.DataFrame, tmp_path: Path) -> None:
    kwargs = {"processed_dir": tmp_path / "p", "state_dir": tmp_path / "s", "seed": 42}
    load_or_create_splits(dataset, **kwargs)  # type: ignore[arg-type]
    smaller = dataset.iloc[:-30].reset_index(drop=True)

    splits = load_or_create_splits(smaller, **kwargs)  # type: ignore[arg-type]

    assert len(splits) == len(smaller)


def test_wave_counts_totals(dataset: pd.DataFrame) -> None:
    splits = make_splits(dataset, seed=42)

    counts = wave_counts(dataset, splits, 3)

    assert counts["waves"]["3"]["total"] + counts["holdout"]["total"] == len(dataset)


def test_counts_are_refreshed_but_membership_frozen(dataset: pd.DataFrame, tmp_path: Path) -> None:
    kwargs = {"processed_dir": tmp_path / "p", "state_dir": tmp_path / "s", "seed": 42}
    first = load_or_create_splits(dataset, **kwargs)  # type: ignore[arg-type]
    relabeled = dataset.copy()
    relabeled["label"] = "atencao"

    second = load_or_create_splits(relabeled, **kwargs)  # type: ignore[arg-type]

    pd.testing.assert_frame_equal(first, second)
    state = json.loads((tmp_path / "s" / "waves.json").read_text(encoding="utf-8"))
    assert state["waves"]["3"].keys() == {"total", "atencao"}
