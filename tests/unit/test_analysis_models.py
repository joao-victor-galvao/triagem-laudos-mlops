from functools import partial

import pandas as pd
import pytest

from synthetic import make_raw
from triage.analysis import cli
from triage.analysis.baseline import baseline_gain
from triage.analysis.common import ChampionSpec, champion_spec, load_train_holdout
from triage.analysis.coverage import length_and_sections, section_dependence
from triage.analysis.grouping import duplicate_stats, grouped_vs_naive
from triage.analysis.learning_curve import assess_curve, learning_curve
from triage.analysis.severity import severity_sensitivity
from triage.config import DEFAULT_SEED, Settings
from triage.data.preprocess import build_dataset
from triage.models.registry import load_champion

SPEC = ChampionSpec("logreg", {"clf__C": 1.0}, 0.4)
BOOT = 20


@pytest.fixture(scope="module")
def frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(treino, holdout, bruto) sintéticos; o split é o do pipeline (em memória)."""
    raw = make_raw((150, 170, 60))
    settings = Settings()
    train, holdout = load_train_holdout(settings, raw)
    return train, holdout, raw


def test_learning_curve_has_nested_growing_fractions(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, holdout, _ = frames
    curve = learning_curve(
        train, holdout, SPEC, seed=DEFAULT_SEED, fractions=(0.5, 1.0), n_bootstrap=BOOT
    )
    sizes = [p["n_train"] for p in curve["points"]]
    assert sizes[0] < sizes[1] == len(train)
    point = curve["points"][-1]
    assert 0.0 <= point["cv"]["f2_urgent_mean"] <= 1.0
    assert "recall_urgent_fold_std" in point["cv"]
    low, high = point["holdout"]["ci95"]["f2_urgent"]
    assert low <= point["holdout"]["f2_urgent"] <= high
    assert curve["assessment"]["from_fraction"] == 0.5


def test_assess_curve_flags_strong_gain() -> None:
    def point(fraction: float, cv: float) -> dict[str, object]:
        return {"fraction": fraction, "cv": {"f2_urgent_mean": cv}, "holdout": {"f2_urgent": cv}}

    rising = assess_curve([point(0.75, 0.60), point(1.0, 0.70)])  # type: ignore[arg-type]
    flat = assess_curve([point(0.75, 0.70), point(1.0, 0.71)])  # type: ignore[arg-type]
    assert rising["still_rising_strongly"] is True
    assert flat["still_rising_strongly"] is False


def test_baseline_gain_structure(frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
    train, holdout, _ = frames
    result = baseline_gain(train, holdout, SPEC, seed=DEFAULT_SEED, n_bootstrap=BOOT)
    low, high = result["holdout"]["f2_gain_ci95"]
    assert low <= high
    assert result["cv"]["f2_gain"] == pytest.approx(
        result["cv"]["ml"]["f2_urgent_mean"] - result["cv"]["baseline"]["f2_urgent_mean"]
    )
    assert isinstance(result["passes_criterion"], bool)


def test_grouped_vs_naive_reports_each_seed(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, _, _ = frames
    result = grouped_vs_naive(train, SPEC, seeds=(1, 2))
    assert [row["seed"] for row in result["per_seed"]] == [1, 2]
    assert result["duplicates"]["n_reports_in_duplicated_groups"] > 0
    expected = result["naive_f2_mean"] - result["grouped_f2_mean"]
    assert result["f2_inflation_mean"] == pytest.approx(expected)


def test_duplicate_stats_counts_groups() -> None:
    df = pd.DataFrame(
        {"group": ["a", "a", "b", "c", "c", "c"], "label": ["normal"] * 3 + ["urgente"] * 3}
    )
    stats = duplicate_stats(df)
    assert stats["n_unique_texts"] == 3
    assert stats["n_reports_in_duplicated_groups"] == 5
    assert stats["n_duplicated_groups"] == 2
    assert stats["largest_group"] == 3
    assert stats["duplicated_by_class"] == {"normal": 2, "urgente": 3}


def test_severity_sensitivity_has_both_versions(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, holdout, _ = frames
    result = severity_sensitivity(
        (train, holdout), (train, holdout), SPEC, seed=DEFAULT_SEED, n_bootstrap=BOOT
    )
    assert result["with_severity"]["n_train"] == result["without_severity"]["n_train"]
    assert isinstance(result["conclusion_holds"], bool)


def test_load_train_holdout_without_severity_keeps_the_same_holdout() -> None:
    raw = make_raw((60, 60, 30))
    raw.loc[raw["MeSH"].str.startswith("Pneumothorax"), "MeSH"] = "Pneumothorax/right/small"
    settings = Settings()
    _, hold_on = load_train_holdout(settings, raw, use_severity=True)
    _, hold_off = load_train_holdout(settings, raw, use_severity=False)
    assert set(hold_on["uid"]) == set(hold_off["uid"])
    assert (hold_on["label"] == "urgente").sum() == 0
    assert (hold_off["label"] == "urgente").sum() > 0


def test_length_and_sections_counts_impression_only() -> None:
    raw = make_raw((10, 10, 10))
    raw.loc[:4, "findings"] = None
    dataset = build_dataset(raw)
    result = length_and_sections(dataset, raw)
    assert result["impression_only"]["n"] == 5
    assert result["short_share"] <= 1.0
    assert set(result["by_class"]) == {"normal", "atencao", "urgente"}


def test_section_dependence_uses_only_reports_with_both_sections(
    analysis_settings: Settings,
) -> None:
    raw = make_raw((150, 170, 60))
    raw.loc[::3, "impression"] = None
    _, holdout = load_train_holdout(analysis_settings, raw)
    model, meta = load_champion(analysis_settings.champion_path)
    result = section_dependence(model, meta["threshold"], holdout, raw, seed=1, n_bootstrap=BOOT)
    assert 0 < result["n_reports"] < len(holdout)
    for variant in ("full", "findings_only", "impression_only"):
        assert 0.0 <= result[variant]["f2_urgent"] <= 1.0


def test_champion_spec_reads_metadata(analysis_settings: Settings) -> None:
    spec = champion_spec(analysis_settings)
    assert spec == ChampionSpec("logreg", {"clf__C": 1.0}, 0.4)


def test_cli_runs_every_analysis_end_to_end(
    analysis_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Roda cada subcomando com dados sintéticos e confere que os arquivos saem em reports/."""
    monkeypatch.setattr(cli, "get_settings", lambda: analysis_settings)
    monkeypatch.setattr(cli, "learning_curve", partial(cli.learning_curve, n_bootstrap=BOOT))
    monkeypatch.setattr(cli, "baseline_gain", partial(cli.baseline_gain, n_bootstrap=BOOT))
    monkeypatch.setattr(
        cli, "severity_sensitivity", partial(cli.severity_sensitivity, n_bootstrap=BOOT)
    )
    monkeypatch.setattr(cli, "grouped_vs_naive", partial(cli.grouped_vs_naive, seeds=(1,)))
    monkeypatch.setattr(
        cli, "section_dependence", partial(cli.section_dependence, n_bootstrap=BOOT)
    )
    assert cli.main(["all"]) == 0
    out = analysis_settings.reports_dir / "dataset"
    for name in (
        "urgent_ci.json",
        "label_agreement.json",
        "label_agreement.png",
        "baseline_gain.json",
        "grouped_vs_naive.json",
        "coverage.json",
        "text_length.png",
        "learning_curve.json",
        "learning_curve.png",
        "severity_sensitivity.json",
    ):
        assert (out / name).is_file(), name
