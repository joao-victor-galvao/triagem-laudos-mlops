"""Fixtures dos testes do pipeline: dados sintéticos pequenos e treino reduzido (offline)."""

from functools import partial
from pathlib import Path

import pytest

from synthetic import make_raw
from triage.config import Settings
from triage.data import validate
from triage.orchestration import steps


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    make_raw((150, 170, 60)).to_csv(raw_dir / "indiana_reports.csv", index=False)
    monkeypatch.setattr(validate, "MIN_ROWS", 100)
    small = partial(
        steps.train_candidates,
        candidates=["logreg", "complement_nb"],
        grids={"logreg": {"clf__C": [1]}, "complement_nb": {"clf__alpha": [0.3]}},
        n_splits=3,
    )
    monkeypatch.setattr(steps, "train_candidates", small)
    monkeypatch.setattr(
        steps, "evaluate_on_holdout", partial(steps.evaluate_on_holdout, n_bootstrap=50)
    )
    return Settings(
        data_dir=tmp_path / "data",
        raw_dir=raw_dir,
        processed_dir=tmp_path / "data" / "processed",
        state_dir=tmp_path / "data" / "state",
        registry_dir=tmp_path / "models" / "registry",
        champion_path=tmp_path / "models" / "champion",
        reports_dir=tmp_path / "reports",
    )
