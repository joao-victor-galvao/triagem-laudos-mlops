"""Fixtures dos testes do pipeline: dados sintéticos pequenos e treino reduzido (offline)."""

import json
from functools import partial
from pathlib import Path

import pytest

from synthetic import make_champion, make_llm, make_raw
from triage.config import LLM_LABELS_FILENAME, METADATA_FILENAME, Settings
from triage.data import validate
from triage.models.registry import dump_json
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


@pytest.fixture
def analysis_settings(settings: Settings, tmp_path: Path) -> Settings:
    """Settings da avaliação do dataset: laudos sintéticos, rótulos do LLM e um campeão falso."""
    raw = make_raw((150, 170, 60))
    external = tmp_path / "data" / "external"
    external.mkdir(parents=True)
    make_llm(raw).to_csv(external / LLM_LABELS_FILENAME, index=False)
    champion = make_champion(tmp_path / "models" / "champion")
    meta = json.loads((champion / METADATA_FILENAME).read_text(encoding="utf-8"))
    meta["hyperparameters"] = {"clf__C": 1.0}
    meta["holdout_metrics_baseline"] = meta["holdout_metrics"]
    dump_json(meta, champion / METADATA_FILENAME)
    return settings.model_copy(update={"external_dir": external})
