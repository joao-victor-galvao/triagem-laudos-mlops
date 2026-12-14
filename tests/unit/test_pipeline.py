import json

import pandas as pd
import pytest

from triage import pipeline
from triage.config import Settings
from triage.models.export_onnx import OnnxExportError
from triage.models.registry import load_champion


def test_run_training_end_to_end(settings: Settings) -> None:
    meta = pipeline.run_training(1, promote_champion=True, use_severity=True, settings=settings)

    assert meta["wave"] == 1
    assert meta["candidate"] in {"logreg", "complement_nb"}
    assert set(meta["cv_metrics"]) == {"logreg", "complement_nb", "baseline_rules"}
    assert meta["classes"] == ["atencao", "normal", "urgente"]
    model, champion_meta = load_champion(settings.champion_path)
    assert champion_meta["version"] == meta["version"]
    assert hasattr(model, "predict_proba")
    assert (settings.champion_path / "model.onnx").is_file()
    assert champion_meta["parity"]["passed"] is True
    reports = settings.reports_dir / "training"
    assert (reports / f"{meta['version']}.json").is_file()
    markdown = (reports / "latest.md").read_text(encoding="utf-8")
    assert "baseline_rules" in markdown and "IC 95%" in markdown
    assert (
        json.loads((reports / f"{meta['version']}.json").read_text(encoding="utf-8"))["wave"] == 1
    )


def test_holdout_is_stable_across_runs_and_waves(settings: Settings) -> None:
    pipeline.run_training(1, promote_champion=False, use_severity=True, settings=settings)
    first = pd.read_parquet(settings.processed_dir / "splits.parquet")
    pipeline.run_training(2, promote_champion=False, use_severity=False, settings=settings)
    second = pd.read_parquet(settings.processed_dir / "splits.parquet")

    pd.testing.assert_frame_equal(first, second)
    assert not settings.champion_path.exists()


def test_cli_parser_and_main(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    args = pipeline.build_parser().parse_args(
        ["train", "--wave", "2", "--promote", "--no-severity", "--label-noise", "0.3"]
    )
    assert (args.wave, args.promote, args.no_severity) == (2, True, True)
    assert args.label_noise == 0.3

    assert pipeline.main(["train", "--wave", "1"]) == 0
    assert list((settings.registry_dir).iterdir())


def test_export_onnx_cli_updates_the_champion(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    pipeline.run_training(1, promote_champion=True, use_severity=True, settings=settings)
    (settings.champion_path / "model.onnx").unlink()

    assert pipeline.main(["export-onnx"]) == 0

    _, meta = load_champion(settings.champion_path)
    assert (settings.champion_path / "model.onnx").is_file()
    assert meta["parity"]["passed"] is True and meta["onnx_opset"] >= 13


def test_export_onnx_cli_for_a_registry_version_and_failure_exit_code(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    meta = pipeline.run_training(1, promote_champion=False, use_severity=True, settings=settings)
    assert pipeline.main(["export-onnx", "--version", meta["version"]]) == 0

    def unsupported(*_: object, **__: object) -> None:
        msg = "sem suporte"
        raise OnnxExportError(msg)

    monkeypatch.setattr(pipeline.steps, "export_to_onnx", unsupported)
    assert pipeline.main(["export-onnx", "--version", meta["version"]]) == 1
