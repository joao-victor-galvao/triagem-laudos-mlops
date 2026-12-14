import json
from typing import Any

import httpx
import pandas as pd
import pytest

from synthetic import make_champion
from triage.config import Settings
from triage.models.export_onnx import OnnxExportError
from triage.models.registry import dump_json, load_champion
from triage.orchestration import steps


def _prepare(settings: Settings) -> dict[str, Any]:
    steps.ingest(settings)
    steps.build_and_validate(settings)
    return steps.split(settings)


def _trained(settings: Settings, wave: int, **kwargs: Any) -> str:
    version: str = steps.train(settings, wave, **kwargs)["version"]
    steps.evaluate(settings, version)
    steps.export_onnx(settings, version)
    return version


def _json(path: Any) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


# --- Dados --------------------------------------------------------------------------------------
def test_ingest_returns_path_and_hash(settings: Settings) -> None:
    result = steps.ingest(settings)
    assert result["raw_path"].endswith("indiana_reports.csv")
    assert len(result["data_sha256"]) == 64
    assert result == steps.ingest(settings)


def test_build_and_validate_writes_dataset_and_reports_counts(settings: Settings) -> None:
    result = steps.build_and_validate(settings)

    assert result["n_rows"] == sum(result["class_counts"].values())
    assert set(result["class_counts"]) == {"normal", "atencao", "urgente"}
    assert result["conflicts_resolved"] >= 0
    assert (settings.processed_dir / "dataset.parquet").is_file()
    assert json.dumps(result)  # serializável (XCom)


def test_split_is_created_then_reused_with_frozen_holdout(settings: Settings) -> None:
    steps.ingest(settings)
    steps.build_and_validate(settings)
    first = steps.split(settings)
    splits_before = pd.read_parquet(settings.processed_dir / "splits.parquet")
    second = steps.split(settings)

    assert first == second
    pd.testing.assert_frame_equal(
        splits_before, pd.read_parquet(settings.processed_dir / "splits.parquet")
    )
    assert set(first["waves_counts"]) == {"1", "2", "3"}
    assert first["holdout_counts"]["total"] > 0
    assert len(first["split_hash"]) == 64


# --- Treino e avaliação -------------------------------------------------------------------------
def test_train_registers_version_without_holdout_metrics(settings: Settings) -> None:
    split_hash = _prepare(settings)["split_hash"]
    result = steps.train(settings, 1)

    meta = _json(settings.registry_dir / result["version"] / "metadata.json")
    assert (meta["wave"], meta["label_noise"], meta["split_hash"]) == (1, 0.0, split_hash)
    assert meta["holdout_metrics"] is None
    assert result["candidate"] in {"logreg", "complement_nb"}
    assert 0.0 <= result["cv_f2_urgent"] <= 1.0
    assert result["version"].endswith("-w1")


@pytest.mark.parametrize("wave", [0, 4])
def test_train_rejects_invalid_wave(settings: Settings, wave: int) -> None:
    with pytest.raises(ValueError, match="onda"):
        steps.train(settings, wave)


def test_train_rejects_invalid_noise(settings: Settings) -> None:
    with pytest.raises(ValueError, match="label_noise"):
        steps.train(settings, 1, label_noise=0.6)


def test_label_noise_never_touches_holdout_or_artifacts(settings: Settings) -> None:
    split = _prepare(settings)
    dataset_before = pd.read_parquet(settings.processed_dir / "dataset.parquet")
    splits_before = pd.read_parquet(settings.processed_dir / "splits.parquet")

    result = steps.train(settings, 2, label_noise=0.5)
    evaluated = steps.evaluate(settings, result["version"])

    pd.testing.assert_frame_equal(
        dataset_before, pd.read_parquet(settings.processed_dir / "dataset.parquet")
    )
    pd.testing.assert_frame_equal(
        splits_before, pd.read_parquet(settings.processed_dir / "splits.parquet")
    )
    assert result["split_hash"] == split["split_hash"]
    meta = _json(settings.registry_dir / result["version"] / "metadata.json")
    assert meta["label_noise"] == 0.5
    # o holdout medido tem exatamente as contagens congeladas (rótulos intactos)
    assert sum(meta["counts"]["holdout"].values()) == evaluated["holdout"]["n_samples"]
    assert meta["counts"]["holdout"] == {
        k: split["holdout_counts"][k] for k in meta["counts"]["holdout"]
    }


def test_evaluate_fills_metadata_and_writes_reports(settings: Settings) -> None:
    _prepare(settings)
    version = steps.train(settings, 1)["version"]
    result = steps.evaluate(settings, version)

    assert set(result["holdout"]) >= {"f2_urgent", "recall_urgent", "urgent_as_normal_rate"}
    meta = _json(settings.registry_dir / version / "metadata.json")
    assert meta["holdout_metrics"]["n_samples"] == result["holdout"]["n_samples"]
    assert meta["holdout_metrics_baseline"] is not None
    assert (settings.reports_dir / "training" / f"{version}.json").is_file()
    assert "IC 95%" in (settings.reports_dir / "training" / "latest.md").read_text(encoding="utf-8")


def test_evaluate_refuses_when_holdout_changed(settings: Settings) -> None:
    _prepare(settings)
    version = steps.train(settings, 1)["version"]
    path = settings.registry_dir / version / "metadata.json"
    meta = _json(path)
    meta["split_hash"] = "outro"
    dump_json(meta, path)

    with pytest.raises(RuntimeError, match="holdout mudou"):
        steps.evaluate(settings, version)


# --- Exportação ONNX ----------------------------------------------------------------------------
def test_export_onnx_writes_model_and_parity_block(settings: Settings) -> None:
    _prepare(settings)
    version = steps.train(settings, 1)["version"]
    steps.evaluate(settings, version)
    result = steps.export_onnx(settings, version)

    version_dir = settings.registry_dir / version
    meta = _json(version_dir / "metadata.json")
    assert (version_dir / "model.onnx").is_file()
    assert result["parity"]["passed"] is True
    assert meta["parity"]["class_agreement"] >= 0.995
    assert meta["parity"]["max_abs_prob_diff"] < 1e-4
    assert meta["onnx_opset"] >= 13
    assert "Paridade ONNX" in (settings.reports_dir / "training" / "latest.md").read_text(
        encoding="utf-8"
    )
    steps.promote(settings, version)
    assert (settings.champion_path / "model.onnx").is_file()


def test_export_failure_blocks_the_gate_with_explicit_reason(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unsupported(*_: Any, **__: Any) -> None:
        msg = "operador sem suporte"
        raise OnnxExportError(msg)

    _prepare(settings)
    version = steps.train(settings, 1)["version"]
    steps.evaluate(settings, version)
    monkeypatch.setattr(steps, "export_to_onnx", unsupported)

    result = steps.export_onnx(settings, version)
    gate = steps.quality_gate(settings, version)

    assert result["parity"]["passed"] is False
    assert not (settings.registry_dir / version / "model.onnx").exists()
    assert gate["promote"] is False
    assert any("operador sem suporte" in reason for reason in gate["reasons"])


def test_parity_below_criterion_discards_onnx_and_blocks_the_gate(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare(settings)
    version = steps.train(settings, 1)["version"]
    steps.evaluate(settings, version)
    real = steps.check_parity

    def divergent(*args: Any, **kwargs: Any) -> Any:
        report = real(*args, **kwargs)
        return type(report)(**{**report.__dict__, "class_agreement": 0.9})

    monkeypatch.setattr(steps, "check_parity", divergent)

    steps.export_onnx(settings, version)
    gate = steps.quality_gate(settings, version)

    assert not (settings.registry_dir / version / "model.onnx").exists()
    assert gate["promote"] is False
    assert any("FALHA: paridade ONNX" in reason for reason in gate["reasons"])


def test_gate_refuses_candidate_without_export_step(settings: Settings) -> None:
    _prepare(settings)
    version = steps.train(settings, 1)["version"]
    steps.evaluate(settings, version)

    gate = steps.quality_gate(settings, version)

    assert gate["promote"] is False
    assert any("não tem ONNX" in reason for reason in gate["reasons"])


# --- Quality gate -------------------------------------------------------------------------------
def test_gate_without_champion_promotes_and_writes_both_files(settings: Settings) -> None:
    _prepare(settings)
    version = _trained(settings, 1)
    result = steps.quality_gate(settings, version)

    assert result["promote"] is True and result["champion"] is None
    in_registry = _json(settings.registry_dir / version / "gate.json")
    in_reports = _json(settings.reports_dir / "gate" / f"{version}.json")
    assert in_registry == in_reports
    assert in_registry["promote"] is True


def test_gate_reevaluates_champion_without_split_hash(settings: Settings) -> None:
    _prepare(settings)
    make_champion(settings.champion_path, version="legado")
    version = _trained(settings, 1)
    result = steps.quality_gate(settings, version)

    champion = result["champion"]
    assert champion["version"] == "legado"
    assert champion["reevaluated_on_current_holdout"] is True
    assert champion["split_hash"] == result["candidate"]["split_hash"]
    assert any("mesmo holdout" in reason for reason in result["reasons"])
    assert any("paridade ONNX" in reason for reason in result["reasons"])


def test_gate_reuses_stored_metrics_when_split_hash_matches(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare(settings)
    first = _trained(settings, 1)
    steps.promote(settings, first)
    second = _trained(settings, 2)

    def boom(*_: Any, **__: Any) -> None:
        msg = "não devia reavaliar"
        raise AssertionError(msg)

    monkeypatch.setattr(steps, "evaluate_on_holdout", boom)
    result = steps.quality_gate(settings, second)

    assert result["champion"]["version"] == first
    assert result["champion"]["reevaluated_on_current_holdout"] is False


def test_gate_rejects_worse_candidate_and_keeps_champion(settings: Settings) -> None:
    _prepare(settings)
    first = _trained(settings, 1)
    steps.promote(settings, first)
    second = _trained(settings, 2)
    path = settings.registry_dir / second / "metadata.json"
    meta = _json(path)
    meta["holdout_metrics"]["f2_urgent"] = 0.0
    dump_json(meta, path)

    result = steps.quality_gate(settings, second)

    assert result["promote"] is False
    assert any(reason.startswith("FALHA") for reason in result["reasons"])
    assert load_champion(settings.champion_path)[1]["version"] == first


def test_gate_requires_evaluated_candidate(settings: Settings) -> None:
    _prepare(settings)
    version = steps.train(settings, 1)["version"]
    with pytest.raises(RuntimeError, match="evaluate"):
        steps.quality_gate(settings, version)


def test_promote_step_copies_version_to_champion(settings: Settings) -> None:
    _prepare(settings)
    version = _trained(settings, 1)
    result = steps.promote(settings, version)

    assert result["version"] == version
    assert load_champion(settings.champion_path)[1]["version"] == version


# --- Onda padrão --------------------------------------------------------------------------------
def test_resolve_wave_defaults_to_next_wave_of_champion(settings: Settings) -> None:
    assert steps.resolve_wave(settings, None) == 1
    make_champion(settings.champion_path)  # onda 1
    assert steps.resolve_wave(settings, None) == 2
    assert steps.resolve_wave(settings, 3) == 3  # explícita é respeitada


def test_resolve_wave_is_capped_and_validated(settings: Settings) -> None:
    make_champion(settings.champion_path)
    path = settings.champion_path / "metadata.json"
    meta = _json(path)
    meta["wave"] = 3
    dump_json(meta, path)

    assert steps.resolve_wave(settings, None) == 3
    with pytest.raises(ValueError, match="onda"):
        steps.resolve_wave(settings, 4)


# --- Recarga da API -----------------------------------------------------------------------------
def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_reload_api_success_sends_token() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"previous_version": "a", "current_version": "b"})

    result = steps.reload_api("http://api:8000/", "segredo", client=_client(handler))

    assert result == {"previous_version": "a", "current_version": "b"}
    assert seen[0].url.path == "/admin/reload"
    assert seen[0].headers["X-Admin-Token"] == "segredo"


def test_reload_api_retries_then_succeeds() -> None:
    calls = {"n": 0}
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("recusada", request=request)
        if calls["n"] == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"previous_version": None, "current_version": "b"})

    result = steps.reload_api("http://api:8000", "t", client=_client(handler), sleep=waits.append)

    assert result["current_version"] == "b" and calls["n"] == 3 and len(waits) == 2


def test_reload_api_gives_clear_error_when_api_is_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("recusada", request=request)

    with pytest.raises(RuntimeError, match="não respondeu"):
        steps.reload_api("http://api:8000", "t", client=_client(handler), sleep=lambda _: None)


def test_reload_api_does_not_retry_auth_errors() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": {}})

    with pytest.raises(RuntimeError, match="ADMIN_TOKEN"):
        steps.reload_api("http://api:8000", "errado", client=_client(handler), sleep=lambda _: None)
    assert calls["n"] == 1


def test_init_run_returns_settings_and_configures_logging(settings: Settings) -> None:
    result = steps.init_run("WARNING")
    assert isinstance(result, Settings)
