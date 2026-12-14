"""Benchmark comparativo sklearn x ONNX: preparação dos modelos, workers e relatório."""

import json
from pathlib import Path
from typing import Any

import pytest

from triage import pipeline
from triage.benchmark import compare, compare_report, prepare_models, timing
from triage.config import Settings
from triage.models import train
from triage.models.registry import dump_json, load_champion

BEST_PARAMS = {
    "logreg": {"clf__C": 1},
    "linearsvc": {"clf__estimator__C": 1},
    "random_forest": {"clf__max_depth": 5, "clf__min_samples_leaf": 2},
    "complement_nb": {"clf__alpha": 0.3},
}
TEXTS = ["Large pneumothorax with pleural effusion.", "The lungs are clear. Normal heart size."]


@pytest.fixture
def bench_settings(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Campeão da onda 1 (sintético) com cv_metrics dos quatro modelos e modelos preparados."""
    monkeypatch.setattr(train, "RF_N_ESTIMATORS", 15)
    pipeline.run_training(1, promote_champion=True, use_severity=True, settings=settings)
    path = settings.champion_path / "metadata.json"
    _, meta = load_champion(settings.champion_path)
    meta["cv_metrics"] = {
        name: {"best_params": params, "threshold": 0.3} for name, params in BEST_PARAMS.items()
    }
    dump_json(meta, path)
    settings = settings.model_copy(update={"models_dir": settings.champion_path.parent})
    prepare_models.prepare_models(settings)
    return settings


def test_prepare_models_writes_artifacts_and_parity(bench_settings: Settings) -> None:
    root = bench_settings.models_dir / "bench"

    for name in BEST_PARAMS:
        meta = prepare_models.load_bench_metadata(bench_settings, name)
        assert (root / name / "model.joblib").is_file() and (root / name / "model.onnx").is_file()
        assert meta["parity"]["passed"] is True
        assert meta["threshold"] == 0.3 and meta["version"] == f"bench-{name}"
        assert (root / name / "model.int8.onnx").is_file() is meta["int8"]["created"]
    assert prepare_models.load_bench_metadata(bench_settings, "complement_nb")["int8"]["created"]
    assert not prepare_models.load_bench_metadata(bench_settings, "logreg")["int8"]["created"]


def test_prepare_models_requires_wave_one_champion(bench_settings: Settings) -> None:
    path = bench_settings.champion_path / "metadata.json"
    _, meta = load_champion(bench_settings.champion_path)
    meta["wave"] = 2
    dump_json(meta, path)

    with pytest.raises(RuntimeError, match="onda 1"):
        prepare_models.prepare_models(bench_settings)


def test_prepare_models_records_unsupported_export(
    bench_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unsupported(*_: Any, **__: Any) -> None:
        msg = "sem suporte"
        raise prepare_models.OnnxExportError(msg)

    monkeypatch.setattr(prepare_models, "export_to_onnx", unsupported)

    prepare_models.prepare_models(bench_settings)

    meta = prepare_models.load_bench_metadata(bench_settings, "logreg")
    assert meta["parity"] == {"passed": False, "error": "sem suporte"}


@pytest.mark.parametrize("backend", ["sklearn", "sklearn_1thread", "onnx", "onnx_int8"])
def test_worker_measures_each_backend(bench_settings: Settings, backend: str) -> None:
    name = "complement_nb" if backend == "onnx_int8" else "random_forest"
    model_dir = bench_settings.models_dir / "bench" / name

    row = compare.run_worker(model_dir, backend, TEXTS, [1, 2], warmup=1, n=3)

    assert row["backend"] == backend and row["artifact_mb"] > 0
    assert [s["batch_size"] for s in row["scenarios"]] == [1, 2]
    assert row["scenarios"][0]["n"] == 3
    assert row["load_ms_median"] > 0 and row["load_ms_first"] > 0


def test_inprocess_stage_and_report_end_to_end(
    bench_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare, "BENCH_MODELS", ("logreg", "random_forest"))
    monkeypatch.setattr(compare, "BENCH_EXTRA_MODELS", ("complement_nb",))
    monkeypatch.setattr(compare_report, "BENCH_MODELS", ("logreg", "random_forest"))
    monkeypatch.setattr(compare_report, "BENCH_EXTRA_MODELS", ("complement_nb",))
    monkeypatch.setattr("triage.benchmark.latency.load_texts", lambda _: (TEXTS, "synthetic"))
    report = compare.build_inprocess_report(bench_settings, batch_sizes=[1, 2], warmup=1, n=3)
    path = compare.comparison_path(bench_settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(report, path)
    _fake_http(bench_settings)

    result = compare_report.build_report(
        bench_settings, container_memory_mb={"sklearn": 200.0, "onnx": 120.0}
    )

    pairs = {(r["model"], r["backend"]) for r in result["inprocess"]}
    assert ("random_forest", "sklearn_1thread") in pairs
    assert ("complement_nb", "onnx_int8") in pairs
    assert ("logreg", "onnx_int8") not in pairs
    assert {s["model"] for s in result["speedups"]} == {"logreg", "random_forest", "complement_nb"}
    markdown = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "Speedup" in markdown and "## 8. Conclusão" in markdown and "docker stats" in markdown
    assert path.with_suffix(".png").stat().st_size > 1000
    assert json.loads(path.read_text(encoding="utf-8"))["http_speedups"][0]["batch_size"] == 1


def _http_report(backend: str, p50: float) -> dict[str, Any]:
    scenario = {
        "batch_size": 1,
        "p50": p50,
        "p95": p50 * 1.5,
        "p99": p50 * 2,
        "throughput_reports_per_s": 1000 / p50,
    }
    return {"model": {"backend": backend}, "scenarios": [scenario]}


def _fake_http(settings: Settings) -> None:
    folder = settings.reports_dir / "latency"
    for backend, label in compare_report.COMPARISON_HTTP_LABELS.items():
        dump_json(
            _http_report(backend, 4.0 if backend == "sklearn" else 3.0), folder / f"{label}.json"
        )


def test_http_reports_missing_returns_none(settings: Settings) -> None:
    assert compare_report.load_http_reports(settings) is None


def _fake_comparison(sk_p50: float, onnx_p50: float) -> dict[str, Any]:
    def row(model: str, backend: str, p50: float) -> dict[str, Any]:
        scenario = timing.scenario(1, [p50, p50, p50 * 1.1])
        return {"model": model, "backend": backend, "scenarios": [scenario]}

    parity = {"class_agreement": 1.0, "max_abs_prob_diff": 1e-7}
    return {
        "protocol": {"batch_sizes": [1]},
        "parity": {"logreg": {"parity": parity}},
        "inprocess": [
            row(m, b, p)
            for m in ("logreg", "linearsvc", "random_forest")
            for b, p in (("sklearn", sk_p50), ("onnx", onnx_p50))
        ],
    }


def test_conclusion_always_lists_scenarios_without_gain() -> None:
    comparison = _fake_comparison(sk_p50=1.0, onnx_p50=0.95)

    text = "\n".join(compare_report.conclusion_lines(comparison))

    assert "Sem ganho relevante (p50 < 1,2x)" in text and "LinearSVC calibrado lote 1" in text
    assert "Regressão logística (campeão) lote 1 (1,05x)" in text


def test_conclusion_when_every_scenario_gains() -> None:
    text = "\n".join(compare_report.conclusion_lines(_fake_comparison(2.0, 0.1)))

    assert "nenhum cenário dos três modelos principais ficou abaixo" in text


def test_fmt_uses_decimal_comma() -> None:
    assert compare_report.fmt(1.234, 1) == "1,2" and compare_report.fmt(None) == "n/d"


def test_timing_scenario_matches_latency_helpers() -> None:
    row = timing.scenario(4, [1.0, 2.0, 3.0])

    assert row["batch_size"] == 4 and row["p50"] == 2.0
    assert row["p95_per_report_ms"] == pytest.approx(row["p95"] / 4)


def test_cli_parser_accepts_stages() -> None:
    parser = compare.build_parser()

    assert parser.parse_args(["inprocess", "--n", "5"]).n == 5
    assert parser.parse_args(["report", "--container-mb", "sklearn=1", "onnx=2"]).container_mb == [
        "sklearn=1",
        "onnx=2",
    ]


def test_main_report_stage(bench_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, Any] = {}
    monkeypatch.setattr(compare, "get_settings", lambda: bench_settings)
    monkeypatch.setattr(
        "triage.benchmark.compare_report.build_report",
        lambda settings, container_memory_mb: called.update(mem=container_memory_mb),
    )

    assert compare.main(["report", "--container-mb", "sklearn=250", "onnx=130.5"]) == 0
    assert called["mem"] == {"sklearn": 250.0, "onnx": 130.5}


def test_main_worker_prints_json(
    bench_settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    texts_file = bench_settings.reports_dir / "texts.json"
    texts_file.parent.mkdir(parents=True, exist_ok=True)
    texts_file.write_text(json.dumps(TEXTS), encoding="utf-8")
    monkeypatch.setattr(compare, "get_settings", lambda: bench_settings)
    model_dir = bench_settings.models_dir / "bench" / "logreg"

    code = compare.main(
        [
            "worker",
            "--model-dir",
            str(model_dir),
            "--backend",
            "onnx",
            "--texts-file",
            str(texts_file),
            "--batch-sizes",
            "1",
            "--warmup",
            "1",
            "--n",
            "2",
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "onnx"


def test_main_inprocess_stage_writes_json(
    bench_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare, "get_settings", lambda: bench_settings)
    monkeypatch.setattr(compare, "build_inprocess_report", lambda *_, **__: {"inprocess": []})

    assert compare.main(["inprocess"]) == 0
    assert json.loads(compare.comparison_path(bench_settings).read_text(encoding="utf-8")) == {
        "inprocess": []
    }


def test_spawn_worker_reports_failures(bench_settings: Settings, tmp_path: Path) -> None:
    texts_file = tmp_path / "t.json"
    texts_file.write_text("[]", encoding="utf-8")

    with pytest.raises(RuntimeError, match="falhou"):
        compare._spawn_worker(tmp_path / "inexistente", "onnx", texts_file, [1], warmup=1, n=1)


def test_breakdown_stage_adds_the_profile_to_the_report(
    bench_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare, "get_settings", lambda: bench_settings)
    monkeypatch.setattr(compare, "BENCH_WARMUP", 1)
    monkeypatch.setattr(compare, "BENCH_MEASURED", 3)
    monkeypatch.setattr("triage.benchmark.latency.load_texts", lambda _: (TEXTS, "synthetic"))
    path = compare.comparison_path(bench_settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json({"inprocess": []}, path)

    assert compare.main(["breakdown"]) == 0

    breakdown = json.loads(path.read_text(encoding="utf-8"))["sklearn_breakdown"]
    assert set(breakdown) == {"logreg", "linearsvc", "random_forest"}
    assert breakdown["random_forest"]["n_trees"] == 15 and breakdown["logreg"]["n_trees"] is None
    assert all(v["pipeline_us"] > 0 for v in breakdown.values())


def test_explanation_and_tables_use_the_measured_profile() -> None:
    breakdown = {
        "logreg": {
            "pipeline_us": 600.0,
            "tfidf_us": 400.0,
            "classifier_us": 200.0,
            "n_trees": None,
        },
        "random_forest": {
            "pipeline_us": 20000.0,
            "tfidf_us": 400.0,
            "classifier_us": 19600.0,
            "n_trees": 300,
        },
    }
    comparison = {"sklearn_breakdown": breakdown}

    text = "\n".join(compare_report.explanation_lines(comparison))
    table = "\n".join(compare_report._breakdown_table(comparison))

    assert "65 µs por árvore" in text and "TF-IDF 400 µs" in text
    assert "65 µs por árvore (300 árvores)" in table
    assert compare_report._breakdown_table({}) == []
    assert "Medido:" not in "\n".join(compare_report.explanation_lines({}))
