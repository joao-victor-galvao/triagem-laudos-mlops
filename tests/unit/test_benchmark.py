import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from synthetic import make_champion
from triage.api.app import create_app
from triage.benchmark import latency
from triage.config import Settings


def test_percentile_interpolates() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]

    assert latency.percentile(values, 0) == 1.0
    assert latency.percentile(values, 50) == 3.0
    assert latency.percentile(values, 100) == 5.0
    assert latency.percentile(values, 95) == pytest.approx(4.8)
    assert latency.percentile([7.0], 99) == 7.0


def test_percentile_validates() -> None:
    with pytest.raises(ValueError, match="vazia"):
        latency.percentile([], 50)
    with pytest.raises(ValueError, match="entre 0 e 100"):
        latency.percentile([1.0], 101)


def test_summarize() -> None:
    stats = latency.summarize([5.0, 1.0, 3.0, 2.0, 4.0])

    assert (stats.n, stats.p50, stats.mean, stats.max) == (5, 3.0, 3.0, 5.0)
    assert stats.p99 == pytest.approx(4.96)


def test_throughput() -> None:
    # 10 chamadas de 8 laudos a 100 ms cada = 80 laudos em 1 s.
    assert latency.throughput(8, [100.0] * 10) == pytest.approx(80.0)


def test_batches_cycle_in_fixed_order() -> None:
    source = latency.batches(["a", "b", "c"], 2)

    assert [next(source) for _ in range(3)] == [["a", "b"], ["c", "a"], ["b", "c"]]


def test_measure_counts_calls() -> None:
    calls: list[int] = []

    result = latency.measure(lambda batch: calls.append(len(batch)), ["x"], 4, warmup=3, n=5)

    assert len(result) == 5 and len(calls) == 8 and set(calls) == {4}


def test_load_texts_synthetic_without_data(tmp_path: Path) -> None:
    texts, source = latency.load_texts(tmp_path)

    assert source == "synthetic" and len(texts) > 0


def test_load_texts_uses_holdout(tmp_path: Path) -> None:
    pd.DataFrame({"uid": [1, 2, 3], "text": ["a", "b", "c"]}).to_parquet(
        tmp_path / "dataset.parquet"
    )
    pd.DataFrame(
        {"uid": [1, 2, 3], "split": ["train", "holdout", "holdout"], "wave": [1, 0, 0]}
    ).to_parquet(tmp_path / "splits.parquet")

    texts, source = latency.load_texts(tmp_path)

    assert (texts, source) == (["b", "c"], "holdout")


def test_inprocess_run_writes_reports(tmp_path: Path) -> None:
    champion = make_champion(tmp_path / "champion")
    settings = Settings(
        champion_path=champion,
        processed_dir=tmp_path / "sem-dados",
        reports_dir=tmp_path / "reports",
        model_backend="sklearn",
    )

    report = latency.run_benchmark(
        mode="inprocess",
        label="teste",
        batch_sizes=[1, 4],
        warmup=2,
        n=20,
        settings=settings,
    )
    target = latency.write_report(report, settings.reports_dir)

    assert [s["batch_size"] for s in report["scenarios"]] == [1, 4]
    assert all(s["n"] == 20 and s["p50"] <= s["p95"] <= s["p99"] for s in report["scenarios"])
    assert report["model"]["backend"] == "sklearn"
    assert report["peak_rss_mb"] > 0
    assert report["environment"]["python"]
    saved = json.loads((target / "teste.json").read_text(encoding="utf-8"))
    assert saved["label"] == "teste"
    markdown = (target / "teste.md").read_text(encoding="utf-8")
    assert "| Lote |" in markdown and "p95" in markdown


def test_markdown_reports_slo_for_http() -> None:
    row = {
        "batch_size": 1, "n": 1, "p50": 1.0, "p95": 2.0, "p99": 3.0, "mean": 1.0, "max": 4.0,
        "throughput_reports_per_s": 500.0,
    }  # fmt: skip
    report = {
        "label": "x", "mode": "http", "warmup": 1, "n": 1, "text_source": "synthetic",
        "environment": {"python": "3", "sklearn": "1", "cpu_count": 1, "cgroup_cpu_max": None,
                        "git_commit": None},
        "model": {"backend": "sklearn", "version": "v", "artifact_mb": 1.0, "load_time_ms": 1.0},
        "peak_rss_mb": None, "scenarios": [row],
    }  # fmt: skip

    assert "atingida" in latency.render_markdown(report)
    row["p95"] = 80.0
    assert "NÃO atingida" in latency.render_markdown(report)


def test_cli_requires_url_for_http() -> None:
    with pytest.raises(SystemExit):
        latency.main(["--mode", "http", "--label", "x"])


def test_http_run_against_app(tmp_path: Path) -> None:
    champion = make_champion(tmp_path / "champion")
    settings = Settings(
        champion_path=champion,
        processed_dir=tmp_path / "sem-dados",
        model_backend="sklearn",
        api_warmup_requests=1,
    )
    with TestClient(create_app(settings)) as client:
        report = latency.run_benchmark(
            mode="http",
            label="http",
            batch_sizes=[1, 3],
            warmup=1,
            n=5,
            settings=settings,
            url="http://testserver",
            client=client,
        )

    assert [s["batch_size"] for s in report["scenarios"]] == [1, 3]
    assert report["model"]["version"] == "v1" and report["peak_rss_mb"] is None
    assert "Meta de serviço" in latency.render_markdown(report)


def test_cli_inprocess_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    champion = make_champion(tmp_path / "champion")
    monkeypatch.setenv("TRIAGE_CHAMPION_PATH", str(champion))
    monkeypatch.setenv("MODEL_BACKEND", "sklearn")
    monkeypatch.setenv("TRIAGE_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("TRIAGE_PROCESSED_DIR", str(tmp_path / "sem-dados"))

    code = latency.main(
        ["--mode", "inprocess", "--label", "cli", "--n", "5", "--warmup", "1", "--batch-sizes", "2"]
    )

    assert code == 0
    assert (tmp_path / "reports" / "latency" / "cli.md").is_file()


def test_environment_fields() -> None:
    env = latency.environment()

    assert env["cpu_count"] and env["python"] and "cgroup_cpu_max" in env


def test_git_commit_reads_dot_git(tmp_path: Path) -> None:
    assert latency.environment()["git_commit"] is None  # cwd = tmp_path, sem .git
    (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (tmp_path / ".git" / "refs" / "heads" / "main").write_text("abcdef0123456789\n")

    assert latency.environment()["git_commit"] == "abcdef01"
