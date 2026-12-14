"""Benchmark de latência: modelo puro (in-process) e ponta a ponta (HTTP).

Uso::

    python -m triage.benchmark.latency --mode inprocess --label baseline_sklearn_inprocess
    python -m triage.benchmark.latency --mode http --url http://api:8000 --label baseline_http

Protocolo: ``--warmup`` chamadas descartadas e ``--n`` medidas por cenário (lote 1, 8, 32...),
concorrência 1, ``time.perf_counter_ns``. Os textos vêm do holdout real (em ordem fixa) se
``data/processed`` existir; senão, são sintéticos. Saída em ``reports/latency/<label>.{json,md}``.
Os logs nunca incluem texto de laudo.
"""

import argparse
import itertools
import logging
import math
import os
import platform
import resource
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import sklearn

from triage.config import (
    BENCH_BATCH_SIZES,
    BENCH_HTTP_TIMEOUT_S,
    BENCH_MEASURED,
    BENCH_REPORTS_SUBDIR,
    BENCH_WARMUP,
    COL_TEXT,
    DATASET_FILENAME,
    LATENCY_SLO_P95_MS,
    MODEL_FILENAME,
    SPLIT_HOLDOUT,
    SPLITS_FILENAME,
    WARMUP_TEXTS,
    ModelBackend,
    Settings,
    get_settings,
)
from triage.inference.factory import load_predictor
from triage.inference.predictor import Predictor
from triage.models.registry import dump_json

logger = logging.getLogger("triage.benchmark")

NS_PER_MS = 1_000_000
PERCENT = 100
REF_PREFIX = "ref: "
GIT_SHA_CHARS = 8
MS_PER_S = 1_000
CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
RSS_KB_TO_MB = 1024
BYTES_PER_MB = 1024 * 1024
SYNTHETIC_COPIES = 50
Mode = str  # "inprocess" | "http"


@dataclass(frozen=True)
class LatencyStats:
    """Resumo de uma amostra de latências (ms)."""

    n: int
    p50: float
    p95: float
    p99: float
    mean: float
    max: float


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Percentil ``q`` (0-100) por interpolação linear, sobre valores já ordenados."""
    if not sorted_values:
        msg = "amostra vazia"
        raise ValueError(msg)
    if not 0 <= q <= PERCENT:
        msg = "q deve estar entre 0 e 100"
        raise ValueError(msg)
    position = (len(sorted_values) - 1) * q / PERCENT
    low, high = math.floor(position), math.ceil(position)
    weight = position - low
    return float(sorted_values[low] * (1 - weight) + sorted_values[high] * weight)


def summarize(latencies_ms: Sequence[float]) -> LatencyStats:
    """p50/p95/p99, média e máximo de uma amostra de latências em ms."""
    ordered = sorted(latencies_ms)
    return LatencyStats(
        n=len(ordered),
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
        p99=percentile(ordered, 99),
        mean=sum(ordered) / len(ordered),
        max=ordered[-1],
    )


def throughput(batch_size: int, latencies_ms: Sequence[float]) -> float:
    """Laudos por segundo: laudos processados / tempo total das chamadas (concorrência 1)."""
    total_s = sum(latencies_ms) / MS_PER_S
    return batch_size * len(latencies_ms) / total_s


def load_texts(processed_dir: Path) -> tuple[list[str], str]:
    """Textos do holdout real (ordem fixa) ou, sem dados, sintéticos. Devolve (textos, origem)."""
    dataset, splits = processed_dir / DATASET_FILENAME, processed_dir / SPLITS_FILENAME
    if dataset.is_file() and splits.is_file():
        merged = pd.read_parquet(dataset).merge(pd.read_parquet(splits), on="uid")
        holdout = merged[merged["split"] == SPLIT_HOLDOUT].sort_values("uid")
        if len(holdout):
            return holdout[COL_TEXT].astype(str).tolist(), "holdout"
    return list(WARMUP_TEXTS) * SYNTHETIC_COPIES, "synthetic"


def batches(texts: Sequence[str], size: int) -> Iterator[list[str]]:
    """Lotes de ``size`` laudos ciclando ``texts`` em ordem fixa, indefinidamente."""
    cycle = itertools.cycle(texts)
    while True:
        yield [next(cycle) for _ in range(size)]


def measure(
    call: Callable[[list[str]], object],
    texts: Sequence[str],
    batch_size: int,
    *,
    warmup: int,
    n: int,
) -> list[float]:
    """Executa ``warmup`` chamadas descartadas e ``n`` medidas; devolve latências em ms."""
    source = batches(texts, batch_size)
    for _ in range(warmup):
        call(next(source))
    latencies = []
    for _ in range(n):
        batch = next(source)
        started = time.perf_counter_ns()
        call(batch)
        latencies.append((time.perf_counter_ns() - started) / NS_PER_MS)
    return latencies


def _http_caller(client: httpx.Client) -> Callable[[list[str]], object]:
    def call(batch: list[str]) -> object:
        if len(batch) == 1:
            response = client.post("/predict", json={"text": batch[0]})
        else:
            response = client.post("/predict/batch", json={"texts": batch})
        response.raise_for_status()
        return response

    return call


def _cgroup_cpu_quota() -> str | None:
    try:
        return CGROUP_CPU_MAX.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _git_commit() -> str | None:
    """Commit atual lendo `.git` (o container não tem o binário `git`)."""
    git_dir = Path(".git")
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith(REF_PREFIX):
            head = (git_dir / head.removeprefix(REF_PREFIX)).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return head[:GIT_SHA_CHARS] or None


def environment() -> dict[str, Any]:
    """Ambiente da medição (reprodutibilidade)."""
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cgroup_cpu_max": _cgroup_cpu_quota(),
        "git_commit": _git_commit(),
    }


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_KB_TO_MB


def _artifact_mb(champion_dir: Path) -> float:
    return (champion_dir / MODEL_FILENAME).stat().st_size / BYTES_PER_MB


def _scenario(batch_size: int, latencies: list[float]) -> dict[str, Any]:
    stats = summarize(latencies)
    return {
        "batch_size": batch_size,
        **asdict(stats),
        "p95_per_report_ms": stats.p95 / batch_size,
        "throughput_reports_per_s": throughput(batch_size, latencies),
    }


def run_inprocess(
    predictor: Predictor, texts: Sequence[str], batch_sizes: Sequence[int], *, warmup: int, n: int
) -> list[dict[str, Any]]:
    """Mede ``Predictor.predict`` direto, sem rede."""
    return [
        _scenario(size, measure(predictor.predict, texts, size, warmup=warmup, n=n))
        for size in batch_sizes
    ]


def run_http(
    client: httpx.Client, texts: Sequence[str], batch_sizes: Sequence[int], *, warmup: int, n: int
) -> list[dict[str, Any]]:
    """Mede ponta a ponta contra a API (lote 1 em ``/predict``, demais em ``/predict/batch``)."""
    call = _http_caller(client)
    return [_scenario(size, measure(call, texts, size, warmup=warmup, n=n)) for size in batch_sizes]


def render_markdown(report: dict[str, Any]) -> str:
    """Tabela em Markdown (PT-BR) de um relatório."""
    env, model = report["environment"], report["model"]
    rss = "n/d (modo http)" if report["peak_rss_mb"] is None else f"{report['peak_rss_mb']} MB"
    lines = [
        f"# Latência: {report['label']}",
        "",
        f"- Modo: `{report['mode']}`; backend `{model['backend']}`; versão `{model['version']}`",
        f"- Protocolo: {report['warmup']} aquecimentos descartados, {report['n']} medições "
        f"por cenário, concorrência 1; textos: {report['text_source']}",
        f"- Ambiente: Python {env['python']}, scikit-learn {env['sklearn']}, "
        f"{env['cpu_count']} CPU(s) visíveis, cgroup cpu.max: {env['cgroup_cpu_max']}, "
        f"commit {env['git_commit']}",
        f"- Artefato: {model['artifact_mb']:.2f} MB; carga do modelo: "
        f"{model['load_time_ms']:.0f} ms (no processo do benchmark); RSS máx.: "
        f"{rss}",
        "",
        "| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["scenarios"]:
        lines.append(
            f"| {row['batch_size']} | {row['p50']:.2f} | {row['p95']:.2f} | {row['p99']:.2f} "
            f"| {row['mean']:.2f} | {row['max']:.2f} | {row['throughput_reports_per_s']:.0f} |"
        )
    first = report["scenarios"][0]
    if first["batch_size"] == 1 and report["mode"] == "http":
        verdict = "atingida" if first["p95"] < LATENCY_SLO_P95_MS else "NÃO atingida"
        lines += [
            "",
            f"Meta de serviço (p95 < {LATENCY_SLO_P95_MS:.0f} ms por laudo via HTTP, lote 1): "
            f"**{verdict}** (p95 = {first['p95']:.2f} ms).",
        ]
    return "\n".join([*lines, ""])


def write_report(report: dict[str, Any], reports_dir: Path) -> Path:
    """Grava ``<label>.json`` e ``<label>.md`` em ``reports_dir/latency``."""
    target = reports_dir / BENCH_REPORTS_SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    dump_json(report, target / f"{report['label']}.json")
    (target / f"{report['label']}.md").write_text(render_markdown(report), encoding="utf-8")
    return target


def run_benchmark(
    *,
    mode: Mode,
    label: str,
    batch_sizes: Sequence[int],
    warmup: int,
    n: int,
    settings: Settings,
    url: str | None = None,
    backend: ModelBackend | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Executa o benchmark e devolve o relatório (sem gravar)."""
    texts, source = load_texts(settings.processed_dir)
    started = time.perf_counter_ns()
    predictor = load_predictor(settings.champion_path, backend or settings.model_backend)
    load_ms = (time.perf_counter_ns() - started) / NS_PER_MS
    if mode == "http":
        with client or httpx.Client(base_url=url or "", timeout=BENCH_HTTP_TIMEOUT_S) as http:
            info = http.get("/model").json()
            scenarios = run_http(http, texts, batch_sizes, warmup=warmup, n=n)
        model = {"backend": info["backend"], "version": info["version"]}
    else:
        scenarios = run_inprocess(predictor, texts, batch_sizes, warmup=warmup, n=n)
        model = {"backend": predictor.backend, "version": predictor.version}
    return {
        "label": label,
        "mode": mode,
        "url": url,
        "warmup": warmup,
        "n": n,
        "text_source": f"{source} ({len(texts)} laudos, ciclados em ordem fixa)",
        "environment": environment(),
        "model": {
            **model,
            "load_time_ms": load_ms,
            "artifact_mb": _artifact_mb(settings.champion_path),
        },
        "peak_rss_mb": round(_peak_rss_mb(), 1) if mode == "inprocess" else None,
        "scenarios": scenarios,
    }


def build_parser() -> argparse.ArgumentParser:
    """Parser do CLI."""
    parser = argparse.ArgumentParser(prog="python -m triage.benchmark.latency")
    parser.add_argument("--mode", choices=("inprocess", "http"), required=True)
    parser.add_argument("--label", required=True, help="nome dos arquivos em reports/latency/")
    parser.add_argument("--url", help="URL da API (modo http), ex.: http://api:8000")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=list(BENCH_BATCH_SIZES))
    parser.add_argument("--warmup", type=int, default=BENCH_WARMUP)
    parser.add_argument("--n", type=int, default=BENCH_MEASURED)
    parser.add_argument("--backend", choices=("sklearn", "onnx"), default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI."""
    args = build_parser().parse_args(argv)
    if args.mode == "http" and not args.url:
        build_parser().error("--url é obrigatório no modo http")
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    report = run_benchmark(
        mode=args.mode,
        label=args.label,
        batch_sizes=args.batch_sizes,
        warmup=args.warmup,
        n=args.n,
        settings=settings,
        url=args.url,
        backend=args.backend,
    )
    target = write_report(report, settings.reports_dir)
    logger.info("Relatório gravado em %s", target / f"{args.label}.json")
    sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
