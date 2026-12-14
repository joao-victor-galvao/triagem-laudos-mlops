"""Gerador de carga com taxa controlada, para dar sinal aos painéis do Grafana.

Uso (dentro da rede do compose)::

    python -m triage.benchmark.load --url http://api:8000 --rps 20 --duration 180

Mistura chamadas a ``/predict`` (laudo único), ``/predict/batch`` (``--batch-fraction``, com 2 a
16 laudos) e requisições inválidas que geram 422 (``--invalid-fraction``). O plano de requisições
é determinístico dado ``--seed``. Os textos vêm do holdout real de ``data/processed`` se existir;
senão, são sintéticos. O log e o resumo nunca incluem texto de laudo.
"""

import argparse
import logging
import random
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import httpx

from triage.benchmark.latency import load_texts, percentile
from triage.config import (
    BENCH_HTTP_TIMEOUT_S,
    DEFAULT_SEED,
    LOAD_BATCH_RANGE,
    LOAD_DEFAULT_BATCH_FRACTION,
    LOAD_DEFAULT_CONCURRENCY,
    LOAD_DEFAULT_DURATION_S,
    LOAD_DEFAULT_INVALID_FRACTION,
    LOAD_DEFAULT_RPS,
    get_settings,
)

logger = logging.getLogger("triage.benchmark.load")

NS_PER_MS = 1_000_000
KIND_SINGLE = "single"
KIND_BATCH = "batch"
KIND_INVALID = "invalid"
TRANSPORT_ERROR = "erro_de_rede"
INVALID_PAYLOADS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("/predict", {"text": ""}),
    ("/predict", {"campo_errado": "x"}),
    ("/predict/batch", {"texts": []}),
)
"""Requisições malformadas (todas geram 422): texto vazio, campo ausente e lote vazio."""


@dataclass(frozen=True)
class PlannedRequest:
    """Uma requisição do plano de carga."""

    kind: str
    path: str
    payload: dict[str, Any]


@dataclass
class LoadSummary:
    """Resultado de uma execução de carga."""

    sent: int = 0
    by_status: Counter[str] = field(default_factory=Counter)
    by_kind: Counter[str] = field(default_factory=Counter)
    latencies_ms: list[float] = field(default_factory=list)
    elapsed_s: float = 0.0


def plan_requests(
    texts: Sequence[str],
    count: int,
    *,
    batch_fraction: float,
    invalid_fraction: float,
    seed: int = DEFAULT_SEED,
) -> list[PlannedRequest]:
    """Plano determinístico de ``count`` requisições (mesma semente, mesmo plano)."""
    rng = random.Random(seed)
    plan: list[PlannedRequest] = []
    for _ in range(count):
        draw = rng.random()
        if draw < invalid_fraction:
            path, payload = rng.choice(INVALID_PAYLOADS)
            plan.append(PlannedRequest(KIND_INVALID, path, payload))
        elif draw < invalid_fraction + batch_fraction:
            size = rng.randint(*LOAD_BATCH_RANGE)
            batch = [rng.choice(texts) for _ in range(size)]
            plan.append(PlannedRequest(KIND_BATCH, "/predict/batch", {"texts": batch}))
        else:
            plan.append(PlannedRequest(KIND_SINGLE, "/predict", {"text": rng.choice(texts)}))
    return plan


def run_load(
    client: httpx.Client,
    plan: Sequence[PlannedRequest],
    *,
    rps: float,
    concurrency: int,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> LoadSummary:
    """Dispara o plano na taxa ``rps`` (requisição *i* sai em ``i / rps`` s) com N threads."""
    summary = LoadSummary()
    lock = threading.Lock()
    cursor = iter(range(len(plan)))
    start = clock()

    def worker() -> None:
        while True:
            with lock:
                index = next(cursor, None)
            if index is None:
                return
            wait = start + index / rps - clock()
            if wait > 0:
                sleep(wait)
            _send(client, plan[index], summary, lock)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for future in [pool.submit(worker) for _ in range(concurrency)]:
            future.result()
    summary.elapsed_s = clock() - start
    return summary


def _send(
    client: httpx.Client, request: PlannedRequest, summary: LoadSummary, lock: threading.Lock
) -> None:
    started = time.perf_counter_ns()
    try:
        status = str(client.post(request.path, json=request.payload).status_code)
    except httpx.HTTPError:
        status = TRANSPORT_ERROR
    elapsed_ms = (time.perf_counter_ns() - started) / NS_PER_MS
    with lock:
        summary.sent += 1
        summary.by_status[status] += 1
        summary.by_kind[request.kind] += 1
        if status != TRANSPORT_ERROR:
            summary.latencies_ms.append(elapsed_ms)


def render_summary(summary: LoadSummary) -> str:
    """Resumo em PT-BR: enviadas, por tipo e status, e latência observada pelo cliente."""
    lines = [
        f"Requisições enviadas: {summary.sent} em {summary.elapsed_s:.1f} s "
        f"({summary.sent / summary.elapsed_s if summary.elapsed_s else 0:.1f} req/s efetivas)",
        "Por tipo: " + ", ".join(f"{k}={v}" for k, v in sorted(summary.by_kind.items())),
        "Por status: " + ", ".join(f"{k}={v}" for k, v in sorted(summary.by_status.items())),
    ]
    if summary.latencies_ms:
        ordered = sorted(summary.latencies_ms)
        lines.append(
            f"Latência vista pelo cliente (ms): p50={percentile(ordered, 50):.2f} "
            f"p95={percentile(ordered, 95):.2f} p99={percentile(ordered, 99):.2f}"
        )
    return "\n".join([*lines, ""])


def build_parser() -> argparse.ArgumentParser:
    """Parser do CLI."""
    parser = argparse.ArgumentParser(prog="python -m triage.benchmark.load")
    parser.add_argument("--url", required=True, help="URL da API, ex.: http://api:8000")
    parser.add_argument("--rps", type=float, default=LOAD_DEFAULT_RPS, help="taxa alvo (req/s)")
    parser.add_argument("--duration", type=float, default=LOAD_DEFAULT_DURATION_S, help="segundos")
    parser.add_argument("--batch-fraction", type=float, default=LOAD_DEFAULT_BATCH_FRACTION)
    parser.add_argument("--invalid-fraction", type=float, default=LOAD_DEFAULT_INVALID_FRACTION)
    parser.add_argument("--concurrency", type=int, default=LOAD_DEFAULT_CONCURRENCY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rps <= 0 or args.duration <= 0 or args.concurrency < 1:
        parser.error("--rps, --duration e --concurrency devem ser positivos")
    if min(args.batch_fraction, args.invalid_fraction) < 0 or (
        args.batch_fraction + args.invalid_fraction > 1
    ):
        parser.error("as frações devem ser >= 0 e somar no máximo 1")
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    texts, source = load_texts(settings.processed_dir)
    count = max(1, round(args.rps * args.duration))
    plan = plan_requests(
        texts,
        count,
        batch_fraction=args.batch_fraction,
        invalid_fraction=args.invalid_fraction,
        seed=args.seed,
    )
    logger.info("Carga: %d requisições a %.1f req/s; textos: %s", count, args.rps, source)
    with httpx.Client(base_url=args.url, timeout=BENCH_HTTP_TIMEOUT_S) as client:
        summary = run_load(client, plan, rps=args.rps, concurrency=args.concurrency)
    sys.stdout.write(render_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
