"""Estatística e laço de medição de latência (só biblioteca padrão: leve para processos isolados).

Compartilhado por :mod:`triage.benchmark.latency` (medida contra o campeão ou a API) e
:mod:`triage.benchmark.compare` (cada backend roda num processo próprio, para medir memória sem
carregar bibliotecas de outro backend).
"""

import itertools
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any

NS_PER_MS = 1_000_000
PERCENT = 100
MS_PER_S = 1_000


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


def scenario(batch_size: int, latencies: list[float]) -> dict[str, Any]:
    """Estatísticas, p95 por laudo e vazão de um cenário (um tamanho de lote)."""
    stats = summarize(latencies)
    return {
        "batch_size": batch_size,
        **asdict(stats),
        "p95_per_report_ms": stats.p95 / batch_size,
        "throughput_reports_per_s": throughput(batch_size, latencies),
    }
