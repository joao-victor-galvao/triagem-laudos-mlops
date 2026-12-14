# Latência: baseline_sklearn_http

- Modo: `http`; backend `sklearn`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit 4b866384
- Artefato: 0.14 MB; carga do modelo: 1376 ms (no processo do benchmark); RSS máx.: n/d (modo http)

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.38 | 2.95 | 3.67 | 2.57 | 51.84 | 389 |
| 8 | 3.03 | 4.00 | 4.69 | 3.12 | 5.69 | 2566 |
| 32 | 4.33 | 5.41 | 6.36 | 4.56 | 53.32 | 7022 |

Meta de serviço (p95 < 50 ms por laudo via HTTP, lote 1): **atingida** (p95 = 2.95 ms).
