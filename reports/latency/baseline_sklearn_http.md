# Latência: baseline_sklearn_http

- Modo: `http`; backend `sklearn`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit 66d4f169
- Artefato: 0.14 MB; carga do modelo: 1365 ms (no processo do benchmark); RSS máx.: n/d (modo http)

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.25 | 2.73 | 3.12 | 2.43 | 51.20 | 412 |
| 8 | 2.59 | 3.11 | 3.43 | 2.64 | 3.80 | 3030 |
| 32 | 4.20 | 5.09 | 5.55 | 4.38 | 52.96 | 7313 |

Meta de serviço (p95 < 50 ms por laudo via HTTP, lote 1): **atingida** (p95 = 2.73 ms).
