# Latência: baseline_sklearn_http

- Modo: `http`; backend `sklearn`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit fe740557
- Artefato: 0.14 MB; carga do modelo: 1349 ms (no processo do benchmark); RSS máx.: n/d (modo http)

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.12 | 2.48 | 2.79 | 2.17 | 42.25 | 460 |
| 8 | 2.66 | 3.26 | 3.75 | 2.80 | 50.46 | 2855 |
| 32 | 4.06 | 5.02 | 5.64 | 4.23 | 56.01 | 7557 |

Meta de serviço (p95 < 50 ms por laudo via HTTP, lote 1): **atingida** (p95 = 2.48 ms).
