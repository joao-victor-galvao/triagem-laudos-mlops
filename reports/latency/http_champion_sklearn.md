# Latência: http_champion_sklearn

- Modo: `http`; backend `sklearn`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, ONNX Runtime 1.32.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit d87476d3
- Artefato: 0.14 MB; carga do modelo: 1585 ms (no processo do benchmark); RSS máx.: n/d (modo http)

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.48 | 3.08 | 3.46 | 2.68 | 57.46 | 373 |
| 8 | 3.22 | 4.14 | 5.12 | 3.46 | 53.16 | 2312 |
| 32 | 4.58 | 6.00 | 6.98 | 4.84 | 54.17 | 6617 |

Meta de serviço (p95 < 50 ms por laudo via HTTP, lote 1): **atingida** (p95 = 3.08 ms).
