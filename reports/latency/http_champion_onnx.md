# Latência: http_champion_onnx

- Modo: `http`; backend `onnx`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, ONNX Runtime 1.32.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit d87476d3
- Artefato: 0.20 MB; carga do modelo: 14 ms (no processo do benchmark); RSS máx.: n/d (modo http)

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.80 | 2.31 | 2.99 | 1.96 | 47.81 | 511 |
| 8 | 2.40 | 3.02 | 3.48 | 2.46 | 4.58 | 3250 |
| 32 | 4.40 | 5.71 | 7.20 | 4.65 | 55.91 | 6879 |

Meta de serviço (p95 < 50 ms por laudo via HTTP, lote 1): **atingida** (p95 = 2.31 ms).
