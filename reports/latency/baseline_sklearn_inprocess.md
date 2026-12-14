# Latência: baseline_sklearn_inprocess

- Modo: `inprocess`; backend `sklearn`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit 4b866384
- Artefato: 0.14 MB; carga do modelo: 1438 ms (no processo do benchmark); RSS máx.: 254.7 MB

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.62 | 0.97 | 1.09 | 0.66 | 3.16 | 1511 |
| 8 | 0.93 | 1.29 | 1.62 | 0.97 | 2.18 | 8257 |
| 32 | 1.91 | 2.79 | 3.27 | 2.00 | 4.23 | 16027 |
