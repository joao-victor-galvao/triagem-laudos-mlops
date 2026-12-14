# Latência: baseline_sklearn_inprocess

- Modo: `inprocess`; backend `sklearn`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit 66d4f169
- Artefato: 0.14 MB; carga do modelo: 1337 ms (no processo do benchmark); RSS máx.: 252.4 MB

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.61 | 0.82 | 0.99 | 0.63 | 1.21 | 1588 |
| 8 | 0.95 | 1.40 | 1.66 | 1.00 | 2.07 | 8028 |
| 32 | 1.92 | 2.76 | 3.32 | 2.01 | 5.02 | 15907 |
