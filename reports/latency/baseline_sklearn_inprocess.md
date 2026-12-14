# Latência: baseline_sklearn_inprocess

- Modo: `inprocess`; backend `sklearn`; versão `20261214T154510Z-2c2fdcf3-w1`
- Protocolo: 200 aquecimentos descartados, 2000 medições por cenário, concorrência 1; textos: holdout (746 laudos, ciclados em ordem fixa)
- Ambiente: Python 3.12.16, scikit-learn 1.10.0, 16 CPU(s) visíveis, cgroup cpu.max: 100000 100000, commit fe740557
- Artefato: 0.14 MB; carga do modelo: 1324 ms (no processo do benchmark); RSS máx.: 255.7 MB

| Lote | p50 (ms) | p95 (ms) | p99 (ms) | média (ms) | máx (ms) | vazão (laudos/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.62 | 0.95 | 1.05 | 0.66 | 3.27 | 1508 |
| 8 | 0.94 | 1.34 | 1.55 | 0.98 | 1.95 | 8135 |
| 32 | 1.88 | 2.72 | 3.17 | 1.96 | 3.77 | 16322 |
