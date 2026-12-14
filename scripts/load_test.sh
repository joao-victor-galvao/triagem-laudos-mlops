#!/usr/bin/env bash
# Gera carga na API (via serviço `bench`) para os painéis do Grafana ganharem dados.
# Uso: scripts/load_test.sh [--duration 180] [--rps 20] [outras opções de triage.benchmark.load]
# Padrão: 180 s a 20 req/s, 10% em lote e 2% inválidas (422). A API precisa estar no ar
# (`docker compose up -d`).
set -euo pipefail
cd "$(dirname "$0")/.."
exec docker compose --profile bench run --rm bench \
    python -m triage.benchmark.load --url http://api:8000 --duration 180 "$@"
