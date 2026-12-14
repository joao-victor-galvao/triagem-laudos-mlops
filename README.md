# Triagem de laudos com MLOps

Classificação de urgência de laudos de raio-X de tórax (normal / atenção / urgente) servida por API, com CI/CD, retreino orquestrado, monitoramento e otimização de latência.

Tech Challenge Fase 3, pós-graduação em Machine Learning Engineering (FIAP). Em construção.

## Como rodar (desenvolvimento)

Todo o desenvolvimento roda em Docker (não é preciso ter Python instalado):

```bash
docker compose --profile dev build dev
docker compose run --rm dev pytest
docker compose run --rm dev ruff check .
docker compose run --rm dev mypy src
```

## Como rodar a API

```bash
cp .env.example .env            # defina ADMIN_TOKEN para habilitar o /admin/reload
docker compose up -d --build api
```

A imagem da API tem ~450 MB (só dependências de serviço, sem pandas nem Poetry, com uvloop e httptools). Ela sobe em `http://localhost:8000` (documentação interativa em
[`/docs`](http://localhost:8000/docs)) com 1 CPU e 1 GB de memória. Exemplos:

```bash
# Um laudo
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "Frontal and lateral views of the chest. There is a moderate right pleural effusion with adjacent basilar consolidation."}'

# Vários laudos de uma vez (1 a 64)
curl -s -X POST http://localhost:8000/predict/batch -H 'Content-Type: application/json' \
  -d '{"texts": ["The lungs are clear.", "Large right pneumothorax."]}'

# Modelo em uso (versão, limiar, métricas do holdout com IC 95%)
curl -s http://localhost:8000/model

# Recarregar o campeão sem derrubar o serviço
curl -s -X POST http://localhost:8000/admin/reload -H "X-Admin-Token: $ADMIN_TOKEN"
```

Outros endpoints: `GET /health` (liveness) e `GET /ready` (modelo carregado). Erros seguem o
formato `{"error": {"code", "message", "request_id"}}`. O texto do laudo **nunca** vai para os
logs (só método, rota, status, duração, tamanho e `X-Request-ID`).

## Latência de base

Baseline da Etapa 1: modelo sklearn (regressão logística, limiar 0,40), 2.000 medições por
cenário após 200 de aquecimento, concorrência 1, container limitado a **1 vCPU / 1 GB**, textos do
holdout. Meta de serviço: **p95 < 50 ms por laudo via HTTP (lote 1)**, atingida com folga.

| Cenário (lote 1) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| HTTP (`/predict`) | 2,25 | 2,73 | 3,12 |
| In-process (modelo puro) | 0,61 | 0,82 | 0,99 |

Tabelas completas (lotes 1, 8 e 32, vazão, carga, memória e ambiente) em
[`reports/latency/`](reports/latency/). Para reproduzir:

```bash
docker compose up -d --build api
docker compose --profile bench run --rm bench python -m triage.benchmark.latency \
  --mode http --url http://api:8000 --label baseline_sklearn_http
docker compose --profile bench run --rm bench python -m triage.benchmark.latency \
  --mode inprocess --label baseline_sklearn_inprocess
docker compose down
```

## Arquitetura em nuvem

A triagem tem valor quando o laudo é emitido, então a inferência é **síncrona e em tempo real**,
e o retreino é **em batch**. A proposta (apenas documentada) é a AWS `sa-east-1`, por causa da LGPD:
API em ECS Fargate atrás de ALB interno, imagens no ECR, modelos versionados e criptografados no
S3, retreino no MWAA (Airflow gerenciado), métricas no Managed Prometheus/Grafana e logs sem
conteúdo clínico no CloudWatch. O diagrama, as alternativas descartadas (Lambda, SageMaker, EKS,
batch puro, Cloud Run, Container Apps), a estimativa de custo e a seção de segurança/LGPD estão na
[ADR 0001](docs/adr/0001-arquitetura-nuvem-aws.md).
