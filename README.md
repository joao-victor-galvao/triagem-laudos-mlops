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

## Retreino orquestrado (Airflow)

O retreino é uma DAG do Airflow 3 (`dags/triage_training.py`) em um **profile próprio do compose**,
porque as dependências do Airflow são pesadas e conflitam com as do pipeline. O isolamento é feito
assim: a imagem `docker/airflow.Dockerfile` parte de `apache/airflow:3.4.1-python3.12` e cria um
**venv separado** (`/opt/triage-venv`) com as dependências do projeto (export do `poetry.lock`); o
Airflow fica no ambiente dele e cada tarefa roda no venv com `@task.external_python`. O código do
projeto entra por bind mount (`/opt/airflow/project`), sem ser copiado para a imagem, e as tarefas só
chamam funções de `src/triage/orchestration/steps.py`.

### Como subir

```bash
cp .env.example .env     # defina ADMIN_TOKEN (recarga da API) e AIRFLOW_ADMIN_PASSWORD (senha da UI)
docker compose --profile airflow up -d --build   # sobe api + postgres + Airflow
```

UI em <http://localhost:8080>, usuário **`admin`**, senha = `AIRFLOW_ADMIN_PASSWORD` do `.env`
(autenticação local simples, só para laboratório). Serviços: `postgres`, `airflow-init` (migração do
banco), `airflow-apiserver`, `airflow-scheduler` e `airflow-dag-processor`, em `LocalExecutor`.

### Como disparar as ondas

Pela UI: *Trigger DAG* abre um formulário com os parâmetros. Pela CLI:

```bash
docker compose --profile airflow exec airflow-scheduler \
  airflow dags trigger triage_training --conf '{"wave": 2, "label_noise": 0.0}'
docker compose --profile airflow exec airflow-scheduler airflow dags list-runs triage_training
```

| Parâmetro | Significado |
|---|---|
| `wave` (1 a 3, ou vazio) | Onda cumulativa de treino (50%, 75% e 100% do treino). Vazio = próxima onda: 1 + onda do campeão atual. |
| `label_noise` (0 a 0,5) | Fração dos rótulos **do treino da onda** embaralhada de forma determinística. Só para demonstrar que o gate recusa um modelo pior; nunca toca o holdout. |

Fluxo: `ingest` → `validate_and_build` → `split` → `train` → `evaluate` → `quality_gate` →
(`branch_on_gate`) → `promote` → `reload_api` **ou** `skip_promotion`. Agenda semanal, `catchup=False`,
`retries` nas tarefas de I/O (`ingest` e `reload_api`).

### O que o gate decide

O candidato só é promovido se, no **mesmo holdout** do campeão: (a) o F2 da classe urgente for >= o do
campeão (empate promove); (b) a taxa de urgente classificado como normal não piorar; (c) os dois
tiverem o mesmo `split_hash` (se o campeão não tiver o hash, ele é reavaliado no holdout atual); e
(d) a paridade ONNX passar (entra na Etapa 4; hoje é um hook sempre aprovado, com o motivo
registrado). Sem campeão, promove. A decisão e os motivos ficam em
`models/registry/<versão>/gate.json` e em `reports/gate/<versão>.json`.

### Demonstração (execução real)

| # | Onda | Ruído | Versão | F2 urgente (holdout) | Urgente→normal | Decisão |
|---|---:|---:|---|---:|---:|---|
| 1 | 2 | 0 | `...-w2` (logreg) | 0,7305 (campeão: 0,7268) | 0,00% | **promovida**, API recarregada |
| 2 | 3 | 0,3 | `...-w3` (logreg) | 0,7071 (campeão: 0,7305) | 0,00% | **recusada** (F2 pior); campeão mantido |
| 3 | 3 | 0 | `...-w3` (linearsvc) | 0,7453 (campeão: 0,7305) | 0,00% | **promovida**, API recarregada |

Detalhes, versões completas e motivos em [`reports/airflow_demo.md`](reports/airflow_demo.md). As
diferenças de F2 entre as ondas ficam dentro do IC 95% do holdout: a demonstração valida o mecanismo
do gate, não um ganho estatisticamente significativo. O gate escolhe entre poucas versões usando o
holdout, o que gera um viés otimista pequeno; hiperparâmetros e limiar saem só da validação cruzada.

### Como restaurar o campeão da onda 1

O campeão versionado em `models/champion/` é sempre o da **onda 1** (ponto de partida da demo). Depois
de rodar a DAG ele muda no disco local; para voltar ao versionado:

```bash
git checkout -- models/champion
curl -s -X POST http://localhost:8000/admin/reload -H "X-Admin-Token: $ADMIN_TOKEN"   # API em uso
```

## CI/CD

| Workflow / job | O que garante | Bloqueia merge |
|---|---|---|
| `ci.yml` › `quality` | `poetry check --lock`, ruff (lint e formato) e mypy strict | sim |
| `ci.yml` › `tests` | pytest com cobertura >= 85%, só dados sintéticos (offline) | sim |
| `ci.yml` › `dag-check` | instala o Airflow na versão da imagem (constraints oficiais, Python 3.12) e valida a DAG: import sem erros, tarefas, ordem, params, agenda e `catchup` | sim |
| `ci.yml` › `docker` | build do estágio `api` e smoke test (`/ready` e `/predict`) | sim |
| `pr-title.yml` | título do PR em Conventional Commits (`feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`) | sim |
| `release.yml` (CD) | em push na `main` e tags `v*`: build, smoke test e publicação no GHCR | n/a |
| `dependabot.yml` | atualizações mensais (Actions, Poetry e Docker), até 3 PRs, minor/patch agrupados | n/a |

**Imagem publicada:** `ghcr.io/joao-victor-galvao/triagem-laudos-mlops-api`, com as tags `sha-<curto>`,
`latest` (só da `main`) e a versão semver quando há tag `vX.Y.Z`; labels OCI incluem a origem do
repositório. O `release.yml` repete um smoke test antes de publicar em vez de depender do CI via
`workflow_run`: é mais simples (um workflow só, funciona igual para `main` e tags) e garante que o
artefato publicado sobe; a qualidade do código já é exigida no PR que chega à `main`.

```bash
docker run --rm -p 8000:8000 -e ADMIN_TOKEN=troque-me ghcr.io/joao-victor-galvao/triagem-laudos-mlops-api:latest
```

## Arquitetura em nuvem

A triagem tem valor quando o laudo é emitido, então a inferência é **síncrona e em tempo real**,
e o retreino é **em batch**. A proposta (apenas documentada) é a AWS `sa-east-1`, por causa da LGPD:
API em ECS Fargate atrás de ALB interno, imagens no ECR, modelos versionados e criptografados no
S3, retreino no MWAA (Airflow gerenciado), métricas no Managed Prometheus/Grafana e logs sem
conteúdo clínico no CloudWatch. O diagrama, as alternativas descartadas (Lambda, SageMaker, EKS,
batch puro, Cloud Run, Container Apps), a estimativa de custo e a seção de segurança/LGPD estão na
[ADR 0001](docs/adr/0001-arquitetura-nuvem-aws.md).
