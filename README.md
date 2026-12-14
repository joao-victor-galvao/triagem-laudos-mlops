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

A imagem da API tem ~560 MB (só dependências de serviço: `onnxruntime` entra, mas `skl2onnx`, `onnx`, pandas e Poetry não; com uvloop e httptools; o ONNX Runtime soma ~73 MB). O backend padrão é **ONNX** (`MODEL_BACKEND=onnx`); se `model.onnx` não existir no campeão, a API cai para `sklearn` com um aviso no log, e `GET /model` informa o backend efetivo (`MODEL_BACKEND=sklearn docker compose up -d --force-recreate api` usa o anterior). Ela sobe em `http://localhost:8000` (documentação interativa em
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

## Otimização de latência (ONNX)

O pipeline inteiro (TF-IDF + classificador) é exportado para ONNX com `skl2onnx` e servido pelo
ONNX Runtime (1 thread, 1 vCPU). A limpeza do texto e a regra do limiar ficam **fora** do grafo e são
as mesmas nos dois backends. A exportação precisou de três ajustes para o grafo bater com o
scikit-learn (todos cobertos por teste de paridade): tokenizador `[a-zA-Z0-9_]{2,}` (o conversor
aceitava tokens de 1 caractere), correção do `sublinear_tf` (o `skl2onnx` calcula `log(1+tf)` em vez
de `1+log(tf)`, o que deslocava as probabilidades em ~1e-2) e `lowercase=False` no grafo (as
minúsculas já vêm da limpeza). Limitação: o tokenizador do grafo é ASCII (o corpus é inglês e o
holdout não tem caracteres fora de ASCII).

**Principal (campeão, regressão logística, lote 1, 1 vCPU, 2.000 medições):**

| Cenário | Backend | p50 (ms) | p95 (ms) | p99 (ms) | Speedup p50 / p95 |
|---|---|---:|---:|---:|---:|
| HTTP `/predict` | scikit-learn | 2,48 | 3,08 | 3,46 | |
| HTTP `/predict` | ONNX | 1,80 | 2,31 | 2,99 | **1,38x / 1,33x** |
| In-process (só o modelo) | scikit-learn | 0,605 | 0,724 | 0,856 | |
| In-process (só o modelo) | ONNX | 0,094 | 0,139 | 0,164 | **6,4x / 5,2x** |

Interpretação honesta: o ganho do **modelo** é grande (5 a 6 vezes), mas o do **serviço** é modesto
(~1,3x), porque cerca de 1,7 ms por requisição são de FastAPI, validação, serialização e rede, que o
ONNX não muda. Em lote de 32 via HTTP o ganho some (1,04x). A meta de p95 < 50 ms já era atendida e
continua. A memória do container caiu de ~119 MB para ~70 MB (`docker stats`).

**Por modelo (in-process, lote 1, p50 e p95 em ms):**

| Modelo | scikit-learn | ONNX | Speedup p50 / p95 | Artefato (MB) |
|---|---:|---:|---:|---|
| Regressão logística (campeão) | 0,605 / 0,724 | 0,094 / 0,139 | 6,4x / 5,2x | 0,22 -> 0,20 |
| LinearSVC calibrado | 2,204 / 2,876 | 0,131 / 0,192 | 16,8x / 15,0x | 0,43 -> 0,33 |
| Random forest (300 árvores) | 18,845 / 29,433 | 0,182 / 0,270 | 103x / 109x | 22,3 -> 5,2 |

![p95 por modelo e backend (lote 1)](reports/latency/comparison.png)

Com lote 32 o ganho encolhe (logreg 1,3x, LinearSVC 2,1x, floresta 6,4x no p50). **Por que difere:** nos
lineares a conta é minúscula e o scikit-learn gasta o tempo em sobrecusto de Python por chamada (no
campeão: 374 µs de TF-IDF e 208 µs de classificador, contra 94 µs do grafo ONNX inteiro); a floresta
percorre as 300 árvores num laço Python (~61 µs por árvore, 18 ms no total) e o ONNX faz isso em C++;
fixar `n_jobs=1` não muda nada, então o gargalo não é paralelismo. Tabelas completas, memória, tempo de
carga e HTTP por lote: [`reports/latency/comparison.md`](reports/latency/comparison.md).

**Paridade** (holdout inteiro, 746 laudos, classe após o limiar): logreg, LinearSVC, floresta e
Complement NB têm **100% de concordância** e diferença máxima de probabilidade entre 1e-7 e 5e-6.
Critério para promover: concordância >= 99,5% **e** diferença máxima < 1e-4; a paridade é requisito do
quality gate. A regra de decisão ganhou uma tolerância de 1e-6, porque as probabilidades da floresta
são frações exatas (k/300) que caem sobre a grade do limiar e o float32 do ONNX as desloca na última
casa.

**Quantização dinâmica int8:** sem efeito nos três modelos principais (lineares e árvores usam
operadores `ai.onnx.ml`, que ela não toca; o grafo sai idêntico e nada é gravado). O único modelo com
`MatMul`, o Complement NB, quantiza, mas ganha pouco (p95 de 0,188 para 0,159 ms) e **sai do critério de
paridade** (98,93% de concordância, diferença máxima 2e-2). Não é usada em produção.

```bash
docker compose run --rm dev python -m triage.pipeline export-onnx            # ONNX + paridade do campeão
docker compose run --rm dev python -m triage.benchmark.prepare_models        # modelos do benchmark
docker compose --profile bench run --rm --no-deps bench python -m triage.benchmark.compare inprocess
# HTTP: MODEL_BACKEND=<sklearn|onnx> docker compose up -d --force-recreate api, e depois o latency --mode http
docker compose --profile bench run --rm --no-deps bench python -m triage.benchmark.compare report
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

Fluxo: `ingest` → `validate_and_build` → `split` → `train` → `evaluate` →
`export_onnx_and_check_parity` → `quality_gate` → (`branch_on_gate`) → `promote` → `reload_api` **ou**
`skip_promotion`. A tarefa `export_onnx_and_check_parity` (exportar e medir a paridade numa só, pois
compartilham o modelo carregado) grava o `model.onnx` e o bloco `parity` da versão. Agenda semanal, `catchup=False`,
`retries` nas tarefas de I/O (`ingest` e `reload_api`).

### O que o gate decide

O candidato só é promovido se, no **mesmo holdout** do campeão: (a) o F2 da classe urgente for >= o do
campeão (empate promove); (b) a taxa de urgente classificado como normal não piorar; (c) os dois
tiverem o mesmo `split_hash` (se o campeão não tiver o hash, ele é reavaliado no holdout atual); e
(d) a paridade ONNX passar: o candidato precisa ter ONNX válido, com concordância de classe >= 99,5%
e diferença máxima de probabilidade < 1e-4 (vale também para a primeira versão). Sem campeão, só (d)
se aplica. A decisão e os motivos ficam em
`models/registry/<versão>/gate.json` e em `reports/gate/<versão>.json`.

### Demonstração (execução real)

| # | Onda | Ruído | Versão | F2 urgente (holdout) | Urgente→normal | Decisão |
|---|---:|---:|---|---:|---:|---|
| 1 | 2 | 0 | `...-w2` (logreg) | 0,7305 (campeão: 0,7268) | 0,00% | **promovida**, API recarregada |
| 2 | 3 | 0,3 | `...-w3` (logreg) | 0,7071 (campeão: 0,7305) | 0,00% | **recusada** (F2 pior); campeão mantido |
| 3 | 3 | 0 | `...-w3` (linearsvc) | 0,7453 (campeão: 0,7305) | 0,00% | **promovida**, API recarregada |

Após a Etapa 4, uma run adicional (onda 2, ruído 0) validou as tarefas novas: paridade de 100% (diferença
máxima 1,1e-7), gate aprovado, promoção e reload com `backend: onnx`; o campeão foi restaurado à onda 1
depois (seção "Validação após ONNX" do relatório).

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
| `ci.yml` › `onnx-parity` | treina modelos minúsculos sintéticos, exporta logreg, LinearSVC, floresta e Complement NB para ONNX e exige o critério de paridade do gate | sim |
| `ci.yml` › `dag-check` | instala o Airflow na versão da imagem (constraints oficiais, Python 3.12) e valida a DAG: import sem erros, tarefas, ordem, params, agenda e `catchup` | sim |
| `ci.yml` › `monitoring-check` | `promtool check config` e `check rules` (container `prom/prometheus`, mesma tag do compose) e validação do dashboard do Grafana | sim |
| `ci.yml` › `docker` | build do estágio `api` e smoke test (`/ready`, `/predict` e backend `onnx` em `/model`) | sim |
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

## Monitoramento

`docker compose up -d --build` sobe a API, o Prometheus e o Grafana (perfil padrão); o dashboard já
vem provisionado como código (`monitoring/grafana/`), sem nenhum clique.

| Serviço | URL | Acesso |
|---|---|---|
| API | <http://localhost:8000> (métricas em `/metrics`) | n/a |
| Prometheus | <http://localhost:9090> (alertas em `/alerts`) | n/a |
| Grafana | <http://localhost:3000> (abre direto no dashboard) | **anônimo somente leitura** (Viewer) para a demo; para editar, entre com `admin` e a senha `GRAFANA_ADMIN_PASSWORD` do `.env` (padrão `admin`) |

```bash
docker compose up -d --build                  # API + Prometheus + Grafana
scripts/load_test.sh                          # 3 min a 20 req/s, para os gráficos ganharem dados
docker compose --profile bench run --rm bench python -m triage.benchmark.load \
    --url http://api:8000 --rps 50 --duration 60 --invalid-fraction 0.1   # carga customizada
```

O gerador de carga (`triage.benchmark.load`) mistura `/predict`, `/predict/batch` (`--batch-fraction`,
2 a 16 laudos) e requisições inválidas que geram 422 (`--invalid-fraction`), com laudos reais do
holdout (ou sintéticos, sem dados), taxa controlada (`--rps`), `--concurrency` e `--seed`. Ao final
imprime o resumo (enviadas, por status e latência p50/p95/p99 vista pelo cliente).

![Dashboard do Grafana](docs/imagens/grafana-dashboard.png)

### Métricas da API

Instrumentação em `src/triage/api/metrics.py` (registro próprio por aplicação) e no middleware
ASGI existente, que reaproveita o mesmo cronômetro do log.

| Métrica | Tipo | Rótulos | O que mede |
|---|---|---|---|
| `http_requests_total` | counter | `method`, `route`, `status` | requisições HTTP; `route` é o **template** (`/predict`), nunca o caminho cru (sem rota casada: `unmatched`) |
| `http_request_duration_seconds` | histogram | `method`, `route` | latência ponta a ponta; buckets de 0,5 ms a 2,5 s |
| `http_requests_in_flight` | gauge | n/a | requisições em andamento |
| `model_inference_duration_seconds` | histogram | `backend`, `endpoint` | só o tempo do modelo |
| `predictions_total` | counter | `label` | laudos por classe prevista (o lote conta cada laudo) |
| `prediction_confidence` | histogram | `label` | probabilidade da classe prevista |
| `request_text_length_chars` | histogram | n/a | tamanho de cada laudo recebido (indicador de mudança na entrada) |
| `model_info` | gauge (=1) | `version`, `backend`, `candidate`, `wave` | modelo em produção; ao recarregar, a série antiga é removida |
| `model_reloads_total` | counter | `result` | recargas (`success` ou `failure`) |

`/metrics` e `/health` aparecem em `http_requests_total` (são requisições HTTP), mas nunca em
`predictions_total`. **Nenhum rótulo contém texto de laudo** (só tamanho, classe, versão e nomes de
rota/backend), e a cardinalidade é limitada por construção.

### Dashboard "Triagem de laudos — API" (`uid: triage-api`, 14 painéis em 3 linhas)

| Linha | Painel | O que mostra |
|---|---|---|
| Tráfego e saúde | API no ar | `up` do alvo `triage-api` |
| | Alertas disparando | contagem de alertas em disparo (detalhes no Prometheus, `/alerts`) |
| | Requisições por segundo, por rota | `rate(http_requests_total)` por `route` |
| | Taxa de erro (%) | duas séries, 5xx e 4xx sobre o total, com linhas em 1% e 5% |
| | Requisições em andamento | `http_requests_in_flight` |
| Latência | Latência HTTP do /predict (p50, p95, p99) | em ms, **linha do SLO em 50 ms** |
| | Latência só do modelo, por backend | p50 e p95 de `model_inference_duration_seconds` |
| | Distribuição da latência do /predict | mapa de calor dos buckets |
| Modelo | % de laudos urgentes | faixa esperada 3% a 30% (treino ~9%) |
| | Classes previstas (laudos/s, empilhado) | `predictions_total` por classe |
| | Modelo em produção | tabela com os rótulos de `model_info` (muda ao vivo na promoção) |
| | Confiança da predição, por classe | mediana e média |
| | Tamanho do laudo recebido (p50 e p95) | `request_text_length_chars` |
| | Recargas do modelo | `model_reloads_total` por resultado |

### Alertas (`monitoring/prometheus/alerts.yml`)

Avaliados a cada 5 s e visíveis em <http://localhost:9090/alerts> (sem Alertmanager: fora do escopo do lab).

| Alerta | Condição | `for` | Severidade |
|---|---|---|---|
| `ApiDown` | `up{job="triage-api"} == 0` | 1 min | critical |
| `HighLatencyP95` | p95 de `/predict` acima de 50 ms (o SLO) | 2 min | warning |
| `ServerErrorRate` | respostas 5xx acima de 1% do total | 2 min | critical |
| `ClientErrorRate` | respostas 4xx acima de 5% do total | 5 min | warning |
| `UrgentRateShift` | fração de `urgente` em 15 min fora de 3% a 30% (mín. 100 laudos) | 10 min | info |

Escolhas: os erros são separados em **5xx** (falha do servidor, limiar de 1%, crítico) e **4xx**
(por exemplo 422 de validação, limiar de 5%, aviso): um pouco de 4xx é normal e o gerador de carga
envia 2% de requisições inválidas de propósito, então a demo não dispara alerta; um salto grande
de 4xx indica cliente quebrado ou mudança de contrato. O `UrgentRateShift` é um
sinal de **mudança na distribuição de saída** (a prevalência de urgentes no treino é ~9%), e não
prova, por si só, que o modelo piorou.

### Validação

`promtool check config` e `promtool check rules` rodam no job `monitoring-check` do CI, na mesma tag
do Prometheus do compose; os testes de `tests/unit/test_monitoring.py` conferem o dashboard (uid,
painéis, limiar do SLO, PromQL só com métricas existentes) e os alertas.

## Arquitetura em nuvem

A triagem tem valor quando o laudo é emitido, então a inferência é **síncrona e em tempo real**,
e o retreino é **em batch**. A proposta (apenas documentada) é a AWS `sa-east-1`, por causa da LGPD:
API em ECS Fargate atrás de ALB interno, imagens no ECR, modelos versionados e criptografados no
S3, retreino no MWAA (Airflow gerenciado), métricas no Managed Prometheus/Grafana e logs sem
conteúdo clínico no CloudWatch. O diagrama, as alternativas descartadas (Lambda, SageMaker, EKS,
batch puro, Cloud Run, Container Apps), a estimativa de custo e a seção de segurança/LGPD estão na
[ADR 0001](docs/adr/0001-arquitetura-nuvem-aws.md).
