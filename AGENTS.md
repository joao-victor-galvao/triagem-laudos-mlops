# AGENTS.md — Guia de contribuição para agentes de IA e pessoas

> Este arquivo é a fonte única de verdade sobre convenções do projeto.
> É lido por Codex, Claude Code, Cursor, Copilot e afins. `CLAUDE.md` apenas aponta para cá.
> Se você mudar uma convenção, mude **aqui**.

---

## 1. O que é este projeto

**API de triagem de laudos de raio-X de tórax**, que classifica cada laudo em `normal`, `atenção`
ou `urgente`, servida por FastAPI e cercada de um ciclo MLOps completo: CI/CD, retreino
orquestrado (Airflow), monitoramento (Prometheus/Grafana) e otimização de latência (ONNX).

Stack: Python 3.12, TF-IDF + scikit-learn, FastAPI, ONNX Runtime, Airflow, Prometheus e Grafana.

**Importante para quem contribui:** este é um trabalho acadêmico avaliado (Tech Challenge Fase 3;
pós-graduação em MLOps / FIAP, entrega individual). Ele é julgado por critérios explícitos:

| Critério | Peso |
|---|---|
| Modelagem e Otimização | 20% |
| Monitoramento | 20% |
| CI/CD | 15% |
| Airflow | 15% |
| README | 15% |
| Vídeo STAR | 15% |

Ou seja: **clareza e justificativa das decisões valem tanto quanto o código funcionar.** Prefira uma
solução simples e bem explicada a uma solução esperta e opaca.

---

## 2. Regras de ouro

1. **Documentação em português, código em inglês.**
   Docstrings, comentários, README e docs em **PT-BR com acentuação correta** (arquivos em UTF-8).
   Nomes de módulos, funções, variáveis e parâmetros em **inglês**.
2. **Nada de *magic numbers* ou *magic strings*.** Constantes compartilhadas e caminhos vivem em
   `src/triage/config.py` e são importados de lá.
3. **Reprodutibilidade é requisito.** Aleatoriedade usa `config.DEFAULT_SEED` (42). Dependências
   ficam travadas no `poetry.lock`.
4. **Testes rodam offline e em segundos.** Nenhum teste baixa dados, acessa rede ou treina modelo
   pesado; use dados sintéticos pequenos em memória.
5. **`ruff check .`, `ruff format --check .`, `mypy src` e `pytest` precisam passar** antes de
   considerar uma tarefa concluída (cobertura mínima de 85%).
6. **Nunca ajuste nada olhando o conjunto de avaliação fixo** (hiperparâmetros, threshold, regras,
   escolha de modelo). Decisões usam apenas validação cruzada no treino; o conjunto de avaliação
   só mede o resultado final.
7. **Dados não são versionados.** O dataset tem licença CC BY-NC-ND: `data/` fica fora do git e é
   baixado por script. Também nunca versione `.env`, chaves ou `models/registry/`.
   O modelo campeão (`models/champion*`) é a exceção e é versionado.
8. **Não desative regra de lint para "fazer passar"** sem comentário justificando.

---

## 3. Tudo roda via Docker

Não há Python no host. Todo comando de desenvolvimento usa o serviço `dev` do compose
(bind mount do repositório em `/app`):

| Tarefa | Comando |
|---|---|
| Construir a imagem | `docker compose --profile dev build dev` |
| Testes (com cobertura) | `docker compose run --rm dev pytest` |
| Lint | `docker compose run --rm dev ruff check .` |
| Formatar | `docker compose run --rm dev ruff format .` |
| Checar formatação | `docker compose run --rm dev ruff format --check .` |
| Tipos | `docker compose run --rm dev mypy src` |
| Validar o lock | `docker compose run --rm dev poetry check --lock` |
| Atualizar o lock | `docker compose run --rm dev poetry lock` |
| Shell interativo | `docker compose run --rm dev bash` |

O caminho do projeto no Windows tem **espaços**: sempre entre aspas. Em Git Bash, prefixe
comandos `docker run -v` com `MSYS_NO_PATHCONV=1`.

---

## 4. Estrutura do repositório

```
triagem-laudos-mlops/
├── src/triage/
│   ├── config.py
│   ├── data/        ingest · validate · labeling · preprocess · split · noise
│   ├── models/      baseline_rules · train · evaluate · gate · export_onnx · registry
│   ├── inference/   predictor (Protocol) · sklearn_predictor · onnx_predictor
│   ├── analysis/    avaliação crítica do dataset (curva de aprendizado, concordância MeSH x LLM, revisão manual)
│   ├── orchestration/ steps (passos do pipeline, usados pelo CLI e pela DAG) · reporting
│   ├── api/         main · schemas · metrics · routes/
│   └── benchmark/   latency · timing · compare · compare_report · prepare_models · load
├── dags/            DAG do Airflow (retreino com quality gate)
├── docker/          app.Dockerfile (estágios base, dev, api) · airflow.Dockerfile
├── monitoring/      prometheus/ (config e alertas) · grafana/ (provisionamento e dashboards)
├── scripts/         load_test · download_data
├── tests/           unit/ · api/ · dag/ (só com Airflow instalado) · onnx_parity/ · fixtures/
├── models/          modelo campeão versionado
├── reports/         métricas, latência, curvas, figuras
├── docs/            adr/ · avaliacao_dataset.md · roteiro_video.md · imagens/
├── docker-compose.yml   (perfis: padrão = api+prometheus+grafana; airflow; dev)
└── .github/            workflows/ (ci · pr-title · release) · dependabot.yml
```

Pastas ainda vazias existem só com `.gitkeep` e serão preenchidas nas etapas seguintes.

---

## 5. Fluxo de trabalho

- **Uma branch e um PR por etapa** (`chore/fundacao`, `feat/etapa-1-api`, ...). O merge exige CI verde.
- **Commits semânticos em PT-BR**, pequenos e coesos: `feat(api): ...`, `fix(data): ...`,
  `test: ...`, `build(docker): ...`, `ci: ...`, `docs: ...`, `chore: ...`.
- Todo commit feito com ajuda de IA termina com a linha `Co-Authored-By` do agente.
- Pre-commit é opcional (os hooks locais rodam no container `dev`); o CI é quem garante a qualidade.
- Decisões de arquitetura relevantes viram ADR em `docs/adr/`.

---

## 6. API e benchmark de latência

| Tarefa | Comando |
|---|---|
| Subir a API (1 CPU / 1 GB, porta 8000) | `docker compose up -d --build api` |
| Documentação interativa | <http://localhost:8000/docs> |
| Benchmark HTTP | `docker compose --profile bench run --rm bench python -m triage.benchmark.latency --mode http --url http://api:8000 --label <nome>` |
| Benchmark in-process | `docker compose --profile bench run --rm bench python -m triage.benchmark.latency --mode inprocess --label <nome>` |
| Derrubar tudo | `docker compose down` |
| API com o backend anterior (comparação) | `MODEL_BACKEND=sklearn docker compose up -d --force-recreate api` |

- **O backend padrão é `onnx`** (`MODEL_BACKEND`, compose e imagem). Se `model.onnx` não existir no
  campeão, a API cai para `sklearn` com um aviso no log (`/model` mostra o backend efetivo).
- Entrypoint: `triage.api.main:app` (`create_app(settings)` em `triage/api/app.py`).
- `ADMIN_TOKEN` (no `.env`) habilita `POST /admin/reload`; sem ele o endpoint responde 403.
- O benchmark grava `reports/latency/<label>.{json,md}`; `--label` é obrigatório. Meta: p95 < 50 ms
  por laudo via HTTP (lote 1).
- Logs da API nunca contêm texto de laudo (há teste que garante isso): preserve essa propriedade.

---

## 7. Retreino orquestrado (Airflow)

| Tarefa | Comando |
|---|---|
| Subir API + Airflow (UI em <http://localhost:8080>, usuário `admin`) | `docker compose --profile airflow up -d --build` |
| Listar DAGs / erros de import | `docker compose --profile airflow exec airflow-scheduler airflow dags list` · `... airflow dags list-import-errors` |
| Disparar uma onda | `docker compose --profile airflow exec airflow-scheduler airflow dags trigger triage_training --conf '{"wave": 2, "label_noise": 0.0}'` |
| Ver as execuções | `docker compose --profile airflow exec airflow-scheduler airflow dags list-runs triage_training` |
| Testes da DAG (imagem efêmera, fora da suíte principal) | ver o job `dag-check` em `.github/workflows/ci.yml` (`pytest tests/dag --confcutdir=tests/dag --no-cov` com o Airflow instalado) |
| Derrubar | `docker compose --profile airflow down` (`-v` apaga também o banco do Airflow) |

- A imagem do Airflow (`docker/airflow.Dockerfile`) isola as dependências: o Airflow fica no ambiente
  dele e as tarefas rodam em `/opt/triage-venv` via `@task.external_python`. O repositório entra por
  bind mount em `/opt/airflow/project`; **não** copie código para a imagem.
- A DAG (`dags/triage_training.py`) só chama funções de `src/triage/orchestration/steps.py`. Regra de
  negócio nova entra em `src/` (testável), nunca na DAG. A versão do Airflow tem fonte única: o `ARG
  AIRFLOW_VERSION` do Dockerfile (o job `dag-check` lê dali).
- `ADMIN_TOKEN` precisa estar no `.env` para a tarefa `reload_api` funcionar; `AIRFLOW_ADMIN_PASSWORD`
  define a senha da UI.
- **O campeão versionado em `models/champion/` é sempre o da onda 1** (ponto de partida da demo; decisão D1 do planejamento).
  Depois de qualquer execução da DAG ou de `--promote`, restaure com
  `git checkout -- models/champion` antes de commitar. `models/registry/` nunca é versionado; as
  evidências da demo (`reports/gate/`, `reports/training/`, `reports/airflow_demo.md`) são.

---

## 8. Monitoramento (Prometheus e Grafana)

| Tarefa | Comando |
|---|---|
| Subir API + Prometheus + Grafana | `docker compose up -d --build` |
| Prometheus (alertas em `/alerts`) | <http://localhost:9090> |
| Grafana (anônimo somente leitura; `admin` + `GRAFANA_ADMIN_PASSWORD` para editar) | <http://localhost:3000> |
| Métricas cruas da API | <http://localhost:8000/metrics> |
| Gerar carga (3 min a 20 req/s) | `scripts/load_test.sh` ou `docker compose --profile bench run --rm bench python -m triage.benchmark.load --url http://api:8000 --duration 180` |
| Validar config e regras do Prometheus | `docker run --rm --entrypoint promtool -v "$PWD/monitoring/prometheus:/etc/prometheus:ro" prom/prometheus:v3.5.0 check config /etc/prometheus/prometheus.yml` (e `check rules /etc/prometheus/alerts.yml`; no Git Bash, prefixe com `MSYS_NO_PATHCONV=1`) |
| Validar workflows | `docker run --rm -v "$PWD:/repo" -w /repo rhysd/actionlint:1.7.7` |

- Métricas ficam em `src/triage/api/metrics.py` (`ApiMetrics`, um `CollectorRegistry` **por aplicação**,
  para testes isolados). A medição HTTP vive no middleware ASGI (`middleware.py`); a das predições, em
  `routes.py`. O nome e os rótulos de cada métrica estão no README (seção Monitoramento).
- **Regra de cardinalidade e privacidade:** rótulos só recebem valores de conjunto pequeno e fixo
  (classe, backend, endpoint, versão, template de rota). `route` é sempre o **template** da rota
  (`/predict`), nunca o caminho cru; rota sem casamento vira `unmatched`; método fora da lista padrão vira
  `OTHER`. **Nunca** coloque texto de laudo, `request_id` ou qualquer valor livre em rótulo. Há teste que
  garante que o corpo de `/metrics` não contém texto de laudo.
- Painel e alerta novos entram **com teste** (`tests/unit/test_monitoring.py` exige PromQL só com métricas
  que existem). O dashboard é JSON provisionado (`monitoring/grafana/dashboards/triage-api.json`,
  `uid: triage-api`); edite o arquivo, não a UI (o provisionamento não aceita alterações pela UI).
- Imagens do Prometheus e do Grafana têm **tag fixa** no compose; o CI valida a config com a mesma tag do
  compose. Ao trocar a versão, mude só o `docker-compose.yml`.

---

## 9. Otimização de latência (ONNX)

| Tarefa | Comando |
|---|---|
| Exportar o ONNX do campeão e medir a paridade (holdout inteiro) | `docker compose run --rm dev python -m triage.pipeline export-onnx` (`--version <id>` para uma versão do registro) |
| Testes de paridade (4 tipos de modelo, dados sintéticos; é o job `onnx-parity` do CI) | `docker compose run --rm dev pytest tests/onnx_parity --no-cov` |
| Preparar os modelos do benchmark (`models/bench/`, ignorado pelo git) | `docker compose run --rm dev python -m triage.benchmark.prepare_models` |
| Benchmark in-process (modelo x backend x lote) | `docker compose --profile bench run --rm --no-deps bench python -m triage.benchmark.compare inprocess` |
| Benchmark HTTP do campeão, um backend por vez | `MODEL_BACKEND=<sklearn\|onnx> docker compose up -d --force-recreate api` e depois `docker compose --profile bench run --rm bench python -m triage.benchmark.latency --mode http --url http://api:8000 --backend <backend> --label http_champion_<backend>` |
| Gerar `reports/latency/comparison.{json,md,png}` | `docker compose --profile bench run --rm --no-deps bench python -m triage.benchmark.compare report [--container-mb sklearn=<MB> onnx=<MB>]` |

- **Paridade ONNX é requisito para promover.** `steps.export_onnx` (tarefa `export_onnx_and_check_parity`
  da DAG; o CLI `train` também chama) exporta a versão e grava o bloco `parity` no `metadata.json`; o
  quality gate recusa versão sem ONNX válido ou fora do critério (concordância de classe >= 99,5% após o
  limiar **e** diferença máxima de probabilidade < 1e-4). Vale também para a primeira versão.
- O pipeline sklearn é convertido inteiro (TF-IDF + classificador), mas a limpeza (`clean_text`) e a regra
  de decisão (`decide`) ficam **fora** do grafo e são as mesmas nos dois backends. Por isso o TF-IDF do
  treino precisa continuar com o `token_pattern` padrão, sem `tokenizer`/`preprocessor`/stop words
  (`export_to_onnx` recusa o resto, e há teste). O texto de entrada do grafo é ASCII-only no tokenizador.
- `skl2onnx` e `onnx` ficam só no grupo `pipeline`: **a imagem `api` não pode ganhar `skl2onnx`, `onnx`
  nem `pandas`** (só `onnxruntime`). Confira o tamanho da imagem ao mexer nas dependências.
- A quantização int8 dinâmica é experimental e só atua onde há `MatMul` (hoje, só o Complement NB); nos
  modelos lineares e nas árvores ela não tem efeito e não é usada em produção.
- `models/champion/` continua sendo o da onda 1, agora com `model.onnx` e o bloco `parity`; depois de
  qualquer execução da DAG, `git checkout -- models/champion` (confira que o `model.onnx` é o da onda 1).

---

## 9. Avaliação crítica do dataset

| Tarefa | Comando |
|---|---|
| Baixar os rótulos do segundo rotulador (LLM, MIT; opcional) | `docker compose run --rm dev python -m triage.analysis download-llm-labels` |
| Todas as análises automáticas (~10 min) | `docker compose run --rm dev python -m triage.analysis all` |
| Uma análise (`learning-curve`, `urgent-ci`, `agreement`, `severity`, `baseline-gain`, `grouped-vs-naive`, `coverage`) | `docker compose run --rm dev python -m triage.analysis <nome>` |
| Revisão manual: ler os casos sorteados (texto só na tela) | `docker compose run --rm dev python -m triage.analysis review-sample` |
| Revisão manual: montar o CSV e resumir | `... review-assemble --verdicts <csv report_id,verdict,reason_code>` e `... review-summary` |

- As análises são **descritivas**: medem consequências de decisões já tomadas. **Nunca** troque campeão,
  limiar ou regra por causa delas (regra de ouro 6). Resultados em `reports/dataset/` (JSON, PNG, CSV);
  a leitura crítica está em `docs/avaliacao_dataset.md`.
- **Licença CC BY-NC-ND:** nada de texto de laudo em arquivo versionado. `reports/dataset/manual_review.csv`
  só pode ter as colunas de `config.REVIEW_COLUMNS` (IDs, rótulos, termos MeSH, veredito e código de
  motivo de vocabulário fechado); há teste que garante isso.
- Os critérios de "incipiente" (`LEARNING_CURVE_STRONG_GAIN`, `URGENT_CI_MAX_HALF_WIDTH`,
  `LABEL_NOISE_MAX_RATE`, `BASELINE_MIN_GAIN`) ficam em `config.py`; não os mexa depois de ver o resultado.
