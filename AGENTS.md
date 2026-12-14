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
│   ├── orchestration/ steps (passos do pipeline, usados pelo CLI e pela DAG) · reporting
│   ├── api/         main · schemas · metrics · routes/
│   └── benchmark/   latency
├── dags/            DAG do Airflow (retreino com quality gate)
├── docker/          app.Dockerfile (estágios base, dev, api) · airflow.Dockerfile
├── monitoring/      prometheus/ (config e alertas) · grafana/ (provisionamento e dashboards)
├── scripts/         load_test · download_data
├── tests/           unit/ · api/ · dag/ (só com Airflow instalado) · onnx/ · fixtures/
├── models/          modelo campeão versionado
├── reports/         métricas, latência, curvas, figuras
├── docs/            adr/ · arquitetura · avaliação do dataset · roteiro do vídeo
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
- **O campeão versionado em `models/champion/` é sempre o da onda 1** (ponto de partida da demo; PLANO D1).
  Depois de qualquer execução da DAG ou de `--promote`, restaure com
  `git checkout -- models/champion` antes de commitar. `models/registry/` nunca é versionado; as
  evidências da demo (`reports/gate/`, `reports/training/`, `reports/airflow_demo.md`) são.
