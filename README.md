# Triagem de laudos com MLOps

[![CI](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/ci.yml)
[![Release](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/release.yml/badge.svg)](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/release.yml)
[![Licença do código: MIT](https://img.shields.io/badge/c%C3%B3digo-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)

API que classifica laudos de raio-X de tórax em **normal / atenção / urgente** para que os casos
urgentes cheguem primeiro ao radiologista, cercada de um ciclo MLOps completo: CI/CD, retreino
orquestrado (Airflow) com quality gate, monitoramento (Prometheus e Grafana) e otimização de latência
(ONNX). Tech Challenge Fase 3, pós-graduação em Machine Learning Engineering (FIAP), trabalho individual.

## Resumo em 5 linhas

1. **Problema:** um urgente classificado como normal custa muito mais que um falso alarme; o modelo é
   **apoio à decisão** (reordena a fila), não substitui o laudo nem o médico.
2. **Solução:** TF-IDF + regressão logística (campeão entre 4 candidatos e um baseline de regras),
   rótulos derivados do MeSH com regra de gravidade, servido por FastAPI com ONNX Runtime.
3. **Qualidade:** F2 da classe urgente de **72,7%** (IC 95% de 64,6% a 79,2%) e recall urgente de
   **86,6%** (77,3% a 93,7%) no holdout de 746 laudos, **+13,7 p.p.** de F2 sobre o baseline de regras;
   nenhum urgente do holdout previsto como normal.
4. **Latência:** p95 de **2,31 ms** via HTTP (meta: 50 ms) em 1 vCPU / 1 GB; ONNX é **6,4x** mais rápido que
   o scikit-learn no modelo puro (p50) e 1,38x no serviço.
5. **Honestidade:** o dataset é incipiente para afirmações clínicas (67 urgentes no holdout, rótulo
   derivado, um exame, uma instituição); a [avaliação crítica](docs/avaliacao_dataset.md) mostra onde e
   com quais números.

## Sumário

- [Problema e contexto](#problema-e-contexto)
- [Arquitetura](#arquitetura)
- [Decisão de arquitetura em nuvem: tempo real ou batch](#decisão-de-arquitetura-em-nuvem-tempo-real-ou-batch)
- [Como rodar](#como-rodar)
- [Dados e rotulagem](#dados-e-rotulagem)
- [Modelo e avaliação](#modelo-e-avaliação)
- [API de inferência](#api-de-inferência)
- [Latência de base](#latência-de-base) e [Otimização de latência (ONNX)](#otimização-de-latência-onnx)
- [CI/CD](#cicd)
- [Retreino orquestrado (Airflow)](#retreino-orquestrado-airflow)
- [Monitoramento](#monitoramento)
- [Adequação do dataset e limitações](#adequação-do-dataset-e-limitações)
- [LGPD e uso responsável](#lgpd-e-uso-responsável)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Referências e licenças](#referências-e-licenças)

## Problema e contexto

Um hospital quer triar laudos de exames por urgência para que os casos urgentes cheguem primeiro ao
médico. A triagem tem valor **no momento em que o laudo é emitido**: um derrame pleural volumoso que
espera na fila por horas é o custo que o sistema quer evitar. Por isso a métrica principal é o **F2 da
classe urgente** (o recall pesa 2x a precisão), escolhida por critério clínico, e o erro mais grave
(urgente previsto como normal) é reportado à parte.

O foco do trabalho é a **engenharia**: o modelo é simples e bem medido, e o esforço vai para o ciclo de
vida (CI/CD, retreino com portão de qualidade, monitoramento e prova de latência). Os laudos usados são
os de raio-X de tórax da Indiana University (inglês, públicos e anonimizados): ver
[Dados e rotulagem](#dados-e-rotulagem).

## Arquitetura

Ambiente local (Docker Compose), o que roda nos cenários da seção [Como rodar](#como-rodar):

```mermaid
flowchart LR
    CLI[Cliente ou gerador de carga] -- "POST /predict" --> API["API FastAPI<br/>ONNX Runtime"]
    CH[("models/champion<br/>versionado no git")] --> API
    API -- "/metrics" --> PROM[Prometheus] --> GRAF[Grafana]
    subgraph Retreino ["Retreino em batch (profile airflow)"]
        DAG["Airflow: DAG triage_training<br/>ingest, validate, split, train, evaluate,<br/>ONNX + paridade, quality gate"]
    end
    DATA[("data/ (Kaggle, fora do git)")] --> DAG
    DAG -- "grava candidata" --> REG[("models/registry")]
    DAG -- "gate aprova: promove" --> CH
    DAG -- "POST /admin/reload" --> API
```

Em nuvem (proposta documentada, **não implantada**; detalhes, alternativas, custo e segurança na
[ADR 0001](docs/adr/0001-arquitetura-nuvem-aws.md)):

```mermaid
flowchart LR
    subgraph Hospital
        SIS[Sistema do hospital / RIS]
    end
    subgraph AWS["AWS sa-east-1 (VPC privada)"]
        ALB[ALB interno]
        subgraph ECS["ECS Fargate (2+ tarefas)"]
            API2["API FastAPI<br/>modelo em memória"]
        end
        S3[("S3 versionado + KMS<br/>models/champion")]
        MWAA["MWAA<br/>DAG de retreino"]
        AMP[Managed Prometheus]
        AMG[Managed Grafana]
        CW[CloudWatch Logs]
        SM[Secrets Manager]
        ECR[ECR]
    end
    GH[GitHub Actions]
    SIS -- "VPN / PrivateLink<br/>POST /predict" --> ALB --> API2
    S3 -- "carrega o campeão" --> API2
    MWAA -- "treina, valida e promove" --> S3
    MWAA -- "POST /admin/reload" --> ALB
    API2 -- "/metrics" --> AMP --> AMG
    API2 -- "logs sem texto de laudo" --> CW
    SM -- "ADMIN_TOKEN" --> API2
    GH -- "build e push" --> ECR -- "deploy blue/green" --> ECS
```

## Decisão de arquitetura em nuvem: tempo real ou batch

**Decisão: inferência síncrona em tempo real; retreino em batch.**

| Etapa | Padrão | Por quê |
|---|---|---|
| Classificar um laudo | **Tempo real** (HTTP, `POST /predict`, p95 de poucos ms) | O valor da triagem está em sinalizar o urgente quando o laudo é assinado. Inferência em lote noturno devolveria a classe horas depois, quando a fila já andou: o caso de uso se perderia. O payload é um texto de poucos KB e o modelo cabe em memória (~0,2 MB), então tempo real é barato. |
| Retreinar o modelo | **Batch** (semanal ou por gatilho) | Retreino é pesado, tolera atraso e precisa de portão de qualidade antes de promover; a mesma DAG do Airflow roda localmente e no MWAA. |
| Absorver rajadas | Evolução futura: fila (SQS) + consumidores | Só se houver picos que a API síncrona não suporte; hoje não é necessário. |

- **Onde:** AWS `sa-east-1` (dados de saúde de brasileiros, LGPD): API em ECS Fargate atrás de ALB
  interno, modelos versionados e criptografados no S3, retreino no MWAA, métricas no Managed
  Prometheus/Grafana, logs sem conteúdo clínico no CloudWatch.
- **Custo (ordem de grandeza, USD/mês, não é cotação):** ~450 a 750, dominado pelo MWAA (350 a 500) e pelo
  ALB. Para um retreino semanal, uma tarefa ECS agendada seria bem mais barata ao custo de perder a UI do
  Airflow; o MWAA foi mantido para reaproveitar a DAG.
- **Alternativas descartadas:** Lambda (cold start e pacote pesado deixam o p99 instável), SageMaker
  Endpoint (custo mínimo e acoplamento desproporcionais a um modelo de ~0,2 MB), EKS (operar Kubernetes
  para um único serviço sem estado), batch puro (perde o valor da triagem), Cloud Run e Container Apps
  (equivalentes tecnicamente; a AWS ganha pela região em São Paulo e pelo par MWAA + Managed
  Prometheus/Grafana).
- **Completo** (diagrama, serviços, escalabilidade, custo, segurança e LGPD):
  [ADR 0001](docs/adr/0001-arquitetura-nuvem-aws.md).

## Como rodar

**Pré-requisitos:** Docker com Compose v2 e Git. Não é preciso ter Python: tudo roda em contêineres.
O caminho do projeto pode ter espaços (use aspas no shell). Portas usadas: 8000 (API), 9090 (Prometheus),
3000 (Grafana) e 8080 (Airflow).

```bash
git clone https://github.com/joao-victor-galvao/triagem-laudos-mlops.git
cd triagem-laudos-mlops
cp .env.example .env        # defina ADMIN_TOKEN (e, nos cenários 3, AIRFLOW_ADMIN_PASSWORD e KAGGLE_DIR)
```

### Cenário 1: só a API, com o campeão versionado (sem baixar dados, sem Kaggle)

O modelo campeão está no repositório (`models/champion/`), então a API sobe sem nenhum dado.
**Tempo:** a primeira construção da imagem leva alguns minutos (imagem final de ~560 MB); a API fica pronta
em ~20 s.

```bash
docker compose up -d --build api
curl -s http://localhost:8000/ready
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "Frontal and lateral views of the chest. There is a moderate right pleural effusion with adjacent basilar consolidation."}'
```

Resposta esperada: `"label":"urgente"` com as probabilidades das três classes e `"backend":"onnx"`.
Documentação interativa em <http://localhost:8000/docs>. Para encerrar: `docker compose down`.

### Cenário 2: stack de monitoramento com carga

**Tempo:** ~1 min para subir; a carga padrão dura 3 min.

```bash
docker compose up -d --build            # API + Prometheus + Grafana
scripts/load_test.sh                    # 3 min a 20 req/s (sem dados locais, usa laudos sintéticos)
```

Abra o Grafana em <http://localhost:3000> (o dashboard `triage-api` já abre, com 14 painéis, sem login) e
o Prometheus em <http://localhost:9090> (alertas em `/alerts`). Detalhes na seção
[Monitoramento](#monitoramento).

### Cenário 3: retreino com Airflow e dados do Kaggle

Precisa dos laudos da Indiana University (**fora do git**, licença CC BY-NC-ND): coloque
`indiana_reports.csv` (ou `.csv.zip`) em `data/raw/`, ou configure a credencial do Kaggle e deixe a
ingestão baixar (`KAGGLE_DIR` no `.env` aponta para a pasta que contém a credencial; ela é montada somente
leitura). **Tempo:** a primeira construção da imagem do Airflow (~4,5 GB) leva alguns minutos; cada
execução da DAG leva alguns minutos (a floresta aleatória é a etapa mais lenta).

```bash
docker compose --profile airflow up -d --build         # API + Postgres + Airflow (UI em http://localhost:8080)
docker compose --profile airflow exec airflow-scheduler \
  airflow dags trigger triage_training --conf '{"wave": 2, "label_noise": 0.0}'
docker compose --profile airflow exec airflow-scheduler airflow dags list-runs triage_training
curl -s http://localhost:8000/model                    # a versão muda se o gate promover
git checkout -- models/champion                        # restaura o campeão da onda 1 (versionado)
docker compose --profile airflow down
```

Usuário da UI: `admin`; senha: `AIRFLOW_ADMIN_PASSWORD` do `.env`. A seção
[Retreino orquestrado (Airflow)](#retreino-orquestrado-airflow) explica as ondas, o gate e a demonstração.

### Treinar sem Airflow, testes e análises

```bash
docker compose --profile dev build dev
docker compose run --rm dev python -m triage.pipeline train --wave 1     # baixa/lê os dados, treina e avalia
docker compose run --rm dev pytest                                         # testes offline, cobertura >= 85%
docker compose run --rm dev ruff check . && docker compose run --rm dev mypy src
docker compose run --rm dev python -m triage.analysis all                  # avaliação do dataset (~10 min)
```

## Dados e rotulagem

- **Fonte:** laudos de raio-X de tórax da **Indiana University (OpenI)**, espelho do Kaggle
  `raddar/chest-xrays-indiana-university`, arquivo `indiana_reports.csv` (só o texto; as imagens não são
  usadas). Licença **CC BY-NC-ND 4.0**: uso acadêmico e não comercial; **os dados não são versionados**
  (`data/` fica no `.gitignore`).
- **Texto de entrada:** `findings` + `impression`, limpos por uma função única, igual no treino e na
  inferência (remove os tokens `XXXX` da anonimização, normaliza espaços e põe em minúsculas). `MeSH`,
  `Problems`, `indication` e `comparison` **nunca entram nas features**.
- **Rótulo** (módulo `labeling.py`, testado), derivado do campo `MeSH` com a prioridade urgente > atenção > normal:

| Classe | Regra |
|---|---|
| **Urgente** | algum item com termo em {Pleural Effusion, Airspace Disease, Pulmonary Edema, Pulmonary Congestion, Pneumonia, Consolidation, Pneumothorax, Infiltrate, Mass, Heart Failure, Fractures Bone} **e sem** qualificador leve {borderline, mild, minimal, small, healed, chronic, old} (a **regra de gravidade**) |
| **Normal** | `MeSH = normal` |
| **Atenção** | todo o resto, incluindo achados urgentes com qualificador leve |
| **Descartado** | só `No Indexing` ou `Technical Quality of Image Unsatisfactory` |

- **Números:** 3.851 laudos brutos, **3.728 rotulados**: atenção 2.042 (54,8%), normal 1.355 (36,3%),
  urgente 331 (8,9%). Textos únicos: 3.025 (os duplicados são quase todos normais padronizados).
- **Anti-vazamento:** o split usa `StratifiedGroupKFold` com **grupo = hash do texto normalizado**, então
  textos iguais nunca ficam em lados diferentes. **Holdout fixo** de 20% (746 laudos, 67 urgentes), separado
  uma vez e fora de todas as ondas; o treino (2.982 laudos, 264 urgentes) é liberado em **ondas
  cumulativas** de 50%, 75% e 100% para simular a chegada de dados. Hiperparâmetros e limiar saem só da
  validação cruzada (5 folds agrupados) do treino; o holdout só mede o resultado final.
- **Segundo rotulador (auditoria):** rótulos CheXpert-14 gerados por um LLM sobre os mesmos laudos (Kaggle
  `nafizsadmanpreetom/iu-xray-14gpt5`, MIT) medem o ruído do rótulo MeSH: concordância de 71,8% e kappa de
  0,52. Ver [Adequação do dataset e limitações](#adequação-do-dataset-e-limitações).

## Modelo e avaliação

**Candidatos** (todos com TF-IDF de palavras, n-gramas 1 a 2, `sublinear_tf`): regressão logística
(`class_weight="balanced"`), LinearSVC calibrado, Complement Naive Bayes e floresta aleatória (300 árvores),
mais um **baseline de regras** por palavra-chave com tratamento simples de negação (a régua a ser superada).
Hiperparâmetros por grade e **limiar de P(urgente)** ajustados por F2 urgente na CV agrupada do treino; o
campeão é o de maior F2 médio, com empate (< 0,5 p.p.) indo para o mais simples. Métricas na CV da onda 1
(1.493 laudos de treino, que é o campeão versionado):

| Candidato | F2 urgente (CV, média ± dp) | Recall urgente | Precisão urgente | F1 macro | Limiar |
|---|---|---:|---:|---:|---:|
| **Regressão logística (campeão, C = 0,3)** | **0,728 ± 0,052** | 0,856 | 0,454 | 0,728 | 0,40 |
| LinearSVC calibrado | 0,712 ± 0,038 | 0,848 | 0,432 | 0,748 | 0,15 |
| Random forest | 0,704 ± 0,032 | 0,826 | 0,441 | 0,710 | 0,25 |
| Complement NB | 0,585 ± 0,045 | 0,765 | 0,300 | 0,645 | 0,20 |
| Baseline de regras | 0,573 ± 0,028 | 0,985 | 0,214 | 0,575 | n/d |

**Holdout** (746 laudos, uma única avaliação, IC 95% por bootstrap de 1.000 reamostragens):

| Métrica | Campeão (logreg) | Baseline de regras |
|---|---|---|
| F2 urgente | **72,7%** (64,6% a 79,2%) | 59,0% (51,2% a 65,2%) |
| Recall urgente | **86,6%** (77,3% a 93,7%) | 97,0% (92,2% a 100%) |
| Precisão urgente | 44,3% | 23,0% |
| F1 macro / acurácia | 70,3% / 73,6% | 59,1% / 62,1% |
| Urgente previsto como normal | **0,0%** | 0,0% |

Matriz de confusão do campeão (linhas = real, colunas = previsto; ordem normal, atenção, urgente):

| | normal | atenção | urgente |
|---|---:|---:|---:|
| **normal** | 203 | 68 | 0 |
| **atenção** | 47 | 288 | 73 |
| **urgente** | 0 | 9 | 58 |

Leitura honesta: o ML ganha **13,7 p.p.** de F2 do baseline, mas o baseline tem recall maior (97,0%) com
precisão bem menor; o ML troca ~10 p.p. de recall por quase o dobro de precisão. A confusão do modelo está
sobretudo na classe atenção, heterogênea por natureza (73 atenções previstas como urgente). Com 67
urgentes no holdout, o IC do F2 tem meia largura de ~7 p.p.: diferenças de poucos pontos entre
candidatos ou ondas **não** são estatisticamente distinguíveis (a demonstração do gate valida o
mecanismo, não um ganho). Detalhes em `reports/training/` e na
[avaliação do dataset](docs/avaliacao_dataset.md).

## API de inferência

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

## Adequação do dataset e limitações

Uma [avaliação crítica](docs/avaliacao_dataset.md) mede, com números e critérios fixados antes do treino, se
este dataset serviu. Resumo do veredito: **serviu para demonstrar o ciclo MLOps e treinar um classificador
que supera o baseline com folga; é incipiente para qualquer afirmação clínica.**

- **Os dados bastam?** Sim para este modelo: de 75% para 100% do treino o F2 urgente ganha só 1,2 p.p. na
  CV (critério de "ainda subindo": 3 p.p.); a curva está em platô.
- **O urgente é confiável?** Por pouco: o IC 95% do recall tem meia largura de 8,2 p.p. (critério: 10),
  com 67 urgentes no holdout; o piso do recall é 77%.
- **O rótulo é bom?** Moderado: kappa 0,52 entre MeSH e um LLM; numa revisão manual de 60 discordâncias do
  eixo urgente, 8 mostram o MeSH claramente errado (ruído estimado de 6,7%, IC 95% de 2,7% a 14,9%) e 21
  são ambíguas. A revisão foi feita por um agente de IA sem formação em radiologia: é estimativa de ruído,
  não verdade clínica.
- **A regra de gravidade:** a superioridade do ML sobre as regras se mantém com ou sem ela, mas a regra define o que conta como urgente (sem ela, 2 de 89 urgentes viram "normal"); veredito ⚠️. O ML supera o baseline em
  13,7 p.p. (critério: 5).
- **Duplicados:** 23% dos laudos do treino repetem o texto de outro (quase todos normais); agrupar o split
  é correto, mas não inflou a métrica do urgente.
- **Limites estruturais:** um único tipo de exame, inglês, uma instituição, rótulo derivado de MeSH (não
  desfecho clínico), tarefa possivelmente fácil porque a impressão do radiologista já resume a conclusão
  (só a impressão reproduz o desempenho do texto completo), classe atenção heterogênea e dados estáticos
  (as ondas do retreino são simuladas, não deriva real).

Todas as análises são **descritivas** e nunca escolheram campeão, limiar ou regra. Reproduza com
`docker compose run --rm dev python -m triage.analysis all`; resultados em `reports/dataset/`.

## LGPD e uso responsável

- **Apoio à decisão, não diagnóstico.** A ferramenta reordena a fila; **não é dispositivo médico** nem
  substitui o radiologista. Um laudo classificado como normal não dispensa a leitura humana.
- **Sem texto de laudo em log nem em métrica.** A API registra só método, rota, status, duração, tamanho do
  texto e `X-Request-ID`; os rótulos das métricas Prometheus têm conjunto pequeno e fixo (classe, backend,
  rota-template, versão). Há testes automatizados para as duas propriedades. O modelo não persiste os laudos
  recebidos.
- **Minimização:** a API recebe só o texto, sem identificação do paciente; recomenda-se ao sistema chamador
  enviar o texto já sem identificadores diretos.
- **Dados do treino:** públicos e anonimizados na origem (tokens `XXXX`); não são versionados e a licença
  (CC BY-NC-ND) restringe a uso acadêmico e não comercial. O **modelo campeão versionado** foi treinado com
  esses dados e carrega a mesma restrição de uso: atribuição ao IU/OpenI no model card e uso não comercial.
- **Em produção (ADR 0001):** região `sa-east-1`, rede privada, criptografia em trânsito e em repouso
  (KMS), menor privilégio, CloudTrail para auditoria e retenção curta de logs.
- **Limites a comunicar ao usuário:** treinado em inglês e em uma instituição; o recall estimado do urgente
  tem piso de ~77%; a revisão por radiologista e a validação local são pré-requisitos de qualquer uso
  clínico real.

## Estrutura do repositório

```
├── src/triage/
│   ├── config.py            constantes e caminhos
│   ├── data/                ingest · validate · labeling · preprocess · split · noise
│   ├── models/              baseline_rules · train · evaluate · gate · export_onnx · registry
│   ├── inference/           predictor (Protocol) · sklearn_predictor · onnx_predictor
│   ├── orchestration/       steps (usados pelo CLI e pela DAG) · reporting
│   ├── api/                 app · routes · schemas · metrics · middleware
│   ├── benchmark/           latency · load · compare
│   └── analysis/            avaliação crítica do dataset
├── dags/                    DAG do Airflow (retreino com quality gate)
├── docker/                  app.Dockerfile (base, dev, api) · airflow.Dockerfile
├── monitoring/              prometheus/ (config e alertas) · grafana/ (provisionamento e dashboard)
├── scripts/                 load_test.sh
├── tests/                   unit · api · dag · onnx_parity (dados sintéticos, offline)
├── models/champion/         modelo campeão versionado (onda 1)
├── reports/                 training · gate · latency · dataset · airflow_demo.md
├── docs/                    adr/ · avaliacao_dataset.md · roteiro_video.md · imagens/
├── docker-compose.yml       perfis: padrão (api, prometheus, grafana) · airflow · dev · bench
└── .github/                 workflows (ci, pr-title, release) · dependabot.yml
```

Convenções de contribuição (para pessoas e agentes de IA) em [AGENTS.md](AGENTS.md): documentação em
PT-BR, código em inglês, tudo via Docker, uma branch e um PR por etapa, commits semânticos.

## Referências e licenças

- **Dados:** Demner-Fushman D. et al. *Preparing a collection of radiology examinations for distribution
  and retrieval.* J Am Med Inform Assoc 2016;23(2):304-310 (coleção Indiana University / OpenI), via espelho
  Kaggle `raddar/chest-xrays-indiana-university`. Licença **CC BY-NC-ND 4.0**; os dados não são
  redistribuídos aqui.
- **Rótulos do segundo rotulador (LLM):** Kaggle `nafizsadmanpreetom/iu-xray-14gpt5`, licença **MIT**;
  formato CheXpert (Irvin J. et al., AAAI 2019). Usados só para auditar o rótulo, nunca para treinar.
- **Código:** licença **MIT** ([LICENSE](LICENSE)). **Os dados e o modelo treinado têm licença própria**
  (CC BY-NC-ND, uso acadêmico e não comercial): a licença do código não os cobre.
- **Principais bibliotecas:** scikit-learn, FastAPI, ONNX Runtime e skl2onnx, Apache Airflow, Prometheus e Grafana.
