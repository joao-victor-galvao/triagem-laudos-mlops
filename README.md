# Triagem de laudos de raio-X com MLOps

[![CI](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/ci.yml)
[![Release](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/release.yml/badge.svg)](https://github.com/joao-victor-galvao/triagem-laudos-mlops/actions/workflows/release.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![Licença do código: MIT](https://img.shields.io/badge/c%C3%B3digo-MIT-blue.svg)](LICENSE)

Uma API que lê o texto de um laudo de raio-X de tórax e o classifica como **normal**, **atenção** ou
**urgente**, para que os casos graves subam na fila do radiologista. Em volta do modelo está o ciclo de
MLOps pedido no Tech Challenge da Fase 3 (pós-graduação em Machine Learning Engineering, FIAP):
CI/CD no GitHub Actions, retreino no Airflow com portão de qualidade, monitoramento com Prometheus e
Grafana, e otimização de latência com ONNX.

| Resultado | Valor |
|---|---|
| F2 da classe urgente no holdout (746 laudos) | **72,7%** (IC 95%: 64,6% a 79,2%) |
| Recall da classe urgente | **86,6%** (IC 95%: 77,3% a 93,7%) |
| Urgentes classificados como normal | **0 de 67** |
| Ganho sobre um baseline de regras por palavra-chave | **+13,7 p.p.** de F2 |
| Latência p95 via HTTP, 1 vCPU (meta: 50 ms) | **2,3 ms** |
| ONNX contra scikit-learn, só o modelo | **5,2x** mais rápido no p95 |

![Dashboard do Grafana com carga real](docs/imagens/grafana-dashboard.png)

> **Uso responsável.** É um trabalho acadêmico. A ferramenta reordena a fila e não substitui a leitura
> do laudo nem o médico. O modelo foi treinado com dados públicos em inglês, de uma única instituição,
> e a [avaliação do dataset](docs/avaliacao_dataset.md) mostra até onde os números valem.

## Sumário

1. [O problema](#o-problema)
2. [Arquitetura](#arquitetura)
3. [Tempo real ou batch: a decisão de nuvem](#tempo-real-ou-batch-a-decisão-de-nuvem)
4. [Como rodar](#como-rodar)
5. [Dados e rótulos](#dados-e-rótulos)
6. [Modelo e avaliação](#modelo-e-avaliação)
7. [API](#api)
8. [Latência e ONNX](#latência-e-onnx)
9. [CI/CD](#cicd)
10. [Retreino com Airflow](#retreino-com-airflow)
11. [Monitoramento](#monitoramento)
12. [O dataset serviu?](#o-dataset-serviu)
13. [LGPD e uso responsável](#lgpd-e-uso-responsável)
14. [Estrutura do repositório](#estrutura-do-repositório)
15. [Referências e licenças](#referências-e-licenças)

## O problema

Num serviço de radiologia, os laudos chegam em fila. Se um pneumotórax ou um derrame pleural volumoso
fica horas atrás de exames normais, quem paga é o paciente. A triagem automática só tem valor se
sinalizar o caso urgente no momento em que o laudo é emitido.

Os dois erros não custam o mesmo. Mandar um urgente para o fim da fila é muito pior do que dar um
alarme falso. Por isso a métrica principal é o **F2 da classe urgente**, em que o recall pesa duas vezes
a precisão, e a taxa de "urgente previsto como normal" é acompanhada à parte.

O modelo é simples de propósito (TF-IDF com regressão logística). O esforço do trabalho está no que vem
em volta: medir direito, publicar com segurança, retreinar sem piorar e observar em produção.

## Arquitetura

Tudo roda localmente com Docker Compose. O diagrama mostra os serviços e o caminho de uma promoção de
modelo:

```mermaid
flowchart LR
    CLI[Cliente ou gerador de carga] -- "POST /predict" --> API["API FastAPI<br/>ONNX Runtime"]
    CH[("models/champion<br/>versionado no git")] --> API
    API -- "/metrics" --> PROM[Prometheus] --> GRAF[Grafana]
    subgraph Retreino ["Retreino em batch (profile airflow)"]
        DAG["DAG triage_training<br/>ingestão, validação, split, treino,<br/>avaliação, ONNX + paridade, quality gate"]
    end
    DATA[("data/<br/>Kaggle, fora do git")] --> DAG
    DAG -- "grava a candidata" --> REG[("models/registry")]
    DAG -- "gate aprova e promove" --> CH
    DAG -- "POST /admin/reload" --> API
```

Na nuvem, a proposta (documentada, não implantada) usa a AWS em São Paulo:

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

## Tempo real ou batch: a decisão de nuvem

**A inferência é em tempo real e o retreino é em batch.**

| Etapa | Padrão | Motivo |
|---|---|---|
| Classificar um laudo | Tempo real, `POST /predict` | A triagem precisa acontecer quando o laudo é assinado. Um lote noturno devolveria a classe horas depois, com a fila já andando. O payload tem poucos KB e o modelo ocupa ~0,2 MB em memória, então servir em tempo real é barato. |
| Retreinar o modelo | Batch, semanal ou sob demanda | O retreino é pesado, tolera atraso e precisa passar por um portão de qualidade antes de chegar à API. A mesma DAG roda no Airflow local e no MWAA. |
| Absorver picos | Fila (SQS) com consumidores, se um dia for preciso | Hoje a API síncrona dá conta com folga. |

Por que AWS `sa-east-1`: os dados de saúde ficam no Brasil (LGPD), e a AWS oferece na mesma região o
Airflow gerenciado (MWAA) e o par Managed Prometheus e Grafana, o que permite reaproveitar a DAG e o
dashboard sem reescrever. O custo estimado é de US$ 450 a 750 por mês, puxado sobretudo pelo MWAA;
para um retreino semanal, uma tarefa agendada no ECS sairia bem mais barata, ao preço de perder a UI do
Airflow.

Ficaram de fora Lambda (cold start e pacote pesado deixam o p99 instável), SageMaker Endpoint (caro e
acoplado demais para um modelo de 0,2 MB), EKS (Kubernetes para um único serviço) e inferência só em
lote (perde o propósito da triagem). Serviços, escalabilidade, custo detalhado, segurança e LGPD estão
na [ADR 0001](docs/adr/0001-arquitetura-nuvem-aws.md).

## Como rodar

Pré-requisitos: Docker com Compose v2 e Git. Não é preciso instalar Python. As portas usadas são 8000
(API), 9090 (Prometheus), 3000 (Grafana) e 8080 (Airflow).

```bash
git clone https://github.com/joao-victor-galvao/triagem-laudos-mlops.git
cd triagem-laudos-mlops
cp .env.example .env    # troque ADMIN_TOKEN e as senhas
```

### 1. Só a API (não precisa de dados)

O modelo campeão já está no repositório, em `models/champion/`. A primeira construção da imagem leva
alguns minutos; depois a API fica pronta em cerca de 20 segundos.

```bash
docker compose up -d --build api
curl -s http://localhost:8000/ready
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "Frontal and lateral views of the chest. There is a moderate right pleural effusion with adjacent basilar consolidation."}'
```

A resposta traz `"label":"urgente"`, as probabilidades das três classes e `"backend":"onnx"`. A
documentação interativa fica em <http://localhost:8000/docs>. Para parar: `docker compose down`.

### 2. API com monitoramento e carga

```bash
docker compose up -d --build    # API + Prometheus + Grafana
scripts/load_test.sh            # 3 minutos a 20 req/s
```

O Grafana abre direto no dashboard em <http://localhost:3000>, sem login. Os alertas ficam em
<http://localhost:9090/alerts>. Sem os dados do Kaggle, o gerador de carga usa laudos sintéticos.

### 3. Retreino com Airflow (precisa dos dados)

Os laudos não estão no repositório por causa da licença. Há duas formas de obtê-los:

- colocar `indiana_reports.csv` (ou o `.csv.zip`) em `data/raw/`; ou
- apontar `KAGGLE_DIR` no `.env` para a pasta com a credencial do Kaggle e deixar a ingestão baixar.

A primeira construção da imagem do Airflow leva alguns minutos, e cada execução da DAG, mais alguns.

```bash
docker compose --profile airflow up -d --build    # API + Postgres + Airflow em http://localhost:8080
docker compose --profile airflow exec airflow-scheduler \
  airflow dags trigger triage_training --conf '{"wave": 2, "label_noise": 0.0}'
docker compose --profile airflow exec airflow-scheduler airflow dags list-runs triage_training
curl -s http://localhost:8000/model               # a versão muda se o gate promover
```

Para voltar ao campeão versionado e desligar tudo:

```bash
git checkout -- models/champion
docker compose --profile airflow down
```

O usuário da UI do Airflow é `admin`, com a senha `AIRFLOW_ADMIN_PASSWORD` do `.env`.

### Desenvolvimento: testes, lint e treino sem Airflow

```bash
docker compose --profile dev build dev
docker compose run --rm dev pytest                                     # testes offline, cobertura >= 85%
docker compose run --rm dev ruff check .
docker compose run --rm dev mypy src
docker compose run --rm dev python -m triage.pipeline train --wave 1   # treina e avalia (precisa dos dados)
docker compose run --rm dev python -m triage.analysis all              # avaliação do dataset (~10 min)
```

## Dados e rótulos

**Fonte.** Laudos de raio-X de tórax da Indiana University (coleção OpenI), pelo espelho do Kaggle
`raddar/chest-xrays-indiana-university`. Uso só o texto (`indiana_reports.csv`); as imagens não entram.
A licença é CC BY-NC-ND 4.0, então os dados não são versionados e `data/` está no `.gitignore`.

**Entrada do modelo.** Os campos `findings` e `impression`, limpos por uma única função usada no treino e
na inferência: remove os tokens `XXXX` da anonimização, passa para minúsculas e normaliza espaços. Os
campos `MeSH`, `Problems`, `indication` e `comparison` nunca viram feature.

**Rótulo.** Não existe rótulo de urgência pronto. Ele é derivado dos termos MeSH que vêm anotados em cada
laudo, com prioridade urgente > atenção > normal:

| Classe | Regra |
|---|---|
| Urgente | Algum termo entre Pleural Effusion, Airspace Disease, Pulmonary Edema, Pulmonary Congestion, Pneumonia, Consolidation, Pneumothorax, Infiltrate, Mass, Heart Failure e Fractures Bone, **sem** qualificador leve (borderline, mild, minimal, small, healed, chronic, old). Essa é a regra de gravidade. |
| Normal | `MeSH = normal` |
| Atenção | Todo o resto, inclusive achados urgentes com qualificador leve |
| Descartado | Só `No Indexing` ou `Technical Quality of Image Unsatisfactory` |

**Números.** São 3.851 laudos, dos quais 3.728 recebem rótulo: 2.042 atenção (54,8%), 1.355 normais
(36,3%) e 331 urgentes (8,9%). Há 3.025 textos distintos; quase todos os repetidos são normais
padronizados.

**Split sem vazamento.** Textos idênticos sempre caem do mesmo lado (`StratifiedGroupKFold` com o hash do
texto como grupo). Um holdout de 20% (746 laudos, 67 urgentes) é separado uma vez e nunca entra no
treino. Os outros 2.982 laudos são liberados em ondas cumulativas de 50%, 75% e 100%, que simulam a
chegada de dados novos para o retreino. Hiperparâmetros e limiar saem só da validação cruzada (5 folds
agrupados); o holdout apenas mede.

**Auditoria do rótulo.** Para medir a qualidade do rótulo MeSH, comparei com um segundo rotulador: rótulos
CheXpert-14 gerados por um LLM sobre os mesmos laudos (Kaggle `nafizsadmanpreetom/iu-xray-14gpt5`,
licença MIT). A concordância foi de 71,8%, com kappa de 0,52. Esses rótulos servem só para auditoria,
nunca para treinar.

## Modelo e avaliação

Quatro candidatos, todos com TF-IDF de palavras (unigramas e bigramas, `sublinear_tf`): regressão
logística, LinearSVC calibrado, Complement Naive Bayes e floresta aleatória com 300 árvores. A régua é
um baseline de regras por palavra-chave, com tratamento simples de negação.

Os hiperparâmetros e o **limiar de P(urgente)** são escolhidos pelo F2 urgente na validação cruzada. Se
dois candidatos empatam (diferença menor que 0,5 p.p.), vence o mais simples. Resultado na onda 1, que
gerou o campeão versionado (1.493 laudos de treino):

| Candidato | F2 urgente (CV, média ± dp) | Recall urgente | Precisão urgente | F1 macro | Limiar |
|---|---|---:|---:|---:|---:|
| **Regressão logística (campeão, C = 0,3)** | **0,728 ± 0,052** | 0,856 | 0,454 | 0,728 | 0,40 |
| LinearSVC calibrado | 0,712 ± 0,038 | 0,848 | 0,432 | 0,748 | 0,15 |
| Floresta aleatória | 0,704 ± 0,032 | 0,826 | 0,441 | 0,710 | 0,25 |
| Complement NB | 0,585 ± 0,045 | 0,765 | 0,300 | 0,645 | 0,20 |
| Baseline de regras | 0,573 ± 0,028 | 0,985 | 0,214 | 0,575 | n/a |

No holdout, avaliado uma única vez, com IC 95% por bootstrap (1.000 reamostragens):

| Métrica | Campeão | Baseline de regras |
|---|---|---|
| F2 urgente | **72,7%** (64,6% a 79,2%) | 59,0% (51,2% a 65,2%) |
| Recall urgente | **86,6%** (77,3% a 93,7%) | 97,0% (92,2% a 100%) |
| Precisão urgente | 44,3% | 23,0% |
| F1 macro / acurácia | 70,3% / 73,6% | 59,1% / 62,1% |
| Urgente previsto como normal | **0,0%** | 0,0% |

Matriz de confusão do campeão (linhas: classe real; colunas: classe prevista):

| | normal | atenção | urgente |
|---|---:|---:|---:|
| **normal** | 203 | 68 | 0 |
| **atenção** | 47 | 288 | 73 |
| **urgente** | 0 | 9 | 58 |

Como ler esses números:

- O baseline de regras acha mais urgentes (97% de recall), mas com metade da precisão. O modelo abre mão
  de uns 10 pontos de recall para quase dobrar a precisão, e o F2 fica 13,7 p.p. acima.
- A confusão está concentrada na classe atenção, que mistura achados muito diferentes entre si: 73 laudos
  de atenção foram promovidos a urgente. Nenhum urgente foi rebaixado a normal.
- Com 67 urgentes no holdout, o intervalo do F2 tem cerca de 7 p.p. para cada lado. Diferenças de poucos
  pontos entre modelos ou entre ondas não são estatisticamente distinguíveis.

Os relatórios completos estão em [`reports/training/`](reports/training/).

## API

A API sobe com 1 vCPU e 1 GB de memória, em `http://localhost:8000`.

```bash
# Um laudo
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "Frontal and lateral views of the chest. There is a moderate right pleural effusion with adjacent basilar consolidation."}'

# Vários laudos (1 a 64 por chamada)
curl -s -X POST http://localhost:8000/predict/batch -H 'Content-Type: application/json' \
  -d '{"texts": ["The lungs are clear.", "Large right pneumothorax."]}'

# Modelo em uso: versão, limiar e métricas do holdout
curl -s http://localhost:8000/model

# Recarregar o campeão sem reiniciar (exige o ADMIN_TOKEN do .env)
curl -s -X POST http://localhost:8000/admin/reload -H "X-Admin-Token: $ADMIN_TOKEN"
```

Também há `GET /health` (o processo está de pé) e `GET /ready` (o modelo está carregado). Os erros seguem
o formato `{"error": {"code", "message", "request_id"}}`.

- **Backend.** O padrão é ONNX. Se o campeão não tiver `model.onnx`, a API usa o scikit-learn e avisa no
  log; `GET /model` sempre informa o backend em uso. Para comparar:
  `MODEL_BACKEND=sklearn docker compose up -d --force-recreate api`.
- **Privacidade.** O texto do laudo nunca vai para o log, só método, rota, status, duração, tamanho e
  `X-Request-ID`. Um teste garante isso.
- **Imagem.** Cerca de 560 MB, só com as dependências de serviço. O `onnxruntime` entra; `skl2onnx`,
  `onnx`, pandas e Poetry ficam de fora.

## Latência e ONNX

**Linha de base.** Antes de otimizar, medi o modelo scikit-learn: 200 chamadas de aquecimento descartadas
e 2.000 medidas, um laudo por vez, contêiner limitado a 1 vCPU e 1 GB, textos do holdout. O p95 via HTTP
ficou em 2,73 ms, muito abaixo da meta de 50 ms ([`reports/latency/`](reports/latency/)). A comparação abaixo foi
medida numa rodada nova, com os dois backends lado a lado, por isso o número do scikit-learn difere um
pouco.

**Otimização.** O pipeline inteiro (TF-IDF e classificador) foi exportado para ONNX com `skl2onnx` e
passou a ser servido pelo ONNX Runtime, com uma thread. A limpeza do texto e a regra do limiar ficam fora
do grafo, iguais nos dois backends.

Campeão, um laudo por vez, mesmo protocolo:

| Cenário | Backend | p50 (ms) | p95 (ms) | p99 (ms) | Ganho p50 / p95 |
|---|---|---:|---:|---:|---:|
| HTTP `/predict` | scikit-learn | 2,48 | 3,08 | 3,46 | |
| HTTP `/predict` | ONNX | 1,80 | 2,31 | 2,99 | **1,38x / 1,33x** |
| Só o modelo | scikit-learn | 0,605 | 0,724 | 0,856 | |
| Só o modelo | ONNX | 0,094 | 0,139 | 0,164 | **6,4x / 5,2x** |

O modelo ficou de 5 a 6 vezes mais rápido, mas o serviço ganhou só 1,3x. A diferença está no resto da
requisição: cerca de 1,7 ms vão para FastAPI, validação, serialização e rede, e isso o ONNX não muda. Com
lotes de 32 laudos via HTTP o ganho desaparece (1,04x). A memória do contêiner caiu de ~119 MB para
~70 MB.

O ganho cresce com o custo do modelo:

| Modelo (só o modelo, 1 laudo) | scikit-learn p50 / p95 (ms) | ONNX p50 / p95 (ms) | Ganho p50 / p95 | Artefato (MB) |
|---|---:|---:|---:|---|
| Regressão logística (campeão) | 0,605 / 0,724 | 0,094 / 0,139 | 6,4x / 5,2x | 0,22 → 0,20 |
| LinearSVC calibrado | 2,204 / 2,876 | 0,131 / 0,192 | 16,8x / 15,0x | 0,43 → 0,33 |
| Floresta aleatória (300 árvores) | 18,845 / 29,433 | 0,182 / 0,270 | 103x / 109x | 22,3 → 5,2 |

![Latência p95 por modelo e backend](reports/latency/comparison.png)

Nos modelos lineares a conta em si é pequena; o scikit-learn gasta o tempo em código Python a cada
chamada (no campeão, 374 µs de TF-IDF e 208 µs de classificador, contra 94 µs do grafo ONNX inteiro). A
floresta percorre as 300 árvores num laço Python, cerca de 61 µs por árvore, e o ONNX faz o mesmo
percurso em C++. Com lotes maiores o custo fixo por chamada se dilui e o ganho cai (no lote de 32: 1,3x,
2,1x e 6,4x no p50). As tabelas completas, com vazão, memória e tempo de carga, estão em
[`reports/latency/comparison.md`](reports/latency/comparison.md).

**Paridade.** Um modelo mais rápido que decide diferente não serve. No holdout inteiro, os quatro modelos
deram a mesma classe nos dois backends em 100% dos laudos, com diferença máxima de probabilidade entre
1e-7 e 5e-6. Chegar lá exigiu três ajustes, todos cobertos por teste:

1. O conversor aceitava tokens de um caractere; o tokenizador do grafo passou a usar `[a-zA-Z0-9_]{2,}`,
   como o scikit-learn.
2. O `skl2onnx` calcula o `sublinear_tf` como `log(1+tf)`, e o scikit-learn como `1+log(tf)`. A diferença
   chegava a 1e-2 nas probabilidades e foi corrigida no próprio grafo.
3. As probabilidades da floresta são frações exatas (k/300) que às vezes caem em cima do limiar. Em
   float32 o ONNX as desloca na última casa, então a regra de decisão ganhou uma tolerância de 1e-6.

A paridade virou requisito para promover um modelo: concordância de classe de pelo menos 99,5% e
diferença máxima de probabilidade abaixo de 1e-4. O tokenizador do grafo só entende ASCII, o que basta
para este corpus em inglês.

**Quantização int8.** Testei a quantização dinâmica e não houve ganho nos três modelos principais: eles
usam operadores `ai.onnx.ml`, que a quantização não altera. No Complement NB, único com `MatMul`, o p95
caiu de 0,188 para 0,159 ms, mas a concordância com o scikit-learn caiu para 98,93%, abaixo do critério.
Por isso a quantização não está em produção.

Para reproduzir:

```bash
docker compose run --rm dev python -m triage.pipeline export-onnx         # ONNX e paridade do campeão
docker compose run --rm dev python -m triage.benchmark.prepare_models     # modelos do benchmark
docker compose --profile bench run --rm --no-deps bench python -m triage.benchmark.compare inprocess
docker compose --profile bench run --rm --no-deps bench python -m triage.benchmark.compare report
```

A medição via HTTP roda com um backend por vez, como descrito em [AGENTS.md](AGENTS.md#9-otimização-de-latência-onnx).

## CI/CD

Todo merge na `main` passa por pull request com os checks abaixo:

| Check | O que verifica |
|---|---|
| Qualidade | `poetry check --lock`, ruff (lint e formatação) e mypy no modo estrito |
| Testes | pytest com cobertura mínima de 85%, só com dados sintéticos e sem rede |
| Paridade ONNX | treina modelos pequenos com dados sintéticos, exporta os quatro tipos e exige o critério de paridade |
| DAG do Airflow | instala o Airflow na mesma versão da imagem e valida a DAG: import, tarefas, ordem, parâmetros e agenda |
| Monitoramento | `promtool check config` e `check rules` na mesma versão do Prometheus do compose, e testes do dashboard |
| Imagem da API | constrói a imagem e faz um smoke test: `/ready`, `/predict` e backend ONNX em `/model` |
| Título do PR | Conventional Commits (`feat`, `fix`, `docs`, `ci`, `build`, `chore`...) |

**Entrega contínua.** A cada push na `main` (e em tags `vX.Y.Z`), o `release.yml` constrói a imagem, repete
o smoke test e publica no GitHub Container Registry, com as tags `sha-<curto>` e `latest`. Repetir o smoke
test ali, em vez de encadear com o CI, mantém o fluxo num só workflow e garante que a imagem publicada
sobe.

```bash
docker run --rm -p 8000:8000 -e ADMIN_TOKEN=troque-me ghcr.io/joao-victor-galvao/triagem-laudos-mlops-api:latest
```

O Dependabot abre PRs mensais para as Actions, as dependências Python e as imagens Docker, com as versões
minor e patch agrupadas.

## Retreino com Airflow

O retreino é uma DAG do Airflow 3 (`dags/triage_training.py`) que roda num perfil próprio do compose. As
dependências do Airflow conflitam com as do projeto, então a imagem `docker/airflow.Dockerfile` cria um
ambiente Python separado (`/opt/triage-venv`) e cada tarefa roda nele com `@task.external_python`. O
código entra por bind mount, e as tarefas só chamam funções de `src/triage/orchestration/steps.py`, que
são testadas como qualquer outro módulo.

```mermaid
flowchart TB
    subgraph treino ["Dados e treino"]
        direction LR
        A[ingest] --> B[validate_and_build] --> C[split] --> D[train] --> E[evaluate]
    end
    subgraph decisao ["Validação e promoção"]
        direction LR
        F[export_onnx_and_check_parity] --> G[quality_gate] --> H{aprovado?}
        H -- sim --> I[promote] --> J[reload_api]
        H -- não --> K[skip_promotion]
    end
    treino --> decisao
```

A DAG tem agenda semanal, `catchup=False` e novas tentativas nas tarefas que dependem de rede (`ingest` e
`reload_api`). Ela recebe dois parâmetros, pela UI ("Trigger DAG") ou pela linha de comando:

| Parâmetro | Significado |
|---|---|
| `wave` (1 a 3) | Onda de treino: 50%, 75% ou 100% dos dados. Vazio significa a próxima onda depois da do campeão atual. |
| `label_noise` (0 a 0,5) | Fração dos rótulos do treino embaralhada de propósito, para mostrar o gate recusando um modelo pior. Nunca toca o holdout. |

**O quality gate.** Uma versão nova só é promovida se, no mesmo holdout do campeão:

1. o F2 urgente for maior ou igual ao do campeão;
2. a taxa de urgente previsto como normal não piorar;
3. o ONNX passar no critério de paridade.

O gate também confere que os dois modelos foram medidos no mesmo split. A decisão e os motivos ficam
gravados em `reports/gate/<versão>.json`.

**Demonstração.** Três execuções reais, a partir do campeão da onda 1:

| Execução | Onda | Ruído | F2 urgente (campeão) | Decisão |
|---|---:|---:|---|---|
| 1 | 2 | 0 | 0,7305 (0,7268) | promovida, API recarregada |
| 2 | 3 | 30% | 0,7071 (0,7305) | **recusada**, campeão mantido |
| 3 | 3 | 0 | 0,7453 (0,7305), LinearSVC | promovida, API recarregada |

Depois da otimização, uma quarta execução (onda 2) validou as tarefas novas: paridade de 100%, gate
aprovado e API recarregada com o backend ONNX. Os detalhes estão em
[`reports/airflow_demo.md`](reports/airflow_demo.md).

As diferenças de F2 entre as ondas ficam dentro do intervalo de confiança. A demonstração prova que o
mecanismo funciona (promove, recusa, recarrega), não que a onda 3 seja melhor que a 1.

O campeão versionado em `models/champion/` é sempre o da onda 1, ponto de partida da demonstração.
Depois de rodar a DAG, `git checkout -- models/champion` e uma chamada a `/admin/reload` o restauram.

## Monitoramento

`docker compose up -d --build` sobe a API, o Prometheus e o Grafana. O dashboard já vem provisionado
como código, em `monitoring/grafana/`.

| Serviço | Endereço | Acesso |
|---|---|---|
| API | <http://localhost:8000/metrics> | livre |
| Prometheus | <http://localhost:9090/alerts> | livre |
| Grafana | <http://localhost:3000> | leitura anônima; para editar, `admin` com a senha `GRAFANA_ADMIN_PASSWORD` |

O dashboard tem 14 painéis em três linhas:

- **Tráfego e saúde:** API no ar, alertas disparando, requisições por segundo por rota, taxa de erro
  (5xx e 4xx) e requisições em andamento.
- **Latência:** p50, p95 e p99 do `/predict` com a linha do SLO em 50 ms, latência só do modelo por
  backend e o mapa de calor da distribuição.
- **Modelo:** percentual de laudos urgentes, classes previstas, versão em produção (muda ao vivo quando a
  DAG promove), confiança por classe, tamanho dos laudos recebidos e recargas do modelo.

Cinco alertas ficam no Prometheus:

| Alerta | Dispara quando | Por | Severidade |
|---|---|---|---|
| `ApiDown` | a API não responde ao scrape | 1 min | critical |
| `HighLatencyP95` | o p95 do `/predict` passa de 50 ms | 2 min | warning |
| `ServerErrorRate` | mais de 1% das respostas são 5xx | 2 min | critical |
| `ClientErrorRate` | mais de 5% das respostas são 4xx | 5 min | warning |
| `UrgentRateShift` | a fração de urgentes sai da faixa de 3% a 30% (com pelo menos 100 laudos) | 10 min | info |

Os erros 5xx e 4xx têm alertas separados porque significam coisas diferentes: 5xx é falha do serviço;
4xx em excesso indica um cliente quebrado ou uma mudança de contrato. O `UrgentRateShift` sinaliza que a
distribuição de saída mudou (no treino, cerca de 9% dos laudos são urgentes), o que pede investigação,
mas não prova sozinho que o modelo piorou.

O gerador de carga (`scripts/load_test.sh`) mistura `/predict`, `/predict/batch` e 2% de requisições
inválidas, com taxa e semente controladas.

<details>
<summary>Métricas expostas pela API</summary>

| Métrica | Tipo | Rótulos | O que mede |
|---|---|---|---|
| `http_requests_total` | counter | `method`, `route`, `status` | requisições HTTP; `route` é o template (`/predict`), nunca o caminho cru |
| `http_request_duration_seconds` | histogram | `method`, `route` | latência de ponta a ponta, buckets de 0,5 ms a 2,5 s |
| `http_requests_in_flight` | gauge | | requisições em andamento |
| `model_inference_duration_seconds` | histogram | `backend`, `endpoint` | só o tempo do modelo |
| `predictions_total` | counter | `label` | laudos por classe prevista (num lote, cada laudo conta) |
| `prediction_confidence` | histogram | `label` | probabilidade da classe prevista |
| `request_text_length_chars` | histogram | | tamanho dos laudos recebidos, sinal de mudança na entrada |
| `model_info` | gauge | `version`, `backend`, `candidate`, `wave` | modelo em produção |
| `model_reloads_total` | counter | `result` | recargas, com sucesso ou falha |

Nenhum rótulo recebe texto de laudo ou valor livre; um teste confere que o corpo de `/metrics` não contém
texto de laudo. No CI, o `promtool` valida a configuração e as regras, e os testes de
`tests/unit/test_monitoring.py` conferem que todo painel e alerta usa métricas que existem.

</details>

## O dataset serviu?

Antes de treinar, defini critérios para dizer se o dataset seria suficiente ou incipiente. A
[avaliação completa](docs/avaliacao_dataset.md) traz os números, os gráficos e uma revisão manual de 60
casos. O veredito: **serviu para construir e demonstrar o ciclo de MLOps, mas não sustenta nenhuma
afirmação clínica.**

| Pergunta | O que os números mostram | Veredito |
|---|---|---|
| Os dados bastam? | De 75% para 100% do treino, o F2 sobe só 1,2 p.p.: a curva já está em platô | ✅ |
| O urgente é confiável? | O intervalo do recall tem 8,2 p.p. para cada lado, perto do limite de 10 | ✅ por pouco |
| O rótulo é bom? | Kappa de 0,52 com o segundo rotulador; ruído estimado de 6,7% (IC 2,7% a 14,9%) | ⚠️ |
| A regra de gravidade se sustenta? | O modelo vence as regras com ou sem ela, mas sem ela 2 de 89 urgentes viram normal | ⚠️ |
| O modelo agrega? | +13,7 p.p. de F2 sobre o baseline de regras (limite: 5) | ✅ |
| Duplicados inflam a métrica? | 23% do treino repete texto, mas o F2 urgente não muda com o split ingênuo | ✅ |
| Até onde vale? | Um tipo de exame, em inglês, de uma instituição, com rótulo derivado | ⚠️ |

Dois pontos pesam mais. Primeiro, a impressão do radiologista sozinha já reproduz o desempenho do texto
completo: boa parte da conclusão já está escrita no laudo, o que deixa a tarefa mais fácil do que seria
na rotina. Segundo, as ondas do retreino são simuladas a partir de dados estáticos; não há deriva real
para observar.

A revisão manual foi feita com apoio de IA, sem formação em radiologia; é uma estimativa de ruído, não
verdade clínica. Todas as análises são descritivas: nenhuma delas mudou o campeão, o limiar ou a regra.

## LGPD e uso responsável

- **Apoio à decisão.** A ferramenta reordena a fila; não é dispositivo médico. Um laudo marcado como
  normal continua precisando de leitura humana.
- **Sem dado clínico em log ou métrica.** A API registra só metadados da requisição, e os rótulos das
  métricas vêm de conjuntos pequenos e fixos. Há testes para as duas propriedades. Os laudos recebidos
  não são armazenados.
- **Minimização.** A API recebe só o texto, sem identificação do paciente; o sistema que chama deve
  enviar o laudo já sem identificadores diretos.
- **Dados de treino.** Públicos e anonimizados na origem, com licença para uso acadêmico e não
  comercial. O modelo versionado herda essa restrição.
- **Em produção.** A proposta da [ADR 0001](docs/adr/0001-arquitetura-nuvem-aws.md) mantém os dados em
  São Paulo, em rede privada, com criptografia em trânsito e em repouso, menor privilégio e trilha de
  auditoria.
- **Antes de qualquer uso clínico** seriam necessárias validação local, revisão dos rótulos por
  radiologistas e dados no idioma e no perfil do hospital.

## Estrutura do repositório

```
├── src/triage/
│   ├── config.py            constantes e caminhos
│   ├── data/                ingestão, validação, rotulagem, limpeza, split e ruído
│   ├── models/              baseline de regras, treino, avaliação, gate, exportação ONNX e registro
│   ├── inference/           preditores scikit-learn e ONNX
│   ├── orchestration/       passos do pipeline, usados pelo CLI e pela DAG
│   ├── api/                 aplicação FastAPI, rotas, esquemas, métricas e middleware
│   ├── benchmark/           latência, comparação de backends e gerador de carga
│   └── analysis/            avaliação crítica do dataset
├── dags/                    DAG de retreino
├── docker/                  imagens da API, de desenvolvimento e do Airflow
├── monitoring/              configuração do Prometheus, alertas e dashboard do Grafana
├── scripts/                 load_test.sh
├── tests/                   testes unitários, da API, da DAG e de paridade ONNX
├── models/champion/         modelo campeão versionado (onda 1)
├── reports/                 treino, gate, latência, avaliação do dataset e demo do Airflow
├── docs/                    ADR, avaliação do dataset, roteiro da apresentação e imagens
└── docker-compose.yml       perfis: padrão (API e monitoramento), airflow, dev e bench
```

As convenções do projeto (documentação em português, código em inglês, tudo em Docker, um PR por etapa,
commits semânticos) estão em [AGENTS.md](AGENTS.md).

## Referências e licenças

- **Dados:** Demner-Fushman D. et al. *Preparing a collection of radiology examinations for distribution
  and retrieval.* J Am Med Inform Assoc, 2016;23(2):304-310. Coleção Indiana University / OpenI, pelo
  espelho do Kaggle `raddar/chest-xrays-indiana-university`. Licença CC BY-NC-ND 4.0; os dados não são
  redistribuídos aqui.
- **Segundo rotulador:** Kaggle `nafizsadmanpreetom/iu-xray-14gpt5`, licença MIT, no formato CheXpert
  (Irvin J. et al., AAAI 2019). Usado só para auditar o rótulo.
- **Código:** licença MIT ([LICENSE](LICENSE)). Os dados e o modelo treinado seguem a licença dos dados,
  que a do código não cobre.
- **Principais bibliotecas:** scikit-learn, FastAPI, ONNX Runtime, skl2onnx, Apache Airflow, Prometheus e
  Grafana.
