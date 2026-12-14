# ADR 0001: Arquitetura em nuvem na AWS (`sa-east-1`)

- **Status:** aceita (documentada; **não implantada**: o projeto roda localmente com Docker Compose)
- **Data:** 2026-12-14

## Contexto

O sistema classifica laudos de raio-X de tórax em `normal`, `atencao` ou `urgente`. O valor da
triagem está no momento em que o laudo é emitido: um achado urgente precisa chegar à fila do
radiologista logo, não no dia seguinte. O payload é pequeno (um texto de poucos KB), o modelo é
leve (TF-IDF + regressão logística, artefato de ~0,14 MB) e a latência medida localmente é de
poucos milissegundos por laudo (ver `reports/latency/`).

O sistema trata **dados de saúde de pacientes brasileiros**, então a LGPD (Lei 13.709/2018) exige
cuidado com localização dos dados, controle de acesso, minimização e rastreabilidade. Ao mesmo
tempo o modelo se degrada com o tempo (mudança de vocabulário, de equipamento, de perfil de
pacientes), o que pede retreino periódico com um portão de qualidade.

Esta ADR responde à pergunta do Tech Challenge sobre **inferência em tempo real ou em lote** e
registra onde o sistema rodaria em nuvem.

## Decisão

### Padrão de inferência

- **Inferência síncrona em tempo real** (HTTP, `POST /predict`): o sistema do hospital chama a API
  quando o laudo é assinado e recebe a classe em milissegundos.
- **Retreino em batch**, semanal ou por gatilho (queda de métrica, deriva de dados), orquestrado
  pela mesma DAG do Airflow do projeto, com quality gate antes de promover o modelo.
- **Evolução para picos:** uma variante assíncrona por eventos (fila **SQS**: o sistema publica o
  laudo, consumidores Fargate classificam e devolvem o resultado por outra fila/callback) absorve
  rajadas e reprocessamento em massa sem dimensionar a API síncrona para o pico. Não é necessária
  hoje.

### Serviços escolhidos (região `sa-east-1`, São Paulo)

| Necessidade | Serviço | Observação |
|---|---|---|
| API de inferência | **ECS Fargate** | 2 tarefas em AZs distintas; autoscaling por CPU e latência (alvo no ALB) |
| Entrada | **ALB interno** | Em VPC privada; o hospital acessa por VPN site-to-site ou PrivateLink |
| Imagens | **ECR** | Varredura de vulnerabilidades ativada |
| Registro de modelos | **S3** | Versionamento + criptografia SSE-KMS; o prefixo `champion/` é o modelo servido |
| Retreino | **MWAA** (Airflow gerenciado) | Mesma DAG do projeto; promove o campeão no S3 e chama `POST /admin/reload` |
| Métricas | **Amazon Managed Service for Prometheus** | A API expõe `/metrics` (Etapa 3); coleta por agente na VPC |
| Dashboards | **Amazon Managed Grafana** | Mesmos painéis do Grafana local |
| Logs | **CloudWatch Logs** | Só metadados da requisição (rota, status, duração, tamanho, request id); **nunca o texto do laudo** |
| Segredos | **Secrets Manager** | `ADMIN_TOKEN` injetado na tarefa Fargate |
| CI/CD | **GitHub Actions** -> ECR -> **ECS blue/green** (CodeDeploy) | Autenticação por OIDC, sem chaves de longa duração |

### Diagrama

```mermaid
flowchart LR
    subgraph Hospital
        SIS[Sistema do hospital / RIS]
    end

    subgraph AWS["AWS sa-east-1 (VPC privada)"]
        ALB[ALB interno]
        subgraph ECS["ECS Fargate (2+ tarefas)"]
            API[API FastAPI<br/>modelo em memória]
        end
        S3[(S3 versionado + KMS<br/>models/champion)]
        MWAA[MWAA<br/>DAG de retreino]
        AMP[Managed Prometheus]
        AMG[Managed Grafana]
        CW[CloudWatch Logs]
        SM[Secrets Manager]
        ECR[ECR]
    end

    GH[GitHub Actions]

    SIS -- "VPN / PrivateLink<br/>POST /predict" --> ALB --> API
    S3 -- "carrega o campeão<br/>(subida e /admin/reload)" --> API
    MWAA -- "treina, valida e promove" --> S3
    MWAA -- "POST /admin/reload" --> ALB
    API -- "/metrics" --> AMP --> AMG
    API -- "logs sem texto de laudo" --> CW
    SM -- "ADMIN_TOKEN" --> API
    GH -- "build e push" --> ECR -- "deploy blue/green" --> ECS
```

### Escalabilidade

O modelo vive em memória e a inferência é CPU-bound e curta, então a escala é horizontal e simples:
mais tarefas Fargate atrás do ALB. Autoscaling por utilização de CPU (alvo ~60%) com uma regra
adicional por tempo de resposta p95 do ALB. O `/ready` só devolve 200 com modelo carregado, o que
evita tráfego para tarefas ainda aquecendo.

## Alternativas consideradas

| Alternativa | Por que foi descartada |
|---|---|
| **AWS Lambda** | Cold start somado ao pacote com scikit-learn (ou ONNX Runtime) deixa a latência p99 instável; o requisito é previsibilidade por laudo. Provisioned concurrency mitiga, mas elimina a vantagem de custo. |
| **SageMaker Real-time Endpoint** | Custo mínimo por instância sempre ligada e acoplamento ao formato/SDK do SageMaker, desproporcionais a um modelo de ~0,14 MB. Seria a escolha natural se o time já operasse SageMaker. |
| **EKS** | Operar um cluster Kubernetes (upgrades, nós, add-ons) é desproporcional para um único serviço sem estado. |
| **Batch puro** | Perde o valor da triagem: o achado urgente só seria sinalizado horas depois. Fica reservado ao retreino. |
| **GCP Cloud Run / Azure Container Apps** | Tecnicamente equivalentes (contêiner sem servidor, escala automática). A AWS foi escolhida pela região em São Paulo, pela maturidade em workloads de saúde e pelo ecossistema (MWAA, AMP/AMG) que casa com Airflow e Prometheus/Grafana já usados no projeto. |

## Estimativa de custo mensal

> **Atenção:** valores em USD, **ordens de grandeza aproximadas** para dimensionar a decisão. Não
> são cotação. Preços da `sa-east-1` variam e mudam; **confirmar na AWS Pricing Calculator**
> antes de qualquer compromisso. Nada disso foi implantado.

Premissas: 2 tarefas Fargate de 0,5 vCPU / 1 GB rodando 24x7 (730 h); 1 ALB interno com tráfego
baixo; MWAA no ambiente pequeno (`mw1.small`) 24x7; AMP e AMG com 1 workspace e poucos usuários;
S3 com poucos MB e baixo tráfego; CloudWatch com poucos GB de log por mês; sem NAT Gateway pesado
(endpoints VPC para S3/ECR/CloudWatch).

| Componente | Premissa | Ordem de grandeza (USD/mês) |
|---|---|---|
| ECS Fargate | 2 x (0,5 vCPU, 1 GB) 24x7 | 40 a 80 |
| ALB interno | 1 ALB, baixo volume | 20 a 40 |
| MWAA | ambiente `small` 24x7 (dominante) | 350 a 500 |
| Managed Prometheus | poucas séries, retenção padrão | 5 a 20 |
| Managed Grafana | 1 a 2 usuários (editor/visualizador) | 9 a 20 |
| S3 (+ KMS) | MBs de modelos, versionamento | 1 a 5 |
| ECR | algumas imagens | 1 a 3 |
| CloudWatch Logs | poucos GB/mês | 5 a 20 |
| Secrets Manager | 1 a 2 segredos | 1 |
| Endpoints VPC / transferência | interface endpoints | 20 a 60 |
| **Total aproximado** | | **~450 a 750** |

O MWAA domina o custo; para um retreino semanal, uma alternativa mais barata seria uma tarefa
ECS agendada (EventBridge), ao custo de perder a UI e o histórico de execuções do Airflow. Foi
mantido o MWAA para preservar a mesma DAG do projeto.

## Segurança e LGPD

- **Localização:** todos os componentes em `sa-east-1`; nenhum dado de laudo sai da região.
- **Criptografia:** TLS em trânsito (ALB com certificado ACM; tráfego do hospital por VPN/PrivateLink);
  em repouso com KMS (S3, logs, volumes, Secrets Manager).
- **Rede privada:** sem endereço público; ALB interno, tarefas em subnets privadas, security groups
  só permitem ALB -> API e a origem do hospital -> ALB.
- **Menor privilégio:** task role da API com leitura apenas do prefixo `models/champion/` do bucket;
  role do MWAA com escrita apenas no registro; deploy do GitHub Actions por OIDC com role restrita.
- **Sem PHI em logs:** a API registra método, rota, status, duração, tamanho do texto e request id,
  nunca o conteúdo (garantido por teste automatizado). O modelo não persiste os laudos recebidos.
- **Minimização:** a API recebe só o texto do laudo, sem identificação do paciente; recomenda-se
  que o sistema do hospital envie o texto já sem identificadores diretos.
- **Auditoria:** **CloudTrail** em todas as contas/regiões usadas, com logs imutáveis (S3 com Object
  Lock); alarmes para alterações de IAM, KMS e do bucket de modelos.
- **Retenção:** logs de aplicação com retenção curta (por exemplo 30 a 90 dias); versões de modelo
  mantidas por política de ciclo de vida do S3, preservando as usadas em produção para auditoria.
- **Aviso:** a ferramenta apoia a priorização; não é dispositivo médico nem substitui o radiologista.

## Consequências

- **Positivas:** latência previsível e baixa; operação simples (um serviço sem estado, modelo em
  memória); retreino desacoplado da inferência; conformidade facilitada pela região BR e rede privada;
  a mesma DAG e os mesmos painéis do ambiente local funcionam na nuvem.
- **Negativas:** custo fixo relevante (principalmente MWAA e ALB) mesmo com tráfego baixo; dependência
  de um provedor (mitigada porque tudo é contêiner + S3 + Airflow, portáveis); a variante assíncrona
  (SQS) exigirá mudança de contrato com o sistema do hospital se um dia for necessária.
- **Riscos:** a estimativa de custo é aproximada; o reload do modelo depende de o MWAA alcançar o
  endpoint administrativo (`ADMIN_TOKEN` no Secrets Manager e rota restrita à VPC).

## Ligação com o projeto local

| Componente local (Docker Compose) | Equivalente na AWS |
|---|---|
| Serviço `api` (imagem `api`, uvicorn) | ECS Fargate atrás de ALB interno |
| Imagens construídas pelo CI | ECR |
| Pasta `models/` (`champion/` e `registry/`) | Bucket S3 versionado com KMS |
| Serviço Airflow (DAG de retreino) | MWAA |
| `POST /admin/reload` com `ADMIN_TOKEN` | Mesmo endpoint, token no Secrets Manager |
| Prometheus | Amazon Managed Service for Prometheus |
| Grafana | Amazon Managed Grafana |
| Logs no stdout dos contêineres | CloudWatch Logs |
| `.env` | Secrets Manager e variáveis da task definition |
| GitHub Actions (job `docker`) | GitHub Actions -> ECR -> ECS blue/green |
| Limites `cpus: 1.0` / `memory: 1g` | Tamanho da tarefa Fargate |
