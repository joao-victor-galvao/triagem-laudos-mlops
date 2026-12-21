# Script da apresentação (vídeo STAR, até 5 minutos)

Roteiro para gravar o vídeo de entrega no formato STAR: **S**ituação, **T**arefa, **A**ção e
**R**esultado. A fala completa soma cerca de **4:30**, o que deixa 30 segundos de margem para o limite de
5 minutos.

A fala está escrita para ser lida em voz alta, num ritmo calmo (umas 140 palavras por minuto). Não
precisa decorar palavra por palavra: o que importa é a ideia de cada bloco e o tempo.

## Mapa da gravação

| Tempo | Bloco | Duração | O que aparece na tela |
|---|---|---:|---|
| 0:00 | **S** · O problema | 0:25 | README no topo, com o quadro de resultados |
| 0:25 | **T** · O que foi pedido | 0:20 | README, sumário. Disparar a DAG no terminal |
| 0:45 | **A1** · Arquitetura e decisão de nuvem | 0:30 | Diagramas e tabela "Tempo real ou batch" |
| 1:15 | **A2** · Dados, rótulo e modelo | 0:30 | Tabela de regras de rótulo e tabela do holdout |
| 1:45 | **A3** · Latência e ONNX | 0:30 | Tabela de latência e gráfico de barras |
| 2:15 | **A4** · CI/CD | 0:20 | GitHub, aba Actions, com um run verde aberto |
| 2:35 | **A5** · Retreino com Airflow | 0:35 | UI do Airflow, grafo da DAG |
| 3:10 | **R1** · Demonstração no Grafana | 0:35 | Dashboard com carga; painel "Modelo em produção" |
| 3:45 | **R2** · O dataset serviu? | 0:25 | `docs/avaliacao_dataset.md`, tabela de critérios |
| 4:10 | **R3** · O que aprendi | 0:20 | README, rolando até o fim, ou tela com o link do repositório |
| **4:30** | fim | | |

## Preparação (uns 20 minutos antes)

1. **Repositório limpo.** Na pasta do projeto, `git status` sem alterações e `git pull` na `main`. Se o
   campeão tiver mudado por algum teste: `git checkout -- models/champion`.
2. **Subir tudo:**

   ```bash
   docker compose --profile airflow up -d --build
   ```

   Confira que respondem: <http://localhost:8000/ready>, <http://localhost:3000> e
   <http://localhost:8080>.
3. **Campeão da onda 1 em produção:** `curl -s http://localhost:8000/model` deve mostrar uma versão
   terminada em `-w1` e `"backend":"onnx"`. Se não mostrar, restaure e recarregue:

   ```bash
   git checkout -- models/champion
   curl -s -X POST http://localhost:8000/admin/reload -H "X-Admin-Token: <seu ADMIN_TOKEN>"
   ```

4. **Ensaio da DAG.** Dispare uma vez a onda 2 (comando abaixo) e cronometre até o status `success` em
   `airflow dags list-runs triage_training`. Depois restaure o campeão como no passo 3. Esse tempo diz quando
   disparar durante a gravação.
5. **Carga ligada.** Deixe rodando durante toda a gravação e comece 2 minutos antes, para os gráficos já
   terem histórico:

   ```bash
   scripts/load_test.sh --duration 900
   ```

6. **Abas do navegador, nesta ordem** (zoom em 125% para ficar legível no vídeo):
   1. README no GitHub
   2. GitHub, aba Actions, com o último run da `main` aberto
   3. Airflow, DAG `triage_training`, aba Graph
   4. Grafana, dashboard "Triagem de laudos", intervalo "Last 15 minutes"
   5. `docs/avaliacao_dataset.md` no GitHub
7. **Terminal** com fonte grande, na pasta do projeto, com o comando de disparo já digitado e **sem dar
   Enter**:

   ```bash
   docker compose --profile airflow exec airflow-scheduler airflow dags trigger triage_training --conf '{"wave": 2, "label_noise": 0.0}'
   ```

8. Notificações desligadas, nenhuma aba com dado pessoal, microfone testado, gravação em 1080p.

**Quando disparar a DAG.** A execução precisa terminar antes de 3:10, quando o Grafana entra em cena. Se no
ensaio ela levou até 2 minutos e meio, dê Enter no bloco T, por volta de 0:35. Se levou mais, dispare um
pouco antes de começar a gravar.

## Fala

### S · O problema (0:00 a 0:25)

**Tela:** README no topo, mostrando o quadro de resultados.

> Num hospital, os laudos de raio-X chegam em fila. Se um pneumotórax fica horas atrás de exames normais,
> quem paga é o paciente. Este projeto é uma API que lê o texto do laudo e classifica em normal, atenção ou
> urgente, para os casos graves subirem na fila. É um apoio à decisão: não substitui o médico.

### T · O que foi pedido (0:25 a 0:45)

**Tela:** README, sumário. Por volta de 0:35, vá ao terminal e dê Enter no comando da DAG; volte ao
README.

> O desafio era colocar esse modelo em produção com o ciclo completo de MLOps: API em Docker, CI/CD,
> retreino orquestrado no Airflow, monitoramento e otimização de latência. Acabei de disparar um retreino
> e daqui a pouco a gente vê o resultado dele.

### A1 · Arquitetura e decisão de nuvem (0:45 a 1:15)

**Tela:** o primeiro diagrama; depois role até a tabela "Tempo real ou batch".

> Localmente tudo roda em Docker Compose: a API em FastAPI, Prometheus e Grafana, e o Airflow num perfil
> separado. Para a nuvem, a proposta é AWS em São Paulo, por causa da LGPD. A decisão principal foi
> inferência em tempo real e retreino em batch. A triagem só tem valor se avisar no momento em que o
> laudo sai; um lote noturno chegaria tarde. Já o retreino pode esperar e precisa passar por validação.

### A2 · Dados, rótulo e modelo (1:15 a 1:45)

**Tela:** tabela de regras do rótulo; depois a tabela do holdout.

> Usei laudos públicos da Indiana University. Não existe rótulo de urgência pronto, então eu derivei dos
> termos MeSH, com uma regra de gravidade: um derrame pequeno, por exemplo, conta como atenção. Comparei
> quatro modelos com um baseline de regras, e a regressão logística venceu. A métrica principal é o F2 da
> classe urgente, que pesa mais o recall: 72,7%, quase 14 pontos acima das regras, e nenhum urgente
> classificado como normal.

### A3 · Latência e ONNX (1:45 a 2:15)

**Tela:** tabela de latência do campeão; depois o gráfico de barras.

> A meta era p95 abaixo de 50 milissegundos, e a API já ficava perto de 3. Mesmo assim, converti o modelo
> para ONNX. Só o modelo ficou cinco vezes mais rápido, mas a requisição inteira ganhou 1,3 vez, porque o
> resto do tempo é FastAPI e rede. Na floresta aleatória o ganho passa de cem vezes. E o ONNX decide
> igual ao scikit-learn em 100% dos laudos de teste; isso é checado em todo retreino.

### A4 · CI/CD (2:15 a 2:35)

**Tela:** aba Actions, com os jobs de um run verde visíveis.

> Todo pull request passa por lint, checagem de tipos, testes com cobertura mínima de 85%, paridade do
> ONNX, validação da DAG e do Prometheus, e um teste da imagem Docker. Depois do merge, a imagem é
> publicada automaticamente no GitHub Container Registry.

### A5 · Retreino com Airflow (2:35 a 3:10)

**Tela:** Airflow, aba Graph da DAG, com o run disparado em andamento ou concluído.

> O retreino é esta DAG: ingere os dados, valida, treina, avalia, exporta para ONNX e passa por um portão
> de qualidade. O modelo novo só é promovido se o F2 urgente não cair, se não aumentar o erro grave e se o
> ONNX bater com o original. Para provar que o portão protege, treinei uma vez com 30% dos rótulos
> embaralhados: ele recusou e manteve o campeão. Quando aprova, a DAG recarrega a API sem reiniciar.

### R1 · Demonstração no Grafana (3:10 a 3:45)

**Tela:** dashboard com a carga; aponte para latência, taxa de erro e o painel "Modelo em produção".

> Aqui está a API recebendo vinte requisições por segundo. A latência fica bem abaixo da linha de 50
> milissegundos e não há erro de servidor. E neste painel dá para ver o retreino que disparei no começo:
> a versão em produção mudou da onda 1 para a onda 2, sem derrubar o serviço.

### R2 · O dataset serviu? (3:45 a 4:10)

**Tela:** `docs/avaliacao_dataset.md`, tabela de critérios.

> Antes de treinar, defini critérios para julgar o dataset. Ele serviu para o ciclo de MLOps, mas não
> sustenta afirmação clínica. São só 67 urgentes no teste, o rótulo tem concordância moderada com um
> segundo rotulador, e é um tipo de exame, em inglês, de um único hospital.

### R3 · O que aprendi (4:10 a 4:30)

**Tela:** README rolando até o fim, ou uma tela com o link do repositório.

> Ficam três lições: um intervalo de confiança diz mais que um número bonito; ganho no modelo não é ganho
> no serviço; e é o portão de qualidade que torna o retreino seguro. Está tudo documentado no
> repositório. Obrigado.

## Se algo der errado

| Problema | O que fazer |
|---|---|
| A DAG não terminou até 3:10 | Mostre o grafo com o run em andamento, diga que ele ainda está treinando e mostre a tabela de execuções em `reports/airflow_demo.md`, que tem a promoção e a recusa reais. No Grafana, fale da latência e da taxa de erro. |
| O gate recusou a onda 2 | Também é um resultado válido: o portão funcionou e o campeão ficou. Mostre o motivo na tarefa `quality_gate` ou em `reports/gate/`. |
| O Airflow não sobe | Use `reports/airflow_demo.md` e fale sobre a tabela. Se possível, grave o bloco A5 separado, antes, com a UI funcionando. |
| Grafana sem dados | Confira se a carga está rodando, espere 30 segundos e mude o intervalo para "Last 5 minutes". Último recurso: a imagem `docs/imagens/grafana-dashboard.png`. |
| API fora do ar | `docker compose up -d api` e, se não resolver, `docker compose logs api`. |
| O tempo estourou | Encurte A4 e A3. A demonstração no Grafana e a avaliação do dataset são as partes que mais contam. |
| Errou a fala | Siga em frente. Se foi grave, regrave só aquele bloco e junte na edição. |

## Depois de gravar

```bash
git checkout -- models/champion       # volta ao campeão da onda 1
docker compose --profile airflow down
git status                            # deve continuar limpo
```
