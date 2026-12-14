# Roteiro do vídeo STAR (até 5 minutos)

Roteiro cronometrado para gravar o vídeo da entrega, no formato **S**ituação, **T**arefa, **A**ção,
**R**esultado. Soma dos blocos: **4:40** (folga de 20 s para respirar e para um tropeço; o limite do
enunciado é 5:00). A fala sugerida tem ~2,5 palavras por segundo: ajuste às suas palavras, mas respeite o
tempo de cada bloco. Gravar em tela única, com o terminal e o navegador já nas abas listadas abaixo.

## Visão geral

| Tempo | Bloco | Duração | Na tela |
|---|---|---:|---|
| 0:00 a 0:25 | **S** Situação | 0:25 | README, "Resumo em 5 linhas" |
| 0:25 a 0:50 | **T** Tarefa | 0:25 | README, "Problema e contexto" e requisitos; dispara a DAG (terminal) |
| 0:50 a 1:15 | **A1** Arquitetura | 0:25 | README, diagramas Mermaid e "tempo real ou batch" |
| 1:15 a 1:40 | **A2** Dados, rótulo e modelo | 0:25 | README, "Dados e rotulagem" e "Modelo e avaliação" |
| 1:40 a 2:05 | **A3** Otimização ONNX | 0:25 | README, tabela de latência e `comparison.png` |
| 2:05 a 2:30 | **A4** CI/CD | 0:25 | GitHub, aba Actions (CI verde) e README, tabela de CI/CD |
| 2:30 a 3:10 | **A5** Airflow | 0:40 | UI do Airflow, grafo da DAG e `airflow_demo.md` |
| 3:10 a 3:50 | **R1** Demonstração ao vivo | 0:40 | Grafana com carga; versão do modelo muda |
| 3:50 a 4:15 | **R2** Avaliação do dataset | 0:25 | `docs/avaliacao_dataset.md`, tabela de critérios |
| 4:15 a 4:40 | **R3** Lições e encerramento | 0:25 | README ou rosto/slide final |

## Antes de gravar

### Checklist (faça nesta ordem)

- [ ] `git status` limpo e na `main` atualizada; `models/champion` na **onda 1**
      (`git checkout -- models/champion` se necessário).
- [ ] `.env` preenchido (`ADMIN_TOKEN`, `AIRFLOW_ADMIN_PASSWORD`, `KAGGLE_DIR` ou dados em `data/raw/`).
- [ ] Stack de pé: `docker compose --profile airflow up -d --build` (API, Prometheus, Grafana, Postgres e
      Airflow). Confirme: <http://localhost:8000/ready>, <http://localhost:3000>, <http://localhost:8080>.
- [ ] `curl -s http://localhost:8000/model` mostra a versão `...-w1` (campeão versionado, backend `onnx`).
- [ ] **Carga rodando** durante toda a gravação, com folga: `scripts/load_test.sh --duration 900` (15 min).
      Deixe-a ligada 2 minutos antes de gravar para os painéis já terem histórico.
- [ ] **Ensaio da DAG:** dispare uma onda 2 antes e **cronometre** quanto leva até `success`. Depois
      restaure o campeão (`git checkout -- models/champion` e `POST /admin/reload`) e confira que voltou a `...-w1`.
      Use esse tempo para decidir quando disparar a DAG durante a gravação (ver "Dica de timing").
- [ ] DAG `triage_training` **despausada**, nenhuma run em andamento; terminal pronto com o comando de disparo
      (abaixo) **sem executar**.
- [ ] Abas do navegador na ordem de uso (zoom ~125% para legibilidade):
  1. README no GitHub (seções Resumo, Arquitetura, decisão tempo real x batch, Dados, Modelo, Latência)
  2. GitHub, aba **Actions** (última run da `main` verde)
  3. Airflow (UI, DAG `triage_training`, aba Graph)
  4. Grafana, dashboard `triage-api` (intervalo "Last 15 minutes", atualização a cada 5 s)
  5. `docs/avaliacao_dataset.md` no GitHub (tabela de critérios da seção 2)
  6. Prometheus, `/alerts` (reserva)
- [ ] Terminal com fonte grande, uma aba, no diretório do projeto, com o comando de disparo digitado.
- [ ] Notificações do sistema desligadas, janelas e abas sem dados pessoais, microfone testado.
- [ ] Gravador configurado em 1080p, áudio do microfone, sem cursor piscando em campos de senha.

### Comando de disparo da DAG (não execute até o momento certo)

```bash
docker compose --profile airflow exec airflow-scheduler \
  airflow dags trigger triage_training --conf '{"wave": 2, "label_noise": 0.0}'
```

### Dica de timing

A run da onda 2 precisa terminar (e a API recarregar) **antes de 3:10**, para o painel "Modelo em
produção" mudar ao vivo em R1. Dispare o comando durante o bloco T (por volta de 0:40) e não mexa mais nele.
Se o seu ensaio mostrou que a run leva mais que ~2:30, dispare **antes** de começar a gravação e comece a
falar logo em seguida; se leva menos, dispare mais tarde. O gate pode recusar a onda 2 (as diferenças de F2
estão dentro do IC); nesse caso o campeão **não muda** e vale o Plano B (abaixo), que é igualmente um
resultado legítimo de mostrar.

## Roteiro por bloco

### S: Situação (0:00 a 0:25)

**Tela:** README no topo, seção "Resumo em 5 linhas".

**Fala sugerida:**
> "Num hospital, o radiologista recebe uma fila de laudos de raio-X de tórax. Se um caso urgente, como um
> pneumotórax ou um derrame volumoso, espera horas atrás de casos normais, o paciente paga o preço. Este
> projeto é uma API que lê o texto do laudo e classifica em normal, atenção ou urgente, para reordenar a
> fila. É apoio à decisão: não substitui o médico."

### T: Tarefa (0:25 a 0:50)

**Tela:** README, "Problema e contexto". No terminal, **execute o comando de disparo da DAG** por volta de 0:40
(depois volte ao README).

**Fala sugerida:**
> "A tarefa era levar um modelo de classificação a produção com o ciclo MLOps completo: uma API com
> latência baixa, CI/CD, retreino orquestrado com portão de qualidade, e monitoramento. A métrica principal é
> o F2 da classe urgente, porque deixar um urgente passar como normal custa muito mais que um falso alarme."

### A1: Arquitetura (0:50 a 1:15)

**Tela:** README, diagrama local; role até "Decisão de arquitetura em nuvem: tempo real ou batch" (tabela).

**Fala sugerida:**
> "A arquitetura local roda em Docker Compose: a API FastAPI com ONNX Runtime, Prometheus e Grafana, e o
> Airflow para o retreino. Em nuvem, a proposta é AWS em São Paulo, por causa da LGPD: Fargate, S3 e MWAA. A
> decisão central: a inferência é em tempo real, porque a triagem só vale se sinalizar o urgente quando o laudo
> é emitido; já o retreino é em batch, semanal."

### A2: Dados, rótulo e modelo (1:15 a 1:40)

**Tela:** README, "Dados e rotulagem" (tabela de regra) e "Modelo e avaliação" (tabela de candidatos e holdout).

**Fala sugerida:**
> "Os dados são laudos públicos da Indiana University. O rótulo vem do MeSH, com uma regra de gravidade: um
> derrame pequeno, por exemplo, vira atenção, não urgente. Comparei quatro modelos e um baseline de regras;
> a regressão logística ganhou, com F2 urgente de 72,7%, 13,7 pontos acima do baseline, e nenhum urgente
> previsto como normal no holdout. O intervalo de confiança é largo, e eu mostro isso."

### A3: Otimização com ONNX (1:40 a 2:05)

**Tela:** README, tabela "Principal" da seção de ONNX; opcionalmente `reports/latency/comparison.png`.

**Fala sugerida:**
> "Para a latência, converti o modelo para ONNX, com teste de paridade obrigatório: 100% de concordância. No
> modelo puro o ganho é de seis vezes, mas no serviço, via HTTP, é de 1,3 vez, porque o resto é FastAPI e
> rede. O p95 é de 2,3 milissegundos, contra a meta de 50. A quantização não ajudou e eu documentei isso."

### A4: CI/CD (2:05 a 2:30)

**Tela:** GitHub, aba Actions com a última run verde (jobs expandidos); depois a tabela "CI/CD" do README.

**Fala sugerida:**
> "O CI roda lint, tipos, testes com cobertura mínima de 85%, paridade do ONNX, validação da DAG e do
> Prometheus, e um smoke test do contêiner. O CD publica a imagem no GitHub Container Registry a cada merge
> na main. Tudo bloqueia o merge se falhar."

### A5: Airflow (2:30 a 3:10)

**Tela:** UI do Airflow, DAG `triage_training`, aba Graph (run da onda 2 em andamento ou concluída); depois
`reports/airflow_demo.md` (tabela das três execuções).

**Fala sugerida:**
> "O retreino é uma DAG do Airflow: ingere, valida, treina, avalia, exporta o ONNX e passa por um quality gate.
> O gate só promove se o F2 urgente não piorar, o erro grave não aumentar e a paridade passar. Para provar que
> ele protege, injetei 30% de ruído nos rótulos de uma onda: o gate recusou o modelo pior e manteve o campeão.
> Quando aprova, a DAG recarrega a API sem derrubá-la."

### R1: Demonstração ao vivo (3:10 a 3:50)

**Tela:** Grafana (`triage-api`) com a carga rodando; painéis de requisições por segundo, latência p95 com a
linha do SLO, % de urgentes, e **"Modelo em produção"**.

**Fala sugerida:**
> "Aqui está a carga de 20 requisições por segundo. A latência p95 fica bem abaixo da linha de 50
> milissegundos, e a taxa de erro é praticamente zero. Olhem o painel de modelo em produção: a DAG acabou de
> promover a nova versão e a API recarregou sem reiniciar; a versão mudou de w1 para w2 ao vivo."

(Se o gate recusou ou a run não terminou, use o Plano B abaixo.)

### R2: Avaliação crítica do dataset (3:50 a 4:15)

**Tela:** `docs/avaliacao_dataset.md`, seção 2 (tabela de critérios) e, se der tempo, a curva de aprendizado.

**Fala sugerida:**
> "Fiz uma avaliação crítica do dataset, e o veredito é honesto: serviu para o ciclo MLOps, mas é incipiente
> para uso clínico. São só 67 urgentes no holdout, então o recall tem piso de 77%. O rótulo tem concordância
> moderada com um segundo rotulador, e numa revisão manual de 60 casos, estimei 6,7% de ruído, com intervalo
> de 3 a 15%. É um exame, em inglês, de uma instituição."

### R3: Lições e encerramento (4:15 a 4:40)

**Tela:** README (seção "Adequação do dataset e limitações") ou slide final com o link do repositório.

**Fala sugerida:**
> "Três lições. Primeira: medir com honestidade, com intervalo de confiança, vale mais que um número bonito.
> Segunda: o ganho do ONNX no modelo não é o ganho no serviço. Terceira: o portão de qualidade é o que torna
> o retreino seguro. Com mais tempo, eu trocaria a revisão por radiologistas e testaria dados em português.
> O código, a documentação e a avaliação estão no repositório. Obrigado."

## Plano B (se algo falhar ao vivo)

| Falha | O que fazer |
|---|---|
| A DAG não terminou até ~3:10 | Mostre o Graph com a run em andamento, diga "esta run leva mais alguns minutos" e abra `reports/airflow_demo.md` (tabela das runs reais: promovida, **recusada** com ruído, promovida). Em R1, mostre o painel "Modelo em produção" e cite a evidência. |
| O gate recusou a onda 2 | É um resultado válido: diga que o gate funcionou (F2 dentro do IC, sem ganho claro) e que o campeão foi mantido; mostre `reports/gate/` ou o motivo na UI. Se quiser mostrar a promoção, use uma das runs registradas em `airflow_demo.md`. |
| Airflow não sobe ou a UI trava | Use capturas das runs em `reports/airflow_demo.md` e o relatório do gate; fale por cima do texto. Se possível, grave esta parte **antes**, com a UI saudável. |
| Grafana vazio | Confirme a carga (`scripts/load_test.sh`), espere 30 s e ajuste o intervalo para "Last 5 minutes". Reserva: Prometheus em `/graph` com `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{route="/predict"}[1m])))`, ou a captura `docs/imagens/grafana-dashboard.png`. |
| API fora do ar | `docker compose up -d api`; se persistir, `docker compose logs api`. Reserva: `reports/latency/comparison.md`. |
| Estourou o tempo | Corte A4 (CI/CD) para 15 s e A3 para 20 s; a regra é priorizar a demonstração ao vivo (R1) e a avaliação do dataset (R2). |
| Errou a fala | Continue; se for grave, regrave só o bloco (cada bloco tem tempo e tela próprios) e emende na edição. |

## Depois de gravar

```bash
git checkout -- models/champion                                              # volta ao campeão da onda 1
curl -s -X POST http://localhost:8000/admin/reload -H "X-Admin-Token: $ADMIN_TOKEN"
docker compose --profile airflow down
git status                                                                   # deve estar limpo
```
