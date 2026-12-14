# Demonstração do retreino por ondas (Airflow)

Execução real da DAG `triage_training` (Airflow 3.4.1, `LocalExecutor`, tarefas no venv isolado
`/opt/triage-venv`) com a API no ar, disparada pela CLI dentro do contêiner:

```bash
docker compose --profile airflow exec airflow-scheduler \
  airflow dags trigger triage_training --conf '{"wave": 2, "label_noise": 0.0}'
```

Todas as versões foram medidas no **mesmo holdout** (746 laudos, `split_hash` `374e351a...`), que
nunca entra no treino. O campeão inicial é o da onda 1 (`20261214T154510Z-2c2fdcf3-w1`, regressão
logística), versionado no repositório; como ele foi gerado antes do `split_hash` existir, o gate o
**reavaliou** no holdout atual antes de comparar (F2 urgente 0,7268, igual ao registrado).

| # | Onda | Ruído de rótulos | Estado da run | Versão candidata | Modelo | F2 urgente (holdout) | Recall urgente | Urgente→normal | Decisão | Campeão depois |
|---|---:|---:|---|---|---|---:|---:|---:|---|---|
| 1 | 2 | 0 | success | `20261214T165307Z-2c2fdcf3-w2` | logreg | 0,7305 | 0,8657 | 0,00% | **promovida** (API recarregada) | `...-w2` |
| 2 | 3 | 0,3 | success | `20261214T165949Z-2c2fdcf3-w3` | logreg | 0,7071 | 0,8358 | 0,00% | **recusada** | `...-w2` (mantido) |
| 3 | 3 | 0 | success | `20261214T170400Z-2c2fdcf3-w3` | linearsvc | 0,7453 | 0,8209 | 0,00% | **promovida** (API recarregada) | `...-w3` |

"Estado da run" é o estado da DAG run; na run 2 a tarefa `skip_promotion` executou e `promote` e
`reload_api` ficaram `skipped`, ou seja, o campeão e a API não mudaram. A F2 na validação cruzada
do treino ruidoso foi 0,543 (contra 0,738 e 0,755 nas runs limpas): o ruído degrada o modelo.

## Motivos do gate

**Run 1 (promovida)**
- OK: candidato e campeão medidos no mesmo holdout (split_hash idêntico).
- OK: F2 urgente do candidato 0,7305 >= campeão 0,7268.
- OK: urgente→normal do candidato 0,00% <= campeão 0,00%.
- OK: paridade ONNX: entra na Etapa 4.

**Run 2 (recusada)**
- OK: candidato e campeão medidos no mesmo holdout (split_hash idêntico).
- **FALHA: F2 urgente do candidato 0,7071 >= campeão 0,7305.**
- OK: urgente→normal do candidato 0,00% <= campeão 0,00%.
- OK: paridade ONNX: entra na Etapa 4.

**Run 3 (promovida)**
- OK: candidato e campeão medidos no mesmo holdout (split_hash idêntico).
- OK: F2 urgente do candidato 0,7453 >= campeão 0,7305.
- OK: urgente→normal do candidato 0,00% <= campeão 0,00%.
- OK: paridade ONNX: entra na Etapa 4.

## Verificações na API

`GET /model` retornou a versão `...-w1` antes da run 1, `...-w2` após ela, continuou `...-w2` após a
run 2 (recusada) e `...-w3` após a run 3. A recarga é o `POST /admin/reload` da tarefa `reload_api`.

## Evidências

- `reports/gate/<versão>.json`: decisão, motivos, checagens e métricas de candidato e campeão.
- `reports/training/<versão>.json`: metadados completos (CV, holdout com IC 95%, ruído, `split_hash`).

Observação de rigor: o gate escolhe entre poucas versões usando o holdout, o que gera um viés
otimista pequeno; hiperparâmetros e limiar são escolhidos só na validação cruzada do treino. As
diferenças de F2 entre as ondas estão dentro do IC 95% do holdout (ver os relatórios de treino):
a demonstração prova o mecanismo do gate, não um ganho estatisticamente significativo.

## Validação após ONNX

Uma run da DAG com as novas tarefas (`export_onnx_and_check_parity` entre `evaluate` e `quality_gate`),
disparada com `{"wave": 2, "label_noise": 0.0}`, API (backend `onnx`) no ar.

| Versão | Candidato | F2 urgente (holdout) | Paridade ONNX (746 laudos) | Gate | Promoção e reload |
|---|---|---:|---|---|---|
| `20261214T182641Z-2c2fdcf3-w2` | logreg | 0,7305 (campeão: 0,7268) | concordância de classe 100,00%, max abs dp 1,1e-07 | **aprovado** | promovida; `GET /model` passou a `...-w2` com `backend: onnx` |

Motivos do gate (`reports/gate/20261214T182641Z-2c2fdcf3-w2.json`):

- OK: candidato e campeão medidos no mesmo holdout (split_hash idêntico).
- OK: F2 urgente do candidato 0,7305 >= campeão 0,7268.
- OK: urgente->normal do candidato 0,00% <= campeão 0,00%.
- OK: paridade ONNX: concordância de classe 100,00% (mínimo 99,50%) e diferença máxima de
  probabilidade 1,08e-07 (limite 1e-04) em 746 laudos.

Todas as tarefas terminaram em `success` (`skip_promotion` foi pulada, como esperado). Depois da
run, `models/champion` foi restaurado com `git checkout -- models/champion` e a API recarregada:
`GET /model` voltou a `20261214T154510Z-2c2fdcf3-w1` (onda 1), e o `model.onnx` do campeão é o
versionado no commit `chore(models): ONNX do campeão da onda 1` (mesmo SHA-256).
