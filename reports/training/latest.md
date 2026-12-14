# Relatório de treino

- Versão: `20261214T170400Z-2c2fdcf3-w3` (onda 3)
- Ruído de rótulos no treino: 0,0%
- Dados: 3728 laudos rotulados de 3851 brutos; 3 rótulos ajustados por conflito; regra de gravidade: sim
- Treino da onda: {'atencao': 1634, 'normal': 1084, 'urgente': 264}
- Holdout: {'atencao': 408, 'normal': 271, 'urgente': 67}

## Validação cruzada agrupada (só treino)

| Candidato | F2 urgente (CV, média ± dp) | Recall urgente | F1 macro | Limiar |
|---|---|---|---|---|
| logreg | 0.750 ± 0.037 | 0.883 | 0.772 | 0.40 |
| linearsvc **(campeão)** | 0.755 ± 0.054 | 0.837 | 0.825 | 0.20 |
| complement_nb | 0.602 ± 0.057 | 0.754 | 0.698 | 0.20 |
| random_forest | 0.694 ± 0.043 | 0.773 | 0.764 | 0.30 |
| baseline_rules | 0.546 ± 0.013 | 0.951 | 0.562 | 0.50 |

## Holdout (uma única avaliação) - campeão `linearsvc`

- F2 urgente: 74,5% (IC 95%: 66,2% a 81,3%)
- Recall urgente: 82,1% (IC 95%: 72,7% a 90,2%)
- Precisão urgente: 54,5%
- F1 macro: 82,8%; acurácia: 88,1%
- Urgente previsto como normal: 0,0%
- Matriz de confusão (normal, atencao, urgente): [[256, 15, 0], [16, 346, 46], [0, 12, 55]]

## Holdout - baseline de regras (referência)

- F2 urgente: 59,0% (IC 95%: 51,2% a 65,2%)
- Recall urgente: 97,0% (IC 95%: 92,2% a 100,0%)
- Urgente previsto como normal: 0,0%
