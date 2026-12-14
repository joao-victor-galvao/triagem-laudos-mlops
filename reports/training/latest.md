# Relatório de treino

- Versão: `20261214T154510Z-2c2fdcf3-w1` (onda 1)
- Dados: 3728 laudos rotulados de 3851 brutos; 3 rótulos ajustados por conflito; regra de gravidade: sim
- Treino da onda: {'atencao': 817, 'normal': 544, 'urgente': 132}
- Holdout: {'atencao': 408, 'normal': 271, 'urgente': 67}

## Validação cruzada agrupada (só treino)

| Candidato | F2 urgente (CV, média ± dp) | Recall urgente | F1 macro | Limiar |
|---|---|---|---|---|
| logreg **(campeão)** | 0.728 ± 0.052 | 0.856 | 0.728 | 0.40 |
| linearsvc | 0.712 ± 0.038 | 0.848 | 0.748 | 0.15 |
| complement_nb | 0.585 ± 0.045 | 0.765 | 0.645 | 0.20 |
| random_forest | 0.704 ± 0.032 | 0.826 | 0.710 | 0.25 |
| baseline_rules | 0.573 ± 0.028 | 0.985 | 0.575 | 0.50 |

## Holdout (uma única avaliação) - campeão `logreg`

- F2 urgente: 72,7% (IC 95%: 64,6% a 79,2%)
- Recall urgente: 86,6% (IC 95%: 77,3% a 93,7%)
- Precisão urgente: 44,3%
- F1 macro: 70,3%; acurácia: 73,6%
- Urgente previsto como normal: 0,0%
- Matriz de confusão (normal, atencao, urgente): [[203, 68, 0], [47, 288, 73], [0, 9, 58]]

## Holdout - baseline de regras (referência)

- F2 urgente: 59,0% (IC 95%: 51,2% a 65,2%)
- Recall urgente: 97,0% (IC 95%: 92,2% a 100,0%)
- Urgente previsto como normal: 0,0%
