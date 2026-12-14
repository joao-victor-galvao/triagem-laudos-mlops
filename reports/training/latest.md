# Relatório de treino

- Versão: `20261214T153518Z-2c2fdcf3-w1` (onda 1)
- Dados: 3728 laudos rotulados de 3851 brutos; 57 rótulos ajustados por conflito; regra de gravidade: sim
- Treino da onda: {'atencao': 840, 'normal': 523, 'urgente': 132}
- Holdout: {'atencao': 420, 'normal': 259, 'urgente': 67}

## Validação cruzada agrupada (só treino)

| Candidato | F2 urgente (CV, média ± dp) | Recall urgente | F1 macro | Limiar |
|---|---|---|---|---|
| logreg **(campeão)** | 0.696 ± 0.078 | 0.765 | 0.762 | 0.45 |
| linearsvc | 0.663 ± 0.083 | 0.795 | 0.748 | 0.15 |
| complement_nb | 0.571 ± 0.089 | 0.659 | 0.696 | 0.25 |
| random_forest | 0.683 ± 0.037 | 0.864 | 0.698 | 0.20 |
| baseline_rules | 0.566 ± 0.012 | 0.977 | 0.570 | 0.50 |

## Holdout (uma única avaliação) - campeão `logreg`

- F2 urgente: 72,9% (IC 95%: 64,0% a 80,2%)
- Recall urgente: 82,1% (IC 95%: 72,1% a 90,4%)
- Precisão urgente: 50,5%
- F1 macro: 73,3%; acurácia: 76,5%
- Urgente previsto como normal: 0,0%
- Matriz de confusão (normal, atencao, urgente): [[232, 27, 0], [82, 284, 54], [0, 12, 55]]

## Holdout - baseline de regras (referência)

- F2 urgente: 59,3% (IC 95%: 51,5% a 65,3%)
- Recall urgente: 97,0% (IC 95%: 92,4% a 100,0%)
- Urgente previsto como normal: 0,0%
