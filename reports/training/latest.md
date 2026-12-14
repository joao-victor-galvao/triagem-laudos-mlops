# Relatório de treino

- Versão: `20261214T182641Z-2c2fdcf3-w2` (onda 2)
- Ruído de rótulos no treino: 0,0%
- Dados: 3728 laudos rotulados de 3851 brutos; 3 rótulos ajustados por conflito; regra de gravidade: sim
- Treino da onda: {'atencao': 1226, 'normal': 813, 'urgente': 198}
- Holdout: {'atencao': 408, 'normal': 271, 'urgente': 67}

## Validação cruzada agrupada (só treino)

| Candidato | F2 urgente (CV, média ± dp) | Recall urgente | F1 macro | Limiar |
|---|---|---|---|---|
| logreg **(campeão)** | 0.738 ± 0.038 | 0.869 | 0.761 | 0.40 |
| linearsvc | 0.737 ± 0.042 | 0.859 | 0.797 | 0.15 |
| complement_nb | 0.591 ± 0.076 | 0.747 | 0.682 | 0.20 |
| random_forest | 0.705 ± 0.045 | 0.833 | 0.744 | 0.25 |
| baseline_rules | 0.549 ± 0.037 | 0.955 | 0.554 | 0.50 |

## Holdout (uma única avaliação) - campeão `logreg`

- F2 urgente: 73,0% (IC 95%: 64,9% a 79,6%)
- Recall urgente: 86,6% (IC 95%: 77,6% a 93,9%)
- Precisão urgente: 45,0%
- F1 macro: 77,9%; acurácia: 83,1%
- Urgente previsto como normal: 0,0%
- Matriz de confusão (normal, atencao, urgente): [[260, 11, 0], [35, 302, 71], [0, 9, 58]]

## Holdout - baseline de regras (referência)

- F2 urgente: 59,0% (IC 95%: 51,2% a 65,2%)
- Recall urgente: 97,0% (IC 95%: 92,2% a 100,0%)
- Urgente previsto como normal: 0,0%

## Paridade ONNX (holdout inteiro)

- Concordância de classe (com o limiar): 100.0000% (0 divergências em 746 laudos)
- Diferença absoluta de probabilidade: máx. 1.08e-07, média 1.67e-08
- Critério (concordância >= 99.5% e máx. < 1e-04): **aprovado**
