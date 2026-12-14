"""Regra de decisão sobre probabilidades, compartilhada por todos os preditores."""

from collections.abc import Sequence

import numpy as np

from triage.config import DECISION_TOLERANCE
from triage.labels import Label


def decide(probas: np.ndarray, classes: Sequence[str], urgent_threshold: float) -> list[Label]:
    """Converte probabilidades em rótulos.

    Se P(urgente) >= ``urgent_threshold`` o laudo é urgente; senão vale o argmax entre as
    demais classes. Fica fora do pipeline sklearn para servir também ao preditor ONNX.

    As comparações têm a tolerância numérica ``DECISION_TOLERANCE`` (1e-6): florestas produzem
    probabilidades que são frações exatas (k/300) e caem sobre a grade do limiar; em float32
    (ONNX) 0,4 pode virar 0,39999995. Com a tolerância, os dois backends decidem igual nas
    fronteiras e nos empates (o empate vai para a primeira classe, como no ``argmax``).

    Args:
        probas: matriz (n_amostras, n_classes), colunas na ordem de ``classes``.
        classes: nomes das classes (valores de :class:`Label`).
        urgent_threshold: limiar de P(urgente).
    """
    names = [str(name) for name in classes]
    urgent_idx = names.index(Label.URGENT.value)
    others = [i for i in range(len(names)) if i != urgent_idx]
    values = np.asarray(probas, dtype=np.float64)
    other_probas = values[:, others]
    near_best = other_probas >= other_probas.max(axis=1, keepdims=True) - DECISION_TOLERANCE
    best_other = near_best.argmax(axis=1)  # primeira classe dentro da tolerância do máximo
    is_urgent = values[:, urgent_idx] >= urgent_threshold - DECISION_TOLERANCE
    return [
        Label.URGENT if urgent else Label(names[others[int(pick)]])
        for urgent, pick in zip(is_urgent, best_other, strict=True)
    ]
