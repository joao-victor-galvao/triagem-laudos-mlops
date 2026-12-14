"""Regra de decisão sobre probabilidades, compartilhada por todos os preditores."""

from collections.abc import Sequence

import numpy as np

from triage.labels import Label


def decide(probas: np.ndarray, classes: Sequence[str], urgent_threshold: float) -> list[Label]:
    """Converte probabilidades em rótulos.

    Se P(urgente) >= ``urgent_threshold`` o laudo é urgente; senão vale o argmax entre as
    demais classes. Fica fora do pipeline sklearn para servir também ao preditor ONNX.

    Args:
        probas: matriz (n_amostras, n_classes), colunas na ordem de ``classes``.
        classes: nomes das classes (valores de :class:`Label`).
        urgent_threshold: limiar de P(urgente).
    """
    names = [str(name) for name in classes]
    urgent_idx = names.index(Label.URGENT.value)
    others = [i for i in range(len(names)) if i != urgent_idx]
    best_other = np.asarray(probas)[:, others].argmax(axis=1)
    is_urgent = np.asarray(probas)[:, urgent_idx] >= urgent_threshold
    return [
        Label.URGENT if urgent else Label(names[others[int(pick)]])
        for urgent, pick in zip(is_urgent, best_other, strict=True)
    ]
