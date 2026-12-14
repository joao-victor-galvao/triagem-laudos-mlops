"""Contrato dos preditores: a API não sabe qual backend está em uso."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from triage.labels import Label


@dataclass(frozen=True)
class Prediction:
    """Resultado da classificação de um laudo."""

    label: Label
    probabilities: dict[str, float]


class Predictor(Protocol):
    """Interface comum aos backends de inferência (sklearn agora, ONNX na Etapa 4)."""

    backend: str
    version: str
    metadata: dict[str, Any]

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        """Classifica os laudos de uma só vez (inferência vetorizada)."""
        ...
