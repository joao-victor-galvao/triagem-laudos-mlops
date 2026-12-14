"""Preditor baseado no pipeline scikit-learn do campeão."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from triage.data.preprocess import clean_text
from triage.inference.decision import decide
from triage.inference.predictor import Prediction
from triage.models.registry import load_champion


class SklearnPredictor:
    """Carrega ``model.joblib`` + ``metadata.json`` e classifica laudos em lote."""

    backend = "sklearn"

    def __init__(self, model: Any, metadata: dict[str, Any]) -> None:  # noqa: ANN401
        """Guarda o modelo e os metadados (limiar, classes e versão vêm dos metadados)."""
        self._model = model
        self.metadata = metadata
        self.version: str = str(metadata["version"])
        self._threshold = float(metadata["threshold"])
        self._classes = [str(name) for name in model.classes_]

    @classmethod
    def from_dir(cls, champion_dir: Path) -> "SklearnPredictor":
        """Carrega o campeão de um diretório."""
        model, metadata = load_champion(champion_dir)
        return cls(model, metadata)

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        """Limpa, calcula as probabilidades de uma vez e aplica a regra de decisão."""
        cleaned = [clean_text(text) for text in texts]
        probas = self._model.predict_proba(cleaned)
        labels = decide(probas, self._classes, self._threshold)
        return [
            Prediction(label, dict(zip(self._classes, map(float, row), strict=True)))
            for label, row in zip(labels, probas, strict=True)
        ]
