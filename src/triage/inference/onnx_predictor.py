"""Preditor baseado no grafo ONNX do campeão (ONNX Runtime, só CPU).

O grafo contém o ``Pipeline`` inteiro (TF-IDF + classificador). A limpeza de texto
(:func:`triage.text.clean_text`) e a regra de decisão (:func:`triage.inference.decision.decide`)
ficam **fora** dele e são as mesmas do preditor scikit-learn.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from triage.config import ONNX_FILENAME, ONNX_INPUT_NAME, ONNX_OUTPUT_NAME
from triage.inference.decision import decide
from triage.inference.predictor import Prediction
from triage.models.registry import load_metadata
from triage.text import clean_text

ORT_ERROR_SEVERITY = 3
"""Só erros do ONNX Runtime vão para o log (avisos de otimização do grafo são ruído)."""


def create_session(path: Path) -> ort.InferenceSession:
    """Sessão do ONNX Runtime para 1 CPU: uma thread, execução sequencial, otimização total."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = ORT_ERROR_SEVERITY
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def onnx_probabilities(session: ort.InferenceSession, cleaned: Sequence[str]) -> np.ndarray:
    """Probabilidades (n, classes) do grafo para textos **já limpos** (colunas em ``classes_``)."""
    if not cleaned:  # o TfIdfVectorizer do ONNX Runtime recusa lote vazio
        return np.empty((0, 0), dtype=np.float64)
    batch = np.asarray(cleaned, dtype=object).reshape(-1, 1)
    (probas,) = session.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: batch})
    return np.asarray(probas, dtype=np.float64)


class OnnxPredictor:
    """Carrega ``model.onnx`` + ``metadata.json`` e classifica laudos em lote."""

    backend = "onnx"

    def __init__(self, session: ort.InferenceSession, metadata: dict[str, Any]) -> None:
        """Guarda a sessão e os metadados (classes, limiar e versão vêm dos metadados)."""
        self._session = session
        self.metadata = metadata
        self.version: str = str(metadata["version"])
        self._threshold = float(metadata["threshold"])
        self._classes = [str(name) for name in metadata["classes"]]

    @classmethod
    def from_dir(cls, champion_dir: Path) -> "OnnxPredictor":
        """Carrega o campeão de um diretório (exige ``model.onnx``)."""
        session = create_session(champion_dir / ONNX_FILENAME)
        return cls(session, load_metadata(champion_dir))

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        """Limpa, calcula as probabilidades de uma vez e aplica a regra de decisão."""
        if not texts:
            return []
        cleaned = [clean_text(text) for text in texts]
        probas = onnx_probabilities(self._session, cleaned)
        labels = decide(probas, self._classes, self._threshold)
        return [
            Prediction(label, dict(zip(self._classes, map(float, row), strict=True)))
            for label, row in zip(labels, probas, strict=True)
        ]
