"""Escolha do backend de inferência."""

import logging
from pathlib import Path

from triage.config import ONNX_FILENAME, ModelBackend
from triage.inference.onnx_predictor import OnnxPredictor
from triage.inference.predictor import Predictor
from triage.inference.sklearn_predictor import SklearnPredictor

logger = logging.getLogger(__name__)


def load_predictor(champion_dir: Path, backend: ModelBackend) -> Predictor:
    """Carrega o preditor do backend pedido.

    Com ``backend="onnx"`` e ``model.onnx`` presente, devolve o :class:`OnnxPredictor`. Se o
    arquivo não existir, cai para scikit-learn com um aviso explícito (a API continua de pé).
    O ``backend`` do preditor devolvido é sempre o efetivamente usado.
    """
    if backend == "onnx":
        if (champion_dir / ONNX_FILENAME).is_file():
            return OnnxPredictor.from_dir(champion_dir)
        logger.warning(
            "Backend 'onnx' pedido, mas %s não existe em %s; usando 'sklearn'.",
            ONNX_FILENAME,
            champion_dir,
        )
    return SklearnPredictor.from_dir(champion_dir)
