"""Escolha do backend de inferência."""

import logging
from pathlib import Path

from triage.config import ONNX_FILENAME, ModelBackend
from triage.inference.predictor import Predictor
from triage.inference.sklearn_predictor import SklearnPredictor

logger = logging.getLogger(__name__)


def load_predictor(champion_dir: Path, backend: ModelBackend) -> Predictor:
    """Carrega o preditor do backend pedido.

    O backend ONNX só existe a partir da Etapa 4: se for pedido, cai para scikit-learn com um
    aviso explícito (``model.onnx`` ausente ou preditor ainda não implementado). O ``backend``
    do preditor devolvido é sempre o efetivamente usado.
    """
    if backend == "onnx":
        logger.warning(
            "Backend 'onnx' pedido, mas ainda não há preditor ONNX (%s em %s: %s); "
            "usando 'sklearn'.",
            ONNX_FILENAME,
            champion_dir,
            "presente" if (champion_dir / ONNX_FILENAME).is_file() else "ausente",
        )
    return SklearnPredictor.from_dir(champion_dir)
