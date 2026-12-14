"""Gerenciador do preditor em memória: carga, troca atômica e warm-up."""

import logging
import threading
from collections.abc import Callable

from triage.config import WARMUP_TEXTS
from triage.inference.predictor import Predictor

logger = logging.getLogger(__name__)


class ModelManager:
    """Mantém o preditor atual e permite trocá-lo sem derrubar o serviço."""

    def __init__(self, loader: Callable[[], Predictor]) -> None:
        """``loader`` carrega um preditor novo a partir do campeão em disco."""
        self._loader = loader
        self._lock = threading.Lock()
        self._predictor: Predictor | None = None

    @property
    def predictor(self) -> Predictor | None:
        """Preditor atual, ou ``None`` se ainda não houve carga."""
        return self._predictor

    @property
    def ready(self) -> bool:
        """Verdadeiro se há um modelo carregado."""
        return self._predictor is not None

    def load(self) -> Predictor:
        """Carga inicial (propaga o erro se o campeão não puder ser lido)."""
        predictor = self._loader()
        with self._lock:
            self._predictor = predictor
        return predictor

    def reload(self) -> tuple[str | None, str]:
        """Carrega o campeão novo **antes** de trocar; se falhar, mantém o antigo.

        Returns:
            (versão anterior ou ``None``, versão atual).
        """
        new = self._loader()
        with self._lock:
            previous = self._predictor
            self._predictor = new
        logger.info(
            "Modelo recarregado: %s -> %s.", previous.version if previous else None, new.version
        )
        return (previous.version if previous else None), new.version

    def warmup(self, n: int) -> None:
        """Faz ``n`` chamadas com textos sintéticos fixos para aquecer o modelo."""
        predictor = self._predictor
        if predictor is None or n <= 0:
            return
        for i in range(n):
            predictor.predict([WARMUP_TEXTS[i % len(WARMUP_TEXTS)]])
