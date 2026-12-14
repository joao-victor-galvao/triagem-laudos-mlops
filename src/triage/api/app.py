"""Fábrica da aplicação FastAPI."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from triage.api.errors import register_error_handlers
from triage.api.metrics import ApiMetrics
from triage.api.middleware import RequestContextMiddleware
from triage.api.responses import OrjsonResponse
from triage.api.routes import router
from triage.config import API_TITLE, METRICS_PATH, Settings, get_settings
from triage.inference.factory import load_predictor
from triage.inference.manager import ModelManager

logger = logging.getLogger(__name__)

API_DESCRIPTION = (
    "Triagem de urgência de laudos de raio-X de tórax: classifica cada laudo em `normal`, "
    "`atencao` ou `urgente`. Projeto acadêmico (Tech Challenge Fase 3, FIAP); "
    "**não é dispositivo médico** e não substitui a avaliação de um radiologista."
)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Cria a aplicação: carrega o modelo e aquece na subida (``lifespan``)."""
    settings = settings or get_settings()
    metrics = ApiMetrics()
    manager = ModelManager(lambda: load_predictor(settings.champion_path, settings.model_backend))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            predictor = manager.load()
            manager.warmup(settings.api_warmup_requests)
            metrics.set_model(predictor)
            logger.info("Modelo %s pronto (backend %s).", predictor.version, predictor.backend)
        except Exception as exc:
            # Sobe mesmo assim: /health responde e /ready devolve 503 até haver um campeão.
            logger.error("Falha ao carregar o modelo: %s", type(exc).__name__)
        yield

    app = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version="0.1.0",
        default_response_class=OrjsonResponse,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.manager = manager
    app.state.metrics = metrics
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    register_error_handlers(app)
    app.include_router(router)

    @app.get(METRICS_PATH, include_in_schema=False)
    def prometheus_metrics() -> Response:
        """Exposição das métricas no formato do Prometheus (fora do schema OpenAPI)."""
        return Response(content=metrics.render(), media_type=metrics.content_type)

    return app
