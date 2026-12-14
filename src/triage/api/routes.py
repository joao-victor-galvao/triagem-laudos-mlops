"""Endpoints da API."""

import logging
import secrets
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request

from triage.api.errors import VALIDATION_CODE, ApiError
from triage.api.metrics import ApiMetrics
from triage.api.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    ReloadResponse,
)
from triage.config import ADMIN_TOKEN_HEADER, Settings
from triage.inference.manager import ModelManager
from triage.inference.predictor import Predictor

logger = logging.getLogger(__name__)

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000
LATENCY_DECIMALS = 3

router = APIRouter()

_ERRORS: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Entrada inválida."},
    503: {"model": ErrorResponse, "description": "Modelo indisponível."},
}


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _manager(request: Request) -> ModelManager:
    manager: ModelManager = request.app.state.manager
    return manager


def _metrics(request: Request) -> ApiMetrics:
    metrics: ApiMetrics = request.app.state.metrics
    return metrics


SettingsDep = Annotated[Settings, Depends(_settings)]
ManagerDep = Annotated[ModelManager, Depends(_manager)]


def _require_predictor(manager: ModelManager) -> Predictor:
    predictor = manager.predictor
    if predictor is None:
        raise ApiError(503, "model_unavailable", "Modelo não carregado.")
    return predictor


def _check_limits(texts: list[str], settings: Settings, *, field: str) -> None:
    """Aplica os limites configurados (que só podem ser mais estritos que os do schema)."""
    if len(texts) > settings.max_batch:
        raise ApiError(422, VALIDATION_CODE, f"{field}: no máximo {settings.max_batch} laudos")
    if any(len(text) > settings.max_text_chars for text in texts):
        raise ApiError(
            422, VALIDATION_CODE, f"{field}: no máximo {settings.max_text_chars} caracteres"
        )


def _timed_predict(
    predictor: Predictor, texts: list[str], metrics: ApiMetrics, endpoint: str
) -> tuple[list[Any], float]:
    """Classifica e registra tempo do modelo, tamanho dos textos e classes previstas."""
    started = time.perf_counter_ns()
    predictions = predictor.predict(texts)
    elapsed_ns = time.perf_counter_ns() - started
    metrics.observe_inference(predictor.backend, endpoint, elapsed_ns / NS_PER_S)
    metrics.observe_texts(texts)
    metrics.observe_predictions(predictions)
    return predictions, round(elapsed_ns / NS_PER_MS, LATENCY_DECIMALS)


@router.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Predição"],
    summary="Classifica um laudo",
    description=(
        "Recebe o texto de um laudo de raio-X de tórax (em inglês) e devolve a classe de "
        "urgência (`normal`, `atencao` ou `urgente`), as probabilidades, o limiar de urgente "
        "do modelo em uso e o tempo de inferência. O texto do laudo nunca é registrado em log."
    ),
    responses=_ERRORS,
)
def predict(
    body: PredictRequest, request: Request, manager: ManagerDep, settings: SettingsDep
) -> PredictResponse:
    """Classifica um único laudo."""
    predictor = _require_predictor(manager)
    _check_limits([body.text], settings, field="text")
    request.state.text_chars = len(body.text)
    (prediction,), latency_ms = _timed_predict(predictor, [body.text], _metrics(request), "predict")
    item = PredictionItem.build(prediction.label, prediction.probabilities)
    return PredictResponse(
        **item.model_dump(),
        urgent_threshold=float(predictor.metadata["threshold"]),
        model_version=predictor.version,
        backend=predictor.backend,
        latency_ms=latency_ms,
    )


@router.post(
    "/predict/batch",
    response_model=BatchResponse,
    tags=["Predição"],
    summary="Classifica vários laudos de uma vez",
    description=(
        "Classifica de 1 a 64 laudos numa única chamada vetorizada (mais eficiente que "
        "chamadas individuais). A ordem das respostas é a ordem dos laudos enviados."
    ),
    responses=_ERRORS,
)
def predict_batch(
    body: BatchRequest, request: Request, manager: ManagerDep, settings: SettingsDep
) -> BatchResponse:
    """Classifica um lote de laudos."""
    predictor = _require_predictor(manager)
    _check_limits(body.texts, settings, field="texts")
    request.state.text_chars = sum(len(text) for text in body.texts)
    predictions, latency_ms = _timed_predict(
        predictor, body.texts, _metrics(request), "predict_batch"
    )
    return BatchResponse(
        predictions=[PredictionItem.build(p.label, p.probabilities) for p in predictions],
        model_version=predictor.version,
        backend=predictor.backend,
        latency_ms=latency_ms,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Operação"],
    summary="Liveness",
    description="Indica que o processo está vivo. Não toca no modelo.",
)
def health() -> HealthResponse:
    """Liveness."""
    return HealthResponse(status="ok")


@router.get(
    "/ready",
    response_model=ReadyResponse,
    tags=["Operação"],
    summary="Readiness",
    description="200 com a versão do modelo se há modelo carregado; 503 caso contrário.",
    responses={503: {"model": ErrorResponse, "description": "Modelo não carregado."}},
)
def ready(manager: ManagerDep) -> ReadyResponse:
    """Readiness."""
    predictor = _require_predictor(manager)
    return ReadyResponse(status="ready", model_version=predictor.version)


@router.get(
    "/model",
    response_model=ModelInfo,
    tags=["Operação"],
    summary="Informações do modelo em uso",
    description=(
        "Versão, candidato, onda de dados, data de treino, limiar de urgente, classes, "
        "backend e métricas do holdout (com intervalo de confiança de 95%)."
    ),
    responses={503: {"model": ErrorResponse, "description": "Modelo não carregado."}},
)
def model_info(manager: ManagerDep) -> ModelInfo:
    """Metadados do campeão em uso."""
    predictor = _require_predictor(manager)
    meta = predictor.metadata
    return ModelInfo(
        version=predictor.version,
        candidate=str(meta["candidate"]),
        wave=int(meta["wave"]),
        created_at=str(meta["created_at"]),
        urgent_threshold=float(meta["threshold"]),
        classes=[str(c) for c in meta["classes"]],
        backend=predictor.backend,
        holdout_metrics=meta["holdout_metrics"],
    )


@router.post(
    "/admin/reload",
    response_model=ReloadResponse,
    tags=["Administração"],
    summary="Recarrega o modelo campeão",
    description=(
        f"Recarrega o campeão do disco sem derrubar o serviço (a troca é atômica; se o novo "
        f"modelo falhar, o anterior continua em uso). Exige o header `{ADMIN_TOKEN_HEADER}`. "
        "Se `ADMIN_TOKEN` não estiver configurado, o endpoint fica desabilitado (403)."
    ),
    responses={
        401: {"model": ErrorResponse, "description": "Token inválido."},
        403: {"model": ErrorResponse, "description": "Endpoint desabilitado."},
    },
)
def reload_model(
    request: Request,
    manager: ManagerDep,
    settings: SettingsDep,
    token: Annotated[str | None, Header(alias=ADMIN_TOKEN_HEADER)] = None,
) -> ReloadResponse:
    """Recarrega o campeão."""
    expected = settings.admin_token.get_secret_value() if settings.admin_token else ""
    if not expected:
        raise ApiError(403, "admin_disabled", "Endpoint desabilitado.")
    if token is None or not secrets.compare_digest(token.encode(), expected.encode()):
        raise ApiError(401, "invalid_token", "Token administrativo inválido.")
    metrics = _metrics(request)
    try:
        previous, current = manager.reload()
    except Exception as exc:
        metrics.record_reload(success=False)
        logger.error("Falha ao recarregar o modelo: %s", type(exc).__name__)
        raise ApiError(
            500, "reload_failed", "Falha ao recarregar; a versão anterior segue em uso."
        ) from exc
    metrics.record_reload(success=True)
    if manager.predictor:
        metrics.set_model(manager.predictor)
    return ReloadResponse(previous_version=previous, current_version=current)
