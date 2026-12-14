"""Erros padronizados: ``{"error": {"code", "message", "request_id"}}``."""

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from triage.api.responses import OrjsonResponse
from triage.config import REQUEST_ID_HEADER

logger = logging.getLogger(__name__)

UNKNOWN_REQUEST_ID = "-"
VALIDATION_CODE = "validation_error"


class ApiError(Exception):
    """Erro de negócio com status, código estável e mensagem em PT-BR."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        """Guarda status HTTP, código de máquina e mensagem para o cliente."""
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def error_response(status_code: int, code: str, message: str, request_id: str) -> OrjsonResponse:
    """Resposta JSON no formato padrão de erro."""
    return OrjsonResponse(
        {"error": {"code": code, "message": message, "request_id": request_id}},
        status_code=status_code,
        headers={REQUEST_ID_HEADER: request_id},
    )


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", UNKNOWN_REQUEST_ID))


def _api_error_handler(request: Request, exc: Exception) -> OrjsonResponse:
    assert isinstance(exc, ApiError)
    return error_response(exc.status_code, exc.code, exc.message, _request_id(request))


def _validation_handler(request: Request, exc: Exception) -> OrjsonResponse:
    assert isinstance(exc, RequestValidationError)
    # Só local e mensagem: o `input` do erro contém o texto do laudo e nunca é devolvido.
    parts = [
        f"{'.'.join(str(p) for p in err['loc'] if p != 'body')}: {err['msg']}"
        for err in exc.errors()
    ]
    return error_response(422, VALIDATION_CODE, "; ".join(parts), _request_id(request))


def _http_handler(request: Request, exc: Exception) -> OrjsonResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = HTTPStatus(exc.status_code).phrase.lower().replace(" ", "_")
    return error_response(exc.status_code, code, str(exc.detail), _request_id(request))


def register_error_handlers(app: FastAPI) -> None:
    """Instala os handlers de erro padronizados."""
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_handler)
