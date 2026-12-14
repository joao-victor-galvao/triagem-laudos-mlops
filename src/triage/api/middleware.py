"""Middleware ASGI: ``X-Request-ID``, log estruturado por requisição e erro 500 seguro.

O log nunca contém o texto do laudo: só método, rota, status, duração e o tamanho do texto.
"""

import logging
import re
import time
import uuid
from typing import Any

import orjson
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from triage.api.errors import error_response
from triage.config import REQUEST_ID_HEADER, REQUEST_ID_MAX_CHARS

logger = logging.getLogger("triage.api.access")

_VALID_REQUEST_ID = re.compile(rf"^[A-Za-z0-9._-]{{1,{REQUEST_ID_MAX_CHARS}}}$")
_HEADER_BYTES = REQUEST_ID_HEADER.lower().encode("latin-1")
INTERNAL_ERROR_CODE = "internal_error"
INTERNAL_ERROR_MESSAGE = "Erro interno. Informe o request_id ao suporte."
NS_PER_MS = 1_000_000


def _incoming_request_id(scope: Scope) -> str:
    for name, value in scope["headers"]:
        if name == _HEADER_BYTES:
            candidate: str = value.decode("latin-1")
            if _VALID_REQUEST_ID.match(candidate):
                return candidate
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Gera/propaga o request id, mede a duração, registra o log e converte exceções em 500."""

    def __init__(self, app: ASGIApp) -> None:
        """Envolve a aplicação ASGI."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Processa uma requisição HTTP (outros tipos de escopo passam direto)."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = _incoming_request_id(scope)
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter_ns()
        status = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                headers = [(k, v) for k, v in message["headers"] if k.lower() != _HEADER_BYTES]
                headers.append((_HEADER_BYTES, request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            # Só o tipo da exceção vai ao log: a mensagem poderia carregar texto de laudo.
            logger.error("unhandled_error type=%s request_id=%s", type(exc).__name__, request_id)
            if response_started:
                raise
            await error_response(500, INTERNAL_ERROR_CODE, INTERNAL_ERROR_MESSAGE, request_id)(
                scope, receive, send_wrapper
            )
        finally:
            self._log(scope, status, (time.perf_counter_ns() - started) / NS_PER_MS, request_id)

    @staticmethod
    def _log(scope: Scope, status: int, duration_ms: float, request_id: str) -> None:
        route = scope.get("route")
        fields: dict[str, Any] = {
            "event": "http_request",
            "method": scope["method"],
            "route": getattr(route, "path", "unmatched"),
            "status": status,
            "duration_ms": round(duration_ms, 3),
            "text_chars": scope.get("state", {}).get("text_chars"),
            "request_id": request_id,
        }
        logger.info(orjson.dumps(fields).decode())
