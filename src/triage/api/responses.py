"""Resposta JSON serializada com orjson (rápida e sem a classe ``ORJSONResponse`` obsoleta)."""

from typing import Any

import orjson
from fastapi.responses import Response


class OrjsonResponse(Response):
    """``application/json`` serializado por ``orjson`` (aceita numpy escalar e dataclass)."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:  # noqa: ANN401 - qualquer objeto serializável
        """Serializa o conteúdo em bytes JSON."""
        return orjson.dumps(content, option=orjson.OPT_SERIALIZE_NUMPY)
