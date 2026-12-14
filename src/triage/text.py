"""Limpeza de texto de laudos. Módulo leve (sem pandas): é importado pelo serviço de inferência."""

import re

from triage.config import ANONYMIZATION_PATTERN

_ANONYMIZATION = re.compile(ANONYMIZATION_PATTERN)
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Limpa um laudo: remove tokens ``XXXX``, põe em minúsculas e colapsa espaços.

    É a **única** função de limpeza do projeto: treino e inferência a usam igual.
    """
    without_tokens = _ANONYMIZATION.sub(" ", text)
    return _WHITESPACE.sub(" ", without_tokens.lower()).strip()
