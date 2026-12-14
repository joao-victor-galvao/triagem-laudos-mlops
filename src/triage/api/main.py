"""Entrypoint do uvicorn: ``uvicorn triage.api.main:app``."""

import logging

from triage.api.app import create_app
from triage.config import get_settings

_settings = get_settings()
logging.basicConfig(
    level=_settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

app = create_app(_settings)
