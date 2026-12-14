"""Fixtures compartilhadas pelos testes."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from triage.config import get_settings

ENV_VARS = (
    "MODEL_BACKEND",
    "LOG_LEVEL",
    "ADMIN_TOKEN",
    "TRIAGE_SEED",
    "TRIAGE_DATA_DIR",
    "TRIAGE_RAW_DIR",
    "TRIAGE_PROCESSED_DIR",
    "TRIAGE_STATE_DIR",
    "TRIAGE_MODELS_DIR",
    "TRIAGE_REGISTRY_DIR",
    "TRIAGE_CHAMPION_PATH",
    "TRIAGE_REPORTS_DIR",
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Isola cada teste de variáveis de ambiente, de `.env` local e do cache de configuração."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
