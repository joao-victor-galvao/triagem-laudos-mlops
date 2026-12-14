from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from synthetic import ADMIN_TOKEN, make_champion
from triage.api.app import create_app
from triage.config import Settings


@pytest.fixture
def champion_dir(tmp_path: Path) -> Path:
    return make_champion(tmp_path / "champion", "v1")


@pytest.fixture
def settings(champion_dir: Path) -> Settings:
    return Settings(
        champion_path=champion_dir,
        model_backend="sklearn",
        admin_token=ADMIN_TOKEN,  # type: ignore[arg-type]
        api_warmup_requests=2,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def empty_client(tmp_path: Path, settings: Settings) -> Iterator[TestClient]:
    """API que subiu sem campeão (modelo não carregado)."""
    broken = settings.model_copy(update={"champion_path": tmp_path / "ausente"})
    with TestClient(create_app(broken)) as test_client:
        yield test_client
