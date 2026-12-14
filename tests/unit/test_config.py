from pathlib import Path

import pytest
from pydantic import ValidationError

from triage.config import DEFAULT_SEED, Settings, get_settings


def test_defaults() -> None:
    settings = Settings()

    assert settings.seed == DEFAULT_SEED == 42
    assert settings.model_backend == "onnx"
    assert settings.log_level == "INFO"


def test_paths_are_consistent() -> None:
    settings = Settings()

    assert settings.raw_dir.parent == settings.data_dir
    assert settings.registry_dir.parent == settings.models_dir
    assert settings.champion_path.parent == settings.models_dir
    assert settings.reports_dir == Path("reports")


def test_override_with_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_SEED", "7")
    monkeypatch.setenv("TRIAGE_DATA_DIR", "/tmp/dados")

    settings = Settings()

    assert settings.seed == 7
    assert settings.data_dir == Path("/tmp/dados")


def test_override_with_unprefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_BACKEND", "sklearn")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings()

    assert settings.model_backend == "sklearn"
    assert settings.log_level == "DEBUG"


def test_override_with_constructor_argument() -> None:
    assert Settings(model_backend="sklearn").model_backend == "sklearn"


def test_invalid_model_backend_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_BACKEND", "tensorflow")

    with pytest.raises(ValidationError):
        Settings()


def test_reads_dotenv_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("TRIAGE_SEED=99\n", encoding="utf-8")

    assert Settings().seed == 99


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()
