"""Configuração central do projeto: constantes, caminhos e variáveis de ambiente."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SEED = 42
"""Semente global de reprodutibilidade."""

ModelBackend = Literal["sklearn", "onnx"]
"""Backends de inferência suportados."""


class Settings(BaseSettings):
    """Configurações da aplicação.

    Os valores vêm, em ordem de precedência, de: argumentos do construtor, variáveis de ambiente
    com prefixo ``TRIAGE_`` (ex.: ``TRIAGE_SEED``), arquivo ``.env`` e valores padrão.
    Variáveis que já têm nome próprio (``MODEL_BACKEND``, ``LOG_LEVEL``) também são aceitas
    sem prefixo.
    """

    model_config = SettingsConfigDict(
        env_prefix="TRIAGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    models_dir: Path = Path("models")
    registry_dir: Path = Path("models/registry")
    champion_path: Path = Path("models/champion")
    reports_dir: Path = Path("reports")
    seed: int = DEFAULT_SEED
    model_backend: ModelBackend = Field(
        default="onnx",
        validation_alias="MODEL_BACKEND",
    )
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:
    """Retorna a instância única (em cache) de :class:`Settings`."""
    return Settings()
