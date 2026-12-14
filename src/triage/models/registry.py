"""Registro de versões de modelo em arquivo e promoção do campeão."""

import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from triage.config import (
    JOBLIB_COMPRESS,
    METADATA_FILENAME,
    MODEL_FILENAME,
    ONNX_FILENAME,
    VERSION_HASH_CHARS,
)

VERSION_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
DIR_MODE = 0o755  # mkdtemp cria o diretório com 0700; o campeão precisa ser legível


def make_version(data_sha256: str, wave: int, now: datetime | None = None) -> str:
    """Identificador ``YYYYMMDDTHHMMSSZ-<8 chars do sha256 dos dados>-w<onda>``."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    return f"{moment.strftime(VERSION_TIME_FORMAT)}-{data_sha256[:VERSION_HASH_CHARS]}-w{wave}"


def _json_default(value: object) -> Any:  # noqa: ANN401
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    msg = f"Tipo não serializável em JSON: {type(value).__name__}"
    raise TypeError(msg)


def dump_json(data: dict[str, Any], path: Path) -> None:
    """Grava JSON UTF-8 legível, aceitando tipos numpy."""
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def save_version(
    model: object,
    metadata: dict[str, Any],
    registry_dir: Path,
    *,
    onnx_path: Path | None = None,
) -> Path:
    """Grava ``model.joblib`` e ``metadata.json`` (e o ``model.onnx``, se houver) da versão.

    O destino é ``registry_dir/<metadata["version"]>/``; ``onnx_path`` é copiado para lá.
    """
    target = registry_dir / str(metadata["version"])
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target / MODEL_FILENAME, compress=JOBLIB_COMPRESS)
    if onnx_path is not None:
        shutil.copy2(onnx_path, target / ONNX_FILENAME)
    dump_json(metadata, target / METADATA_FILENAME)
    return target


def promote(version: str, registry_dir: Path, champion_dir: Path) -> Path:
    """Copia a versão para ``champion_dir`` de forma atômica (copia para temp e renomeia)."""
    source = registry_dir / version
    if not (source / MODEL_FILENAME).is_file():
        msg = f"Versão inexistente no registro: {version}"
        raise FileNotFoundError(msg)
    champion_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{champion_dir.name}-", dir=champion_dir.parent))
    try:
        for name in (MODEL_FILENAME, METADATA_FILENAME, ONNX_FILENAME):
            if (source / name).is_file():  # o ONNX é opcional (versões antigas não têm)
                shutil.copy2(source / name, staging / name)
        os.chmod(staging, DIR_MODE)
        _swap(staging, champion_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return champion_dir


def _swap(staging: Path, champion_dir: Path) -> None:
    backup = champion_dir.with_name(f".{champion_dir.name}-old")
    shutil.rmtree(backup, ignore_errors=True)
    if champion_dir.exists():
        champion_dir.rename(backup)
    staging.rename(champion_dir)
    shutil.rmtree(backup, ignore_errors=True)


def load_metadata(directory: Path) -> dict[str, Any]:
    """Lê o ``metadata.json`` de uma versão ou do campeão."""
    metadata: dict[str, Any] = json.loads(
        (directory / METADATA_FILENAME).read_text(encoding="utf-8")
    )
    return metadata


def load_champion(champion_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Carrega (modelo, metadata) do campeão."""
    return joblib.load(champion_dir / MODEL_FILENAME), load_metadata(champion_dir)
