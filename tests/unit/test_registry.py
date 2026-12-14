import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from triage.models import registry


def _model() -> DummyClassifier:
    return DummyClassifier().fit([[0], [1]], ["a", "b"])


def _meta(version: str) -> dict[str, object]:
    return {"version": version, "threshold": 0.4}


def test_make_version_format() -> None:
    moment = datetime(2026, 12, 14, 15, 30, 5, tzinfo=UTC)

    assert registry.make_version("abcdef0123456789", 2, moment) == "20261214T153005Z-abcdef01-w2"


def test_save_promote_load_roundtrip(tmp_path: Path) -> None:
    registry_dir, champion = tmp_path / "registry", tmp_path / "models" / "champion"
    path = registry.save_version(_model(), _meta("v1"), registry_dir)
    registry.promote("v1", registry_dir, champion)

    model, metadata = registry.load_champion(champion)

    assert path == registry_dir / "v1"
    assert metadata == {"version": "v1", "threshold": 0.4}
    assert list(model.predict([[0]])) in (["a"], ["b"])
    assert sorted(p.name for p in champion.iterdir()) == ["metadata.json", "model.joblib"]
    assert not [p for p in champion.parent.iterdir() if p.name.startswith(".")]


def test_promote_replaces_previous_champion(tmp_path: Path) -> None:
    registry_dir, champion = tmp_path / "registry", tmp_path / "champion"
    for version in ("v1", "v2"):
        registry.save_version(_model(), _meta(version), registry_dir)
        registry.promote(version, registry_dir, champion)

    assert json.loads((champion / "metadata.json").read_text(encoding="utf-8"))["version"] == "v2"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["champion", "registry"]


def test_promote_unknown_version(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="inexistente"):
        registry.promote("nope", tmp_path / "registry", tmp_path / "champion")


def test_dump_json_handles_numpy(tmp_path: Path) -> None:

    path = tmp_path / "m.json"
    registry.dump_json({"a": np.float64(0.5), "b": np.array([1, 2]), "c": np.int64(3)}, path)

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 0.5, "b": [1, 2], "c": 3}
    with pytest.raises(TypeError):
        registry.dump_json({"x": object()}, path)


def test_onnx_is_saved_and_promoted_when_present(tmp_path: Path) -> None:
    registry_dir, champion = tmp_path / "registry", tmp_path / "champion"
    onnx = tmp_path / "x.onnx"
    onnx.write_bytes(b"onnx")
    registry.save_version(_model(), _meta("v1"), registry_dir, onnx_path=onnx)
    registry.promote("v1", registry_dir, champion)

    assert (registry_dir / "v1" / "model.onnx").read_bytes() == b"onnx"
    assert (champion / "model.onnx").read_bytes() == b"onnx"
    assert registry.load_metadata(champion) == {"version": "v1", "threshold": 0.4}
