import logging
from pathlib import Path

import pytest

from synthetic import REPORT, make_champion
from triage.inference.factory import load_predictor
from triage.inference.manager import ModelManager
from triage.inference.predictor import Predictor
from triage.inference.sklearn_predictor import SklearnPredictor
from triage.labels import Label


@pytest.fixture
def champion(tmp_path: Path) -> Path:
    return make_champion(tmp_path / "champion", "v1")


def test_sklearn_predictor_predicts_in_batch(champion: Path) -> None:
    predictor = SklearnPredictor.from_dir(champion)

    results = predictor.predict([REPORT, "XXXX The lungs are clear.", "  "])

    assert predictor.version == "v1" and predictor.backend == "sklearn"
    assert len(results) == 3
    assert all(isinstance(r.label, Label) for r in results)
    for result in results:
        assert set(result.probabilities) == {"atencao", "normal", "urgente"}
        assert sum(result.probabilities.values()) == pytest.approx(1.0)


def test_predictor_applies_threshold_from_metadata(champion: Path) -> None:
    predictor = SklearnPredictor.from_dir(champion)
    (prediction,) = predictor.predict([REPORT])

    expected_urgent = prediction.probabilities["urgente"] >= predictor.metadata["threshold"]

    assert (prediction.label is Label.URGENT) == expected_urgent


def test_predict_matches_batch_and_single(champion: Path) -> None:
    predictor = SklearnPredictor.from_dir(champion)
    texts = [REPORT, "The lungs are clear and no acute disease is seen."]

    batch = predictor.predict(texts)
    single = [predictor.predict([t])[0] for t in texts]

    assert [p.label for p in batch] == [p.label for p in single]


def test_factory_sklearn(champion: Path) -> None:
    predictor: Predictor = load_predictor(champion, "sklearn")

    assert predictor.backend == "sklearn"


def test_factory_onnx_falls_back_with_warning(
    champion: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="triage.inference.factory"):
        predictor = load_predictor(champion, "onnx")

    assert predictor.backend == "sklearn"
    assert "onnx" in caplog.text and "sklearn" in caplog.text
    assert "ausente" in caplog.text


def test_manager_reload_swaps_atomically(champion: Path) -> None:
    manager = ModelManager(lambda: load_predictor(champion, "sklearn"))
    assert not manager.ready and manager.predictor is None
    manager.load()
    manager.warmup(3)
    old = manager.predictor

    make_champion(champion, "v2")
    previous, current = manager.reload()

    assert (previous, current) == ("v1", "v2")
    assert manager.predictor is not old and manager.ready


def test_manager_reload_failure_keeps_old_predictor(champion: Path) -> None:
    manager = ModelManager(lambda: load_predictor(champion, "sklearn"))
    old = manager.load()
    (champion / "model.joblib").write_bytes(b"corrompido")

    with pytest.raises(Exception, match=r".*"):
        manager.reload()

    assert manager.predictor is old


def test_manager_warmup_without_model_is_noop(champion: Path) -> None:
    manager = ModelManager(lambda: load_predictor(champion, "sklearn"))

    manager.warmup(5)

    assert manager.predictor is None
