"""Exportação ONNX: paridade com o scikit-learn nos quatro tipos de modelo (dados sintéticos)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from synthetic import make_champion, make_raw
from triage.config import DEFAULT_SEED, ONNX_FILENAME
from triage.data.preprocess import build_dataset
from triage.inference.onnx_predictor import OnnxPredictor, create_session, onnx_probabilities
from triage.inference.sklearn_predictor import SklearnPredictor
from triage.models import export_onnx
from triage.models.export_onnx import (
    OnnxExportError,
    ParityReport,
    check_parity,
    export_to_onnx,
    onnx_opset,
    quantize_dynamic_int8,
)
from triage.models.train import candidate_specs
from triage.text import clean_text

SMALL_FOREST = {"clf__n_estimators": 25, "clf__n_jobs": 1}
THRESHOLD = 0.4


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return build_dataset(make_raw((90, 100, 40), seed=3))


@pytest.fixture(scope="module")
def texts(dataset: pd.DataFrame) -> list[str]:
    # Repetições de palavra (tf > 1) exercitam o ajuste do sublinear_tf; o resto é texto bruto.
    extra = [
        "XXXX Pneumothorax pneumothorax pneumothorax. The lungs lungs are clear clear.",
        "a b c d e",
        "",
        "Heart size normal; heart size normal; heart size normal?",
    ]
    return [*dataset["text"].tolist(), *extra]


def _fit(name: str, dataset: pd.DataFrame) -> Pipeline:
    pipeline = candidate_specs(DEFAULT_SEED)[name].factory(DEFAULT_SEED)
    if name == "random_forest":
        pipeline.set_params(**SMALL_FOREST)
    return pipeline.fit(dataset["text"], dataset["label"])


@pytest.fixture(scope="module", params=["logreg", "linearsvc", "random_forest", "complement_nb"])
def fitted(request: pytest.FixtureRequest, dataset: pd.DataFrame) -> tuple[str, Pipeline]:
    return request.param, _fit(request.param, dataset)


def test_onnx_matches_sklearn_for_every_model_type(
    fitted: tuple[str, Pipeline], texts: list[str], tmp_path: Path
) -> None:
    name, pipeline = fitted
    path = export_to_onnx(pipeline, tmp_path / ONNX_FILENAME)

    report = check_parity(pipeline, path, texts, threshold=THRESHOLD)

    assert report.passed, f"{name}: {report}"
    assert report.class_agreement == 1.0
    assert report.max_abs_prob_diff < 1e-4
    assert report.n_samples == len(texts)
    assert onnx_opset(path) >= 13
    assert report.to_dict()["passed"] is True


def test_graph_has_no_zipmap_and_returns_probabilities(
    fitted: tuple[str, Pipeline], texts: list[str], tmp_path: Path
) -> None:
    _, pipeline = fitted
    session = create_session(export_to_onnx(pipeline, tmp_path / "m.onnx"))

    assert [o.name for o in session.get_outputs()][-1] == "probabilities"
    assert session.get_inputs()[0].shape[1] == 1


def test_predictor_agrees_with_sklearn_labels(
    dataset: pd.DataFrame, texts: list[str], tmp_path: Path
) -> None:
    champion = make_champion(tmp_path / "c", with_onnx=True)
    onnx, sk = OnnxPredictor.from_dir(champion), SklearnPredictor.from_dir(champion)

    assert [p.label for p in onnx.predict(texts)] == [p.label for p in sk.predict(texts)]


def test_parity_report_flags_a_wrong_model(
    dataset: pd.DataFrame, texts: list[str], tmp_path: Path
) -> None:
    right = _fit("logreg", dataset)
    other = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=0.01, max_iter=500)),
        ]
    ).fit(dataset["text"], dataset["label"])
    path = export_to_onnx(other, tmp_path / "other.onnx")

    report = check_parity(right, path, texts, threshold=THRESHOLD)

    assert not report.passed
    assert report.max_abs_prob_diff > 1e-4


def test_parity_report_criterion() -> None:
    base = {"n_samples": 10, "n_disagreements": 0, "mean_abs_prob_diff": 0.0, "threshold": 0.4}
    assert ParityReport(class_agreement=1.0, max_abs_prob_diff=1e-6, **base).passed
    assert not ParityReport(class_agreement=0.99, max_abs_prob_diff=1e-6, **base).passed
    assert not ParityReport(class_agreement=1.0, max_abs_prob_diff=1e-3, **base).passed


def test_sublinear_tf_is_reproduced_exactly(dataset: pd.DataFrame, tmp_path: Path) -> None:
    pipeline = _fit("logreg", dataset)
    path = export_to_onnx(pipeline, tmp_path / "m.onnx")
    repeated = ["pneumothorax " * 7 + "heart size normal " * 3]

    report = check_parity(pipeline, path, repeated, threshold=THRESHOLD)

    assert report.max_abs_prob_diff < 1e-5


@pytest.mark.parametrize(
    "change",
    [
        {"tfidf__token_pattern": r"\S+"},
        {"tfidf__analyzer": "char"},
        {"tfidf__stop_words": "english"},
        {"tfidf__max_features": 50},
        {"tfidf__strip_accents": "unicode"},
    ],
)
def test_unsupported_vectorizer_is_rejected(
    dataset: pd.DataFrame, tmp_path: Path, change: dict[str, object]
) -> None:
    pipeline = _fit("logreg", dataset).set_params(**change)

    with pytest.raises(OnnxExportError, match="fora do padrão"):
        export_to_onnx(pipeline, tmp_path / "m.onnx")


def test_pipeline_without_vectorizer_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(OnnxExportError, match="TfidfVectorizer"):
        export_to_onnx(Pipeline([("clf", LogisticRegression())]), tmp_path / "m.onnx")


def test_conversion_failure_becomes_export_error(
    dataset: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: object, **__: object) -> None:
        msg = "sem conversor"
        raise RuntimeError(msg)

    monkeypatch.setattr(export_onnx, "convert_sklearn", boom)
    with pytest.raises(OnnxExportError, match="sem conversor"):
        export_to_onnx(_fit("logreg", dataset), tmp_path / "m.onnx")


def test_export_does_not_mutate_the_original_pipeline(
    dataset: pd.DataFrame, tmp_path: Path
) -> None:
    pipeline = _fit("logreg", dataset)

    export_to_onnx(pipeline, tmp_path / "m.onnx")

    assert pipeline.named_steps["tfidf"].lowercase is True


QUANTIZABLE: dict[str, bool] = {
    "logreg": False,
    "linearsvc": False,
    "random_forest": False,
    "complement_nb": True,
}


def test_dynamic_int8_quantization_only_acts_on_dense_operators(
    fitted: tuple[str, Pipeline], texts: list[str], tmp_path: Path
) -> None:
    name, pipeline = fitted
    source = export_to_onnx(pipeline, tmp_path / "m.onnx")
    target = tmp_path / "m.int8.onnx"

    changed = quantize_dynamic_int8(source, target)

    assert changed is QUANTIZABLE[name]
    assert target.is_file() is changed
    if changed:
        report = check_parity(pipeline, target, texts, threshold=THRESHOLD)
        assert report.class_agreement >= 0.95  # quantizado: não precisa ser idêntico


def test_probabilities_are_float_and_finite(
    fitted: tuple[str, Pipeline], texts: list[str], tmp_path: Path
) -> None:
    _, pipeline = fitted
    session = create_session(export_to_onnx(pipeline, tmp_path / "m.onnx"))

    probas = onnx_probabilities(session, [clean_text(t) for t in texts])

    assert np.isfinite(probas).all()
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)
