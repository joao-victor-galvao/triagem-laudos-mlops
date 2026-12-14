import numpy as np
import pytest

from triage.labels import Label
from triage.models.baseline_rules import RuleBasedClassifier, classify_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("small pneumothorax at the right apex.", Label.URGENT),
        ("no pneumothorax.", Label.NORMAL),
        ("no pleural effusion or pneumothorax.", Label.NORMAL),
        ("negative for pneumonia. calcified granuloma.", Label.ATTENTION),
        ("there is no focal consolidation. cardiomegaly is present.", Label.ATTENTION),
        ("pneumonia has resolved.", Label.URGENT),  # "resolved" vem depois do termo
        ("resolved pneumonia. clear lungs.", Label.NORMAL),
        ("without evidence of edema or mass.", Label.NORMAL),
        ("lungs are free of infiltrate.", Label.NORMAL),
        ("no acute disease. pleural effusion is seen", Label.URGENT),  # negação não cruza frase
        ("the heart size and lungs are normal.", Label.NORMAL),
        ("", Label.NORMAL),
    ],
)
def test_classify_text(text: str, expected: Label) -> None:
    assert classify_text(text) == expected


def test_negation_window_is_limited() -> None:
    far = "no change since the prior study of the chest with large pneumothorax"
    assert classify_text(far) == Label.URGENT


def test_sklearn_api() -> None:
    clf = RuleBasedClassifier().fit(["x"], ["normal"])
    texts = ["no pneumothorax", "pneumothorax", "granuloma"]

    assert list(clf.classes_) == ["atencao", "normal", "urgente"]
    assert list(clf.predict(texts)) == ["normal", "urgente", "atencao"]
    probas = clf.predict_proba(texts)
    assert probas.shape == (3, 3)
    np.testing.assert_array_equal(probas.sum(axis=1), np.ones(3))
    np.testing.assert_array_equal(probas[1], [0, 0, 1])
