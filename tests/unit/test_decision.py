import numpy as np

from triage.inference.decision import decide
from triage.labels import Label

CLASSES = ["atencao", "normal", "urgente"]


def test_threshold_pushes_to_urgent() -> None:
    probas = np.array([[0.5, 0.2, 0.3], [0.5, 0.2, 0.3]])

    assert decide(probas, CLASSES, 0.3) == [Label.URGENT, Label.URGENT]
    assert decide(probas, CLASSES, 0.31) == [Label.ATTENTION, Label.ATTENTION]


def test_argmax_among_other_classes() -> None:
    probas = np.array([[0.1, 0.8, 0.1], [0.6, 0.3, 0.1]])

    assert decide(probas, CLASSES, 0.5) == [Label.NORMAL, Label.ATTENTION]


def test_urgent_column_position_is_respected() -> None:
    probas = np.array([[0.7, 0.2, 0.1]])

    assert decide(probas, ["urgente", "normal", "atencao"], 0.5) == [Label.URGENT]


def test_float32_noise_on_the_threshold_still_counts_as_urgent() -> None:
    probas = np.array([[0.2, 0.40000004, 0.39999995]], dtype=np.float32)

    assert decide(probas, CLASSES, 0.4) == [Label.URGENT]


def test_near_tie_between_other_classes_goes_to_the_first() -> None:
    probas = np.array([[0.4499999, 0.45, 0.1], [0.45, 0.4499999, 0.1]])

    assert decide(probas, CLASSES, 0.5) == [Label.ATTENTION, Label.ATTENTION]
