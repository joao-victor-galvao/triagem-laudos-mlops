import pytest

from triage.data.labeling import label_from_mesh, parse_mesh
from triage.labels import Label


@pytest.mark.parametrize(
    ("mesh", "expected"),
    [
        ("normal", Label.NORMAL),
        ("  Normal  ", Label.NORMAL),
        ("No Indexing", None),
        ("Technical Quality of Image Unsatisfactory", None),
        ("No Indexing;Technical Quality of Image Unsatisfactory", None),
        ("", None),
        ("Pneumothorax", Label.URGENT),
        ("Pneumothorax/right/large", Label.URGENT),
        ("Pleural Effusion/bilateral/small", Label.ATTENTION),
        ("pleural effusion/MILD", Label.ATTENTION),
        ("Fractures, Bone/ribs/healed", Label.ATTENTION),
        ("Foreign Bodies/chest", Label.ATTENTION),
        ("Granuloma/lung;Calcinosis", Label.ATTENTION),
        ("Granuloma/lung ; Pneumonia/lingula", Label.URGENT),
        ("Pleural Effusion/small;Pneumonia/lingula", Label.URGENT),
        ("normal;No Indexing", Label.NORMAL),
        ("No Indexing;Granuloma", Label.ATTENTION),
    ],
)
def test_label_from_mesh(mesh: str, expected: Label | None) -> None:
    assert label_from_mesh(mesh) == expected


def test_without_severity_mild_qualifier_stays_urgent() -> None:
    assert label_from_mesh("Pleural Effusion/small", use_severity=False) == Label.URGENT
    assert label_from_mesh("Pleural Effusion/small", use_severity=True) == Label.ATTENTION


def test_parse_mesh_strips_spaces_and_case() -> None:
    items = parse_mesh(" Mass / Lung ; normal ")

    assert items == [("mass", frozenset({"lung"})), ("normal", frozenset())]
