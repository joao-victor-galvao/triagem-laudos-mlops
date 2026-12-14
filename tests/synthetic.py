"""Geradores de dados sintéticos (nenhum teste usa o dataset real)."""

import numpy as np
import pandas as pd

FILLER = [
    "heart",
    "size",
    "normal",
    "mediastinum",
    "midline",
    "osseous",
    "structures",
    "intact",
    "pleural",
    "spaces",
    "visualized",
    "lungs",
    "inflated",
    "bony",
    "thorax",
    "stable",
    "cardiac",
    "silhouette",
    "hila",
    "unremarkable",
    "diaphragm",
    "sharp",
    "costophrenic",
    "angles",
    "patient",
    "position",
    "adequate",
    "lateral",
    "view",
    "frontal",
    "exposure",
]

CLASS_SPECS = {
    "normal": ("normal", "XXXX the lungs are clear and no acute disease is seen."),
    "atencao": ("Granuloma/lung/upper lobe", "Calcified granuloma and degenerative spine changes."),
    "urgente": (
        "Pneumothorax/right",
        "Large pneumothorax with pleural effusion and consolidation.",
    ),
}


def make_raw(counts: tuple[int, int, int] = (60, 70, 24), seed: int = 0) -> pd.DataFrame:
    """Laudos brutos sintéticos (normal, atenção, urgente) com algumas duplicatas exatas."""
    rng = np.random.default_rng(seed)
    rows = []
    for (mesh, phrase), count in zip(CLASS_SPECS.values(), counts, strict=True):
        for i in range(count):
            extra = " ".join(rng.choice(FILLER, size=4))
            findings = phrase if i % 6 == 5 else f"{phrase} {extra}"  # 1 em 6 é duplicata
            rows.append({"MeSH": mesh, "findings": findings, "impression": "Stable."})
    raw = pd.DataFrame(rows)
    raw.insert(0, "uid", np.arange(1, len(raw) + 1))
    raw["Problems"] = "SECRET_PROBLEMS"
    raw["indication"] = "SECRET_INDICATION"
    raw["comparison"] = "SECRET_COMPARISON"
    return raw
