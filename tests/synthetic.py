"""Geradores de dados sintéticos (nenhum teste usa o dataset real)."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from triage.config import DEFAULT_SEED, METADATA_FILENAME, MODEL_FILENAME, ONNX_FILENAME
from triage.data.preprocess import build_dataset
from triage.models.export_onnx import export_to_onnx
from triage.models.registry import dump_json
from triage.models.train import candidate_specs, evaluate_on_holdout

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


@lru_cache(maxsize=1)
def _trained_logreg() -> tuple[object, dict[str, object]]:
    """Treina (uma vez por processo) um logreg minúsculo e as métricas de holdout dele."""
    dataset = build_dataset(make_raw((60, 70, 24)))
    model = candidate_specs(DEFAULT_SEED)["logreg"].factory(DEFAULT_SEED)
    model.set_params(clf__C=1.0)
    model.fit(dataset["text"], dataset["label"])
    holdout = evaluate_on_holdout(model, 0.4, dataset, seed=DEFAULT_SEED, n_bootstrap=20)
    return model, holdout


def make_champion(directory: Path, version: str = "v1", *, with_onnx: bool = False) -> Path:
    """Grava um campeão falso (logreg sintético) em ``directory`` e o devolve.

    Com ``with_onnx`` grava também o ``model.onnx`` equivalente.
    """
    model, holdout = _trained_logreg()
    metadata = {
        "version": version,
        "wave": 1,
        "created_at": "2026-12-14T15:45:10+00:00",
        "candidate": "logreg",
        "threshold": 0.4,
        "classes": ["atencao", "normal", "urgente"],
        "holdout_metrics": holdout,
    }
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / MODEL_FILENAME)
    dump_json(metadata, directory / METADATA_FILENAME)
    if with_onnx:
        export_to_onnx(model, directory / ONNX_FILENAME)  # type: ignore[arg-type]
    return directory


ADMIN_TOKEN = "token-de-teste"
REPORT = "Large right pneumothorax with pleural effusion and consolidation."


LLM_COLUMNS = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)


def make_llm(raw: pd.DataFrame, *, flip_every: int | None = 7) -> pd.DataFrame:
    """CSV sintético do segundo rotulador (CheXpert-14): quase igual ao MeSH sintético.

    Cada ``flip_every``-ésimo laudo recebe um rótulo diferente, para gerar discordâncias.
    """
    rows = []
    for position, (uid, mesh) in enumerate(zip(raw["uid"], raw["MeSH"], strict=True)):
        row = {"report_id": uid, **dict.fromkeys(LLM_COLUMNS, "absent")}
        flipped = flip_every is not None and position % flip_every == 0
        urgent = mesh.startswith("Pneumothorax") != flipped
        if urgent:
            row["Pneumothorax"] = "present"
        elif mesh == "normal":
            row["No Finding"] = "present"
        else:
            row["Lung Lesion"] = "present"
        rows.append(row)
    return pd.DataFrame(rows)
