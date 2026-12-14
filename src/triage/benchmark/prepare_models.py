"""Prepara os artefatos do benchmark comparativo (joblib + ONNX + ONNX int8) em ``models/bench/``.

Treina, **na onda 1** e com os hiperparâmetros e o limiar que a seleção do campeão já escolheu
(``metadata.json`` do campeão, validação cruzada do treino), um modelo por tipo. O logreg é o
próprio campeão versionado. Nada aqui olha o holdout para decidir: ele só mede a paridade.

Uso::

    python -m triage.benchmark.prepare_models
"""

import argparse
import logging
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from triage.config import (
    BENCH_EXTRA_MODELS,
    BENCH_MODELS,
    BENCH_MODELS_SUBDIR,
    BENCH_WAVE,
    COL_TEXT,
    DATASET_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    ONNX_FILENAME,
    ONNX_INT8_FILENAME,
    ONNX_OPSET_KEY,
    PARITY_KEY,
    SPLITS_FILENAME,
    Settings,
    get_settings,
)
from triage.data.split import select_wave
from triage.models.export_onnx import (
    OnnxExportError,
    check_parity,
    export_to_onnx,
    onnx_opset,
    quantize_dynamic_int8,
)
from triage.models.registry import dump_json, load_champion, load_metadata
from triage.models.train import candidate_specs, fit_final

logger = logging.getLogger("triage.benchmark")

INT8_KEY = "int8"


def bench_dir(settings: Settings) -> Path:
    """Pasta raiz dos artefatos de benchmark."""
    return settings.models_dir / BENCH_MODELS_SUBDIR


def _train_model(name: str, champion_meta: dict[str, Any], train: pd.DataFrame, seed: int) -> Any:  # noqa: ANN401
    best = champion_meta["cv_metrics"][name]
    spec = candidate_specs(seed)[name]
    estimator = spec.factory(seed).set_params(**best["best_params"])
    return fit_final(estimator, train)


def _prepare_one(
    name: str,
    model: Any,  # noqa: ANN401
    champion_meta: dict[str, Any],
    holdout_texts: Sequence[str],
    target: Path,
) -> dict[str, Any]:
    threshold = float(champion_meta["cv_metrics"][name]["threshold"])
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target / MODEL_FILENAME)
    meta: dict[str, Any] = {
        "version": f"bench-{name}",
        "wave": champion_meta["wave"],
        "candidate": name,
        "hyperparameters": champion_meta["cv_metrics"][name]["best_params"],
        "threshold": threshold,
        "classes": [str(c) for c in model.classes_],
    }
    try:
        onnx_path = export_to_onnx(model, target / ONNX_FILENAME)
    except OnnxExportError as exc:
        logger.warning("%s: exportação ONNX não suportada (%s).", name, exc)
        meta[PARITY_KEY] = {"passed": False, "error": str(exc)}
        dump_json(meta, target / METADATA_FILENAME)
        return meta
    report = check_parity(model, onnx_path, holdout_texts, threshold=threshold)
    meta[PARITY_KEY] = report.to_dict()
    meta[ONNX_OPSET_KEY] = onnx_opset(onnx_path)
    int8_path = target / ONNX_INT8_FILENAME
    quantized = quantize_dynamic_int8(onnx_path, int8_path)
    meta[INT8_KEY] = {"created": quantized}
    if quantized:
        meta[INT8_KEY][PARITY_KEY] = check_parity(
            model, int8_path, holdout_texts, threshold=threshold
        ).to_dict()
    dump_json(meta, target / METADATA_FILENAME)
    logger.info(
        "%s: paridade %.4f, max|dp| %.2e, int8 %s.",
        name,
        report.class_agreement,
        report.max_abs_prob_diff,
        "criado" if quantized else "sem operadores quantizáveis",
    )
    return meta


def prepare_models(settings: Settings) -> dict[str, dict[str, Any]]:
    """Gera ``models/bench/<modelo>/`` para cada modelo do benchmark e devolve os metadados."""
    champion_model, champion_meta = load_champion(settings.champion_path)
    if int(champion_meta["wave"]) != BENCH_WAVE:
        msg = f"O campeão versionado deve ser da onda {BENCH_WAVE} (restaure models/champion)."
        raise RuntimeError(msg)
    dataset = pd.read_parquet(settings.processed_dir / DATASET_FILENAME)
    splits = pd.read_parquet(settings.processed_dir / SPLITS_FILENAME)
    train, holdout = select_wave(dataset, splits, BENCH_WAVE)
    texts = holdout[COL_TEXT].astype(str).tolist()
    root = bench_dir(settings)
    shutil.rmtree(root, ignore_errors=True)
    results: dict[str, dict[str, Any]] = {}
    for name in (*BENCH_MODELS, *BENCH_EXTRA_MODELS):
        logger.info("Preparando '%s' (onda %d).", name, BENCH_WAVE)
        if name == champion_meta["candidate"]:
            model = champion_model  # o campeão versionado é reaproveitado, sem retreinar
        else:
            model = _train_model(name, champion_meta, train, settings.seed)
        results[name] = _prepare_one(name, model, champion_meta, texts, root / name)
    return results


def load_bench_metadata(settings: Settings, name: str) -> dict[str, Any]:
    """Metadados de um modelo preparado."""
    return load_metadata(bench_dir(settings) / name)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI."""
    argparse.ArgumentParser(prog="python -m triage.benchmark.prepare_models").parse_args(argv)
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    prepare_models(settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
