"""Comparação rigorosa scikit-learn x ONNX: por modelo, backend e tamanho de lote.

Dois estágios (ambos pelo serviço ``bench``, 1 vCPU / 1 GB)::

    python -m triage.benchmark.prepare_models
    python -m triage.benchmark.compare inprocess        # mede e grava comparison.json
    python -m triage.benchmark.compare report           # junta o HTTP e gera .md e .png

Cada combinação (modelo, backend) roda em um **processo próprio**: assim a memória medida é a do
backend (o processo ONNX nunca importa scikit-learn) e um backend não aquece o outro. O protocolo
de medição é o de :mod:`triage.benchmark.latency` (aquecimento descartado, concorrência 1).
Os logs nunca incluem texto de laudo.
"""

import argparse
import json
import logging
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from triage.benchmark.timing import NS_PER_MS, measure, scenario
from triage.config import (
    BENCH_BATCH_SIZES,
    BENCH_EXTRA_MODELS,
    BENCH_LOAD_REPEATS,
    BENCH_MEASURED,
    BENCH_MODELS,
    BENCH_MODELS_SUBDIR,
    BENCH_REPORTS_SUBDIR,
    BENCH_WARMUP,
    COMPARISON_HTTP_LABELS,
    COMPARISON_LABEL,
    METADATA_FILENAME,
    MODEL_FILENAME,
    ONNX_FILENAME,
    ONNX_INT8_FILENAME,
    Settings,
    get_settings,
)
from triage.inference.predictor import Predictor

logger = logging.getLogger("triage.benchmark")

BYTES_PER_MB = 1024 * 1024
KB_PER_MB = 1024
US_PER_MS = 1_000
BACKEND_SKLEARN = "sklearn"
BACKEND_SKLEARN_ONE_THREAD = "sklearn_1thread"
BACKEND_ONNX = "onnx"
BACKEND_INT8 = "onnx_int8"
FOREST = "random_forest"
PROC_STATUS = Path("/proc/self/status")
WORKER_TIMEOUT_S = 1_800


def _vm_rss_mb() -> float | None:
    """RSS atual do processo (VmRSS), em MB; ``None`` fora do Linux."""
    try:
        for line in PROC_STATUS.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / KB_PER_MB
    except OSError:
        return None
    return None


def _peak_rss_mb() -> float | None:
    try:
        for line in PROC_STATUS.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / KB_PER_MB
    except OSError:
        return None
    return None


def artifact_path(model_dir: Path, backend: str) -> Path:
    """Arquivo do modelo usado por um backend."""
    if backend == BACKEND_INT8:
        return model_dir / ONNX_INT8_FILENAME
    if backend == BACKEND_ONNX:
        return model_dir / ONNX_FILENAME
    return model_dir / MODEL_FILENAME


def load_backend(model_dir: Path, backend: str) -> Predictor:
    """Carrega o preditor de um backend. Os imports são tardios para isolar a memória."""
    if backend == BACKEND_SKLEARN:
        from triage.inference.sklearn_predictor import SklearnPredictor  # noqa: PLC0415

        return SklearnPredictor.from_dir(model_dir)
    if backend == BACKEND_SKLEARN_ONE_THREAD:
        from triage.inference.sklearn_predictor import SklearnPredictor  # noqa: PLC0415
        from triage.models.registry import load_champion  # noqa: PLC0415

        model, metadata = load_champion(model_dir)
        model.set_params(clf__n_jobs=1)  # a floresta treinada usa n_jobs=-1 (threads por chamada)
        return SklearnPredictor(model, metadata)
    from triage.inference.onnx_predictor import OnnxPredictor, create_session  # noqa: PLC0415
    from triage.models.registry import load_metadata  # noqa: PLC0415

    if backend == BACKEND_INT8:
        return OnnxPredictor(
            create_session(artifact_path(model_dir, backend)), load_metadata(model_dir)
        )
    return OnnxPredictor.from_dir(model_dir)


def run_worker(
    model_dir: Path,
    backend: str,
    texts: Sequence[str],
    batch_sizes: Sequence[int],
    *,
    warmup: int,
    n: int,
) -> dict[str, Any]:
    """Mede um (modelo, backend) neste processo: carga, memória e latência por lote."""
    rss_before = _vm_rss_mb()
    started = time.perf_counter_ns()
    predictor = load_backend(model_dir, backend)
    load_ms = [(time.perf_counter_ns() - started) / NS_PER_MS]
    rss_after_first = _vm_rss_mb()
    for _ in range(BENCH_LOAD_REPEATS - 1):  # recargas só para o tempo de carga (mediana)
        started = time.perf_counter_ns()
        again = load_backend(model_dir, backend)
        load_ms.append((time.perf_counter_ns() - started) / NS_PER_MS)
        del again
    scenarios = [
        scenario(size, measure(predictor.predict, texts, size, warmup=warmup, n=n))
        for size in batch_sizes
    ]
    return {
        "backend": backend,
        "artifact_mb": artifact_path(model_dir, backend).stat().st_size / BYTES_PER_MB,
        "load_ms_first": load_ms[0],
        "load_ms_median": statistics.median(load_ms),
        "rss_load_delta_mb": (
            None if rss_before is None or rss_after_first is None else rss_after_first - rss_before
        ),
        "rss_process_mb": _vm_rss_mb(),
        "rss_peak_mb": _peak_rss_mb(),
        "scenarios": scenarios,
    }


def _backends_for(model: str, model_dir: Path) -> list[str]:
    backends = [BACKEND_SKLEARN]
    if model == FOREST:
        backends.append(BACKEND_SKLEARN_ONE_THREAD)
    backends.append(BACKEND_ONNX)
    if (model_dir / ONNX_INT8_FILENAME).is_file():
        backends.append(BACKEND_INT8)
    return backends


def _spawn_worker(
    model_dir: Path,
    backend: str,
    texts_file: Path,
    batch_sizes: Sequence[int],
    *,
    warmup: int,
    n: int,
) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "triage.benchmark.compare",
        "worker",
        "--model-dir",
        str(model_dir),
        "--backend",
        backend,
        "--texts-file",
        str(texts_file),
        "--batch-sizes",
        *map(str, batch_sizes),
        "--warmup",
        str(warmup),
        "--n",
        str(n),
    ]
    done = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=WORKER_TIMEOUT_S
    )
    if done.returncode != 0:
        msg = f"Worker {model_dir.name}/{backend} falhou:\n{done.stderr[-2000:]}"
        raise RuntimeError(msg)
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


def run_inprocess(
    settings: Settings,
    texts: Sequence[str],
    batch_sizes: Sequence[int],
    *,
    warmup: int,
    n: int,
) -> list[dict[str, Any]]:
    """Mede todos os (modelo, backend) em processos separados, um de cada vez."""
    root = settings.models_dir / BENCH_MODELS_SUBDIR
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        texts_file = Path(tmp) / "texts.json"
        texts_file.write_text(json.dumps(list(texts)), encoding="utf-8")
        for model in (*BENCH_MODELS, *BENCH_EXTRA_MODELS):
            model_dir = root / model
            for backend in _backends_for(model, model_dir):
                logger.info("Medindo %s / %s ...", model, backend)
                row = _spawn_worker(model_dir, backend, texts_file, batch_sizes, warmup=warmup, n=n)
                rows.append({"model": model, **row})
    return rows


def sklearn_breakdown(
    settings: Settings, texts: Sequence[str], *, warmup: int, n: int
) -> dict[str, Any]:
    """Perfil do scikit-learn no lote 1: pipeline, TF-IDF e (por diferença) classificador."""
    import joblib  # noqa: PLC0415 - só o estágio de perfil

    from triage.text import clean_text  # noqa: PLC0415

    cleaned = [clean_text(text) for text in texts]
    root = settings.models_dir / BENCH_MODELS_SUBDIR
    result: dict[str, Any] = {}
    for model in BENCH_MODELS:
        pipeline = joblib.load(root / model / MODEL_FILENAME)
        vectorizer, classifier = pipeline.steps[0][1], pipeline.steps[-1][1]
        total = measure(pipeline.predict_proba, cleaned, 1, warmup=warmup, n=n)
        tfidf = measure(vectorizer.transform, cleaned, 1, warmup=warmup, n=n)
        pipeline_us = statistics.median(total) * US_PER_MS
        tfidf_us = statistics.median(tfidf) * US_PER_MS
        trees = len(getattr(classifier, "estimators_", [])) if model == FOREST else None
        result[model] = {
            "pipeline_us": pipeline_us,
            "tfidf_us": tfidf_us,
            "classifier_us": pipeline_us - tfidf_us,
            "n_trees": trees,
        }
    return result


def collect_parity(settings: Settings) -> dict[str, Any]:
    """Blocos de paridade e quantização gravados por ``prepare_models``."""
    root = settings.models_dir / BENCH_MODELS_SUBDIR
    result: dict[str, Any] = {}
    for model in (*BENCH_MODELS, *BENCH_EXTRA_MODELS):
        meta = json.loads((root / model / METADATA_FILENAME).read_text(encoding="utf-8"))
        result[model] = {
            "threshold": meta["threshold"],
            "parity": meta["parity"],
            "int8": meta.get("int8"),
            "onnx_opset": meta.get("onnx_opset"),
        }
    return result


def comparison_path(settings: Settings) -> Path:
    """Caminho do ``comparison.json``."""
    return settings.reports_dir / BENCH_REPORTS_SUBDIR / f"{COMPARISON_LABEL}.json"


def build_inprocess_report(
    settings: Settings, *, batch_sizes: Sequence[int], warmup: int, n: int
) -> dict[str, Any]:
    """Estágio ``inprocess``: mede tudo e devolve o relatório (sem a parte HTTP)."""
    from triage.benchmark.latency import environment, load_texts  # noqa: PLC0415 - só o orquestrador

    texts, source = load_texts(settings.processed_dir)
    return {
        "environment": environment(),
        "protocol": {
            "warmup": warmup,
            "n": n,
            "batch_sizes": list(batch_sizes),
            "text_source": f"{source} ({len(texts)} laudos, ciclados em ordem fixa)",
            "concurrency": 1,
        },
        "parity": collect_parity(settings),
        "inprocess": run_inprocess(settings, texts, batch_sizes, warmup=warmup, n=n),
    }


def build_parser() -> argparse.ArgumentParser:
    """Parser do CLI."""
    parser = argparse.ArgumentParser(prog="python -m triage.benchmark.compare")
    commands = parser.add_subparsers(dest="command", required=True)
    inproc = commands.add_parser("inprocess", help="mede sklearn x ONNX sem rede")
    inproc.add_argument("--batch-sizes", type=int, nargs="+", default=list(BENCH_BATCH_SIZES))
    inproc.add_argument("--warmup", type=int, default=BENCH_WARMUP)
    inproc.add_argument("--n", type=int, default=BENCH_MEASURED)
    report = commands.add_parser("report", help="junta o HTTP e gera comparison.json/.md/.png")
    report.add_argument(
        "--container-mb",
        nargs="*",
        default=[],
        metavar="BACKEND=MB",
        help="memória do container da API por backend (docker stats), ex.: sklearn=250 onnx=150",
    )
    commands.add_parser("breakdown", help="perfil do scikit-learn (TF-IDF x classificador)")
    worker = commands.add_parser("worker", help="(interno) mede um modelo e um backend")
    worker.add_argument("--model-dir", type=Path, required=True)
    worker.add_argument("--backend", required=True)
    worker.add_argument("--texts-file", type=Path, required=True)
    worker.add_argument("--batch-sizes", type=int, nargs="+", required=True)
    worker.add_argument("--warmup", type=int, required=True)
    worker.add_argument("--n", type=int, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI."""
    args = build_parser().parse_args(argv)
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "worker":
        texts = json.loads(args.texts_file.read_text(encoding="utf-8"))
        row = run_worker(
            args.model_dir, args.backend, texts, args.batch_sizes, warmup=args.warmup, n=args.n
        )
        sys.stdout.write(json.dumps(row) + "\n")
        return 0
    if args.command == "breakdown":
        from triage.benchmark.latency import load_texts  # noqa: PLC0415
        from triage.models.registry import dump_json  # noqa: PLC0415

        path = comparison_path(settings)
        report = json.loads(path.read_text(encoding="utf-8"))
        texts, _ = load_texts(settings.processed_dir)
        report["sklearn_breakdown"] = sklearn_breakdown(
            settings, texts, warmup=BENCH_WARMUP, n=BENCH_MEASURED
        )
        dump_json(report, path)
        return 0
    if args.command == "report":
        from triage.benchmark.compare_report import build_report  # noqa: PLC0415

        memory = {k: float(v) for k, v in (item.split("=") for item in args.container_mb)}
        build_report(settings, container_memory_mb=memory)
        return 0
    report = build_inprocess_report(
        settings, batch_sizes=args.batch_sizes, warmup=args.warmup, n=args.n
    )
    from triage.models.registry import dump_json  # noqa: PLC0415

    path = comparison_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(report, path)
    logger.info("Medições in-process gravadas em %s", path)
    return 0


__all__ = ["COMPARISON_HTTP_LABELS", "main"]


if __name__ == "__main__":
    sys.exit(main())
