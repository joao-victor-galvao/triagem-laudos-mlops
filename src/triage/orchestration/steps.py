"""Passos independentes do pipeline de retreino (usados pelo CLI e pela DAG do Airflow).

Cada passo lê e grava artefatos **em disco** (``data/``, ``models/registry/``, ``reports/``) e
devolve um ``dict`` pequeno e serializável em JSON (é o que vai para o XCom). Assim a DAG pode
executar cada passo em um processo diferente, e o CLI ``train`` apenas os compõe.

Os logs nunca incluem texto de laudo.
"""

import json
import logging
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import sklearn

from triage.config import (
    ADMIN_TOKEN_HEADER,
    COL_LABEL,
    COL_TEXT,
    DATASET_FILENAME,
    DATASET_META_FILENAME,
    DEFAULT_URGENT_THRESHOLD,
    GATE_FILENAME,
    GATE_REPORT_SUBDIR,
    LABEL_NOISE_MAX,
    MAX_WAVE,
    METADATA_FILENAME,
    ONNX_FILENAME,
    ONNX_OPSET_KEY,
    PARITY_KEY,
    RELOAD_BACKOFF_S,
    RELOAD_PATH,
    RELOAD_RETRIES,
    RELOAD_TIMEOUT_S,
    SPLITS_FILENAME,
    Settings,
    get_settings,
)
from triage.data.ingest import download_reports, file_sha256, load_reports
from triage.data.noise import shuffle_labels
from triage.data.preprocess import CONFLICTS_ATTR, build_dataset
from triage.data.split import holdout_hash, load_or_create_splits, select_wave, wave_counts
from triage.data.validate import validate_dataset
from triage.models import registry
from triage.models.baseline_rules import RuleBasedClassifier
from triage.models.export_onnx import OnnxExportError, check_parity, export_to_onnx, onnx_opset
from triage.models.gate import decide_gate, summarize
from triage.models.registry import dump_json, load_champion, make_version, save_version
from triage.models.train import (
    BASELINE_NAME,
    evaluate_on_holdout,
    fit_final,
    train_candidates,
)
from triage.orchestration.reporting import write_reports

logger = logging.getLogger("triage.pipeline")

Step = dict[str, Any]
HOLDOUT_SUMMARY_KEYS = (
    "f2_urgent",
    "recall_urgent",
    "precision_urgent",
    "f1_macro",
    "accuracy",
    "urgent_as_normal_rate",
    "ci95",
    "n_samples",
)


# --- Utilidades ---------------------------------------------------------------------------------
def _class_counts(df: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in df[COL_LABEL].value_counts().sort_index().items()}


def read_json(path: Path) -> dict[str, Any]:
    """Lê um JSON UTF-8 que é um objeto."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _check_wave(wave: int) -> None:
    if not 1 <= wave <= MAX_WAVE:
        msg = f"A onda deve estar entre 1 e {MAX_WAVE}; recebido {wave}."
        raise ValueError(msg)


def _load_data(settings: Settings, wave: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Treino cumulativo da onda, holdout e o ``split_hash`` (lidos dos artefatos em disco)."""
    dataset = pd.read_parquet(settings.processed_dir / DATASET_FILENAME)
    splits = pd.read_parquet(settings.processed_dir / SPLITS_FILENAME)
    train, holdout = select_wave(dataset, splits, wave)
    return train, holdout, holdout_hash(dataset, splits)


def resolve_wave(settings: Settings, wave: int | None) -> int:
    """Onda pedida ou, se ``None``, a próxima: 1 + onda do campeão atual (máximo ``MAX_WAVE``)."""
    if wave is not None:
        _check_wave(wave)
        return wave
    metadata_path = settings.champion_path / METADATA_FILENAME
    if not metadata_path.is_file():
        return 1
    return min(int(read_json(metadata_path).get("wave", 0)) + 1, MAX_WAVE)


# --- 1. Ingestão --------------------------------------------------------------------------------
def ingest(settings: Settings) -> Step:
    """Garante o arquivo bruto (baixa do Kaggle só se faltar) e devolve caminho e SHA-256."""
    path = download_reports(settings.raw_dir)
    return {"raw_path": str(path), "data_sha256": file_sha256(path)}


# --- 2. Dataset e validação ---------------------------------------------------------------------
def build_and_validate(settings: Settings, *, use_severity: bool = True) -> Step:
    """Rotula, limpa, valida e grava ``data/processed/dataset.parquet`` (+ metadados)."""
    path = download_reports(settings.raw_dir)
    raw = load_reports(path)
    dataset = build_dataset(raw, use_severity=use_severity)
    report = validate_dataset(dataset)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(settings.processed_dir / DATASET_FILENAME, index=False)
    conflicts = int(dataset.attrs[CONFLICTS_ATTR])
    dump_json(
        {
            "data_sha256": file_sha256(path),
            "use_severity": use_severity,
            "n_raw": len(raw),
            "n_rows": report.n_rows,
            "class_counts": report.class_counts,
            "conflicts_resolved": conflicts,
        },
        settings.processed_dir / DATASET_META_FILENAME,
    )
    logger.info("Validação ok: %d laudos, classes %s.", report.n_rows, report.class_counts)
    return {
        "n_rows": report.n_rows,
        "class_counts": report.class_counts,
        "conflicts_resolved": conflicts,
    }


# --- 3. Split -----------------------------------------------------------------------------------
def split(settings: Settings) -> Step:
    """Cria o split (holdout + ondas) ou reutiliza o existente (o holdout fica congelado)."""
    dataset = pd.read_parquet(settings.processed_dir / DATASET_FILENAME)
    splits = load_or_create_splits(
        dataset,
        processed_dir=settings.processed_dir,
        state_dir=settings.state_dir,
        seed=settings.seed,
    )
    counts = wave_counts(dataset, splits, MAX_WAVE)
    return {
        "holdout_counts": counts["holdout"],
        "waves_counts": counts["waves"],
        "split_hash": holdout_hash(dataset, splits),
    }


# --- 4. Treino ----------------------------------------------------------------------------------
def _build_metadata(
    *,
    version: str,
    wave: int,
    label_noise: float,
    split_hash: str,
    data_meta: dict[str, Any],
    outcome: Any,  # noqa: ANN401 - TrainingOutcome; evita acoplar a assinatura ao tipo
    model: Any,  # noqa: ANN401
    train: pd.DataFrame,
    holdout: pd.DataFrame,
) -> dict[str, Any]:
    champion = outcome.results[outcome.champion]
    cv_all = {name: r.to_dict() for name, r in outcome.results.items()}
    cv_all[BASELINE_NAME] = outcome.baseline.to_dict()
    return {
        "version": version,
        "wave": wave,
        "label_noise": label_noise,
        "split_hash": split_hash,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_sha256": data_meta["data_sha256"],
        "use_severity": data_meta["use_severity"],
        "candidate": champion.name,
        "hyperparameters": champion.best_params,
        "threshold": champion.threshold,
        "classes": [str(c) for c in model.classes_],
        "cv_metrics": cv_all,
        "holdout_metrics": None,  # preenchido por `evaluate`
        "holdout_metrics_baseline": None,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "counts": {
            "raw": data_meta["n_raw"],
            "labeled": data_meta["n_rows"],
            "conflicts_resolved": data_meta["conflicts_resolved"],
            "wave_train": _class_counts(train),
            "holdout": _class_counts(holdout),
        },
    }


def train(
    settings: Settings, wave: int, *, label_noise: float = 0.0, seed: int | None = None
) -> Step:
    """Treina os candidatos **só com a onda** (CV agrupada), escolhe o campeão e registra a versão.

    ``label_noise`` embaralha essa fração dos rótulos do treino da onda (nunca do holdout):
    existe só para demonstrar que o gate recusa um modelo pior.
    """
    _check_wave(wave)
    if not 0.0 <= label_noise <= LABEL_NOISE_MAX:
        msg = f"label_noise deve estar em [0, {LABEL_NOISE_MAX}]; recebido {label_noise}."
        raise ValueError(msg)
    seed = settings.seed if seed is None else seed
    data_meta = read_json(settings.processed_dir / DATASET_META_FILENAME)
    clean_train, holdout, split_hash = _load_data(settings, wave)
    fit_data = shuffle_labels(clean_train, label_noise, seed)
    logger.info(
        "Onda %d: %d laudos de treino (ruído %.0f%%), %d no holdout.",
        wave,
        len(fit_data),
        label_noise * 100,
        len(holdout),
    )
    outcome = train_candidates(fit_data, seed=seed)
    champion = outcome.results[outcome.champion]
    logger.info("Campeão na CV: %s (limiar %.2f).", champion.name, champion.threshold)
    model = fit_final(champion.estimator, fit_data)
    version = make_version(data_meta["data_sha256"], wave)
    meta = _build_metadata(
        version=version,
        wave=wave,
        label_noise=label_noise,
        split_hash=split_hash,
        data_meta=data_meta,
        outcome=outcome,
        model=model,
        train=clean_train,
        holdout=holdout,
    )
    path = save_version(model, meta, settings.registry_dir)
    logger.info("Versão %s salva em %s.", version, path)
    return {
        "version": version,
        "wave": wave,
        "label_noise": label_noise,
        "candidate": champion.name,
        "cv_f2_urgent": champion.cv["f2_urgent_mean"],
        "split_hash": split_hash,
        "n_train": len(fit_data),
    }


# --- 5. Avaliação no holdout --------------------------------------------------------------------
def evaluate(settings: Settings, version: str) -> Step:
    """Avalia a versão no holdout fixo (uma vez), grava no metadata e escreve o relatório."""
    version_dir = settings.registry_dir / version
    model, meta = load_champion(version_dir)
    clean_train, holdout, split_hash = _load_data(settings, int(meta["wave"]))
    if split_hash != meta["split_hash"]:
        msg = f"O holdout mudou desde o treino da versão {version}; refaça o treino."
        raise RuntimeError(msg)
    metrics = evaluate_on_holdout(model, meta["threshold"], holdout, seed=settings.seed)
    baseline = RuleBasedClassifier().fit(clean_train["text"])
    baseline_metrics = evaluate_on_holdout(
        baseline, DEFAULT_URGENT_THRESHOLD, holdout, seed=settings.seed
    )
    meta["holdout_metrics"] = metrics
    meta["holdout_metrics_baseline"] = baseline_metrics
    dump_json(meta, version_dir / METADATA_FILENAME)
    write_reports(meta, settings.reports_dir)
    return {"version": version, "holdout": {k: metrics[k] for k in HOLDOUT_SUMMARY_KEYS}}


# --- 5b. Exportação ONNX e paridade ---------------------------------------------------------------
def export_onnx(settings: Settings, version: str) -> Step:
    """Exporta a versão do registro para ONNX e mede a paridade (ver :func:`export_onnx_dir`)."""
    return export_onnx_dir(settings, settings.registry_dir / version)


def export_onnx_dir(
    settings: Settings, version_dir: Path, *, write_training_report: bool = True
) -> Step:
    """Exporta o modelo de ``version_dir`` para ONNX e mede a paridade no holdout inteiro.

    Grava ``model.onnx`` na pasta e o bloco ``parity`` (+ ``onnx_opset``) no ``metadata.json``.
    Se a exportação for impossível ou a paridade falhar, o ONNX é descartado e o motivo fica
    registrado: o quality gate recusa a promoção (paridade é requisito). Serve a versões do
    registro e ao campeão (``write_training_report=False``, para não reescrever o relatório).
    """
    model, meta = load_champion(version_dir)
    version = str(meta["version"])
    _, holdout, _ = _load_data(settings, int(meta["wave"]))
    onnx_path = version_dir / ONNX_FILENAME
    meta.pop(ONNX_OPSET_KEY, None)
    try:
        export_to_onnx(model, onnx_path)
        report = check_parity(
            model, onnx_path, holdout[COL_TEXT].astype(str).tolist(), threshold=meta["threshold"]
        )
        parity: dict[str, Any] = report.to_dict()
        meta[ONNX_OPSET_KEY] = onnx_opset(onnx_path)
    except OnnxExportError as exc:
        logger.warning("Exportação ONNX da versão %s falhou: %s", version, exc)
        parity = {"passed": False, "error": str(exc)}
    if not parity["passed"]:
        onnx_path.unlink(missing_ok=True)  # ONNX divergente nunca chega ao campeão
    meta[PARITY_KEY] = parity
    dump_json(meta, version_dir / METADATA_FILENAME)
    if write_training_report and meta.get("holdout_metrics") is not None:
        write_reports(meta, settings.reports_dir)
    logger.info("Paridade ONNX da versão %s: aprovada=%s.", version, parity["passed"])
    return {"version": version, PARITY_KEY: parity}


# --- 6. Quality gate ----------------------------------------------------------------------------
def _candidate_summary(meta: dict[str, Any]) -> dict[str, Any]:
    if meta.get("holdout_metrics") is None:
        msg = f"A versão {meta['version']} ainda não foi avaliada no holdout (rode `evaluate`)."
        raise RuntimeError(msg)
    return summarize(
        version=meta["version"],
        wave=meta.get("wave"),
        metrics=meta["holdout_metrics"],
        split_hash=meta.get("split_hash"),
        parity=meta.get(PARITY_KEY),
    )


def _champion_summary(settings: Settings, split_hash: str, wave: int) -> dict[str, Any] | None:
    """Resumo do campeão **no holdout atual**: reavalia se o hash dele faltar ou divergir."""
    if not (settings.champion_path / METADATA_FILENAME).is_file():
        return None
    model, meta = load_champion(settings.champion_path)
    if meta.get("split_hash") == split_hash and meta.get("holdout_metrics"):
        return summarize(
            version=meta["version"],
            wave=meta.get("wave"),
            metrics=meta["holdout_metrics"],
            split_hash=split_hash,
        )
    logger.info("Reavaliando o campeão %s no holdout atual.", meta["version"])
    _, holdout, _ = _load_data(settings, wave)
    metrics = evaluate_on_holdout(model, meta["threshold"], holdout, seed=settings.seed)
    return summarize(
        version=meta["version"],
        wave=meta.get("wave"),
        metrics=metrics,
        split_hash=split_hash,
        reevaluated=True,
    )


def quality_gate(settings: Settings, version: str) -> Step:
    """Compara candidato e campeão no mesmo holdout; grava ``gate.json`` e a cópia em reports.

    A paridade ONNX do candidato (bloco ``parity`` do metadata) é requisito para promover.
    """
    meta = read_json(settings.registry_dir / version / METADATA_FILENAME)
    candidate = _candidate_summary(meta)
    champion = _champion_summary(settings, str(meta["split_hash"]), int(meta["wave"]))
    decision = decide_gate(candidate, champion)
    result: Step = {
        "version": version,
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "promote": decision["promote"],
        "reasons": decision["reasons"],
        "checks": decision["checks"],
        "candidate": candidate,
        "champion": champion,
    }
    dump_json(result, settings.registry_dir / version / GATE_FILENAME)
    report_dir = settings.reports_dir / GATE_REPORT_SUBDIR
    report_dir.mkdir(parents=True, exist_ok=True)
    dump_json(result, report_dir / f"{version}.json")
    logger.info("Gate da versão %s: promove=%s.", version, decision["promote"])
    return {k: result[k] for k in ("promote", "reasons", "candidate", "champion")}


# --- 7. Promoção --------------------------------------------------------------------------------
def promote(settings: Settings, version: str) -> Step:
    """Promove a versão a campeã (cópia atômica para ``models/champion``)."""
    registry.promote(version, settings.registry_dir, settings.champion_path)
    logger.info("Versão %s promovida a campeã.", version)
    return {"version": version, "champion_path": str(settings.champion_path)}


# --- 8. Recarga da API --------------------------------------------------------------------------
def _post_reload(client: httpx.Client, url: str, token: str) -> Step:
    response = client.post(f"{url.rstrip('/')}{RELOAD_PATH}", headers={ADMIN_TOKEN_HEADER: token})
    response.raise_for_status()
    body = response.json()
    return {
        "previous_version": body.get("previous_version"),
        "current_version": body["current_version"],
    }


def _try_reload(http: httpx.Client, url: str, token: str) -> tuple[Step | None, str]:
    """Uma tentativa: (resultado, "") em caso de sucesso ou (None, erro) se vale repetir."""
    try:
        return _post_reload(http, url, token), ""
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status < 500:  # noqa: PLR2004 - 4xx é erro de configuração, não repete
            msg = f"A API em {url} recusou o reload (HTTP {status}): confira o ADMIN_TOKEN."
            raise RuntimeError(msg) from exc
        return None, f"HTTP {status}"
    except httpx.TransportError as exc:
        return None, type(exc).__name__


def reload_api(
    url: str,
    token: str,
    *,
    retries: int = RELOAD_RETRIES,
    backoff_s: float = RELOAD_BACKOFF_S,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Step:
    """Pede à API que recarregue o campeão (``POST /admin/reload``), com novas tentativas.

    Erros 4xx (token inválido, endpoint desabilitado) não são repetidos. Se a API não
    responder (rede) ou responder 5xx em todas as tentativas, levanta ``RuntimeError``.
    """
    http = client or httpx.Client(timeout=RELOAD_TIMEOUT_S)
    error = "sem tentativas"
    try:
        for attempt in range(1, retries + 1):
            result, error = _try_reload(http, url, token)
            if result is not None:
                return result
            logger.warning("Reload da API falhou (%s); tentativa %d/%d.", error, attempt, retries)
            if attempt < retries:
                sleep(backoff_s)
    finally:
        if client is None:
            http.close()
    msg = f"A API em {url} não respondeu ao reload após {retries} tentativas ({error})."
    raise RuntimeError(msg)


def init_run(log_level: str | None = None) -> Settings:
    """Configura o log e devolve as ``Settings``: primeira linha de cada tarefa da DAG."""
    settings = get_settings()
    logging.basicConfig(
        level=log_level or settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    return settings
