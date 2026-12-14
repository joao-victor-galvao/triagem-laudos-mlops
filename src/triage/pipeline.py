"""Pipeline de treino por onda: ingestão -> dataset -> validação -> split -> modelos -> registro.

Uso::

    python -m triage.pipeline train --wave 1 [--promote] [--no-severity]

Os logs nunca incluem texto de laudo.
"""

import argparse
import logging
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn

from triage.config import (
    COL_LABEL,
    DEFAULT_URGENT_THRESHOLD,
    WAVE_FRACTIONS,
    Settings,
    get_settings,
)
from triage.data.ingest import download_reports, file_sha256, load_reports
from triage.data.preprocess import CONFLICTS_ATTR, build_dataset
from triage.data.split import load_or_create_splits, select_wave
from triage.data.validate import validate_dataset
from triage.models.baseline_rules import RuleBasedClassifier
from triage.models.registry import dump_json, make_version, promote, save_version
from triage.models.train import (
    BASELINE_NAME,
    TrainingOutcome,
    evaluate_on_holdout,
    fit_final,
    train_candidates,
)

logger = logging.getLogger("triage.pipeline")

REPORT_SUBDIR = "training"
LATEST_REPORT = "latest.md"


@dataclass
class PreparedData:
    """Saída das etapas de dados."""

    dataset: pd.DataFrame
    splits: pd.DataFrame
    data_sha256: str
    n_raw: int
    conflicts: int


def prepare_data(settings: Settings, *, use_severity: bool) -> PreparedData:
    """Ingestão, construção do dataset, validação e split (criado ou reutilizado)."""
    path = download_reports(settings.raw_dir)
    raw = load_reports(path)
    dataset = build_dataset(raw, use_severity=use_severity)
    report = validate_dataset(dataset)
    logger.info("Validação ok: %d laudos, classes %s.", report.n_rows, report.class_counts)
    splits = load_or_create_splits(
        dataset,
        processed_dir=settings.processed_dir,
        state_dir=settings.state_dir,
        seed=settings.seed,
    )
    return PreparedData(
        dataset, splits, file_sha256(path), len(raw), int(dataset.attrs[CONFLICTS_ATTR])
    )


def _class_counts(df: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in df[COL_LABEL].value_counts().sort_index().items()}


def build_metadata(
    *,
    version: str,
    wave: int,
    data: PreparedData,
    outcome: TrainingOutcome,
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    champion_model: Any,  # noqa: ANN401
    holdout_metrics: dict[str, Any],
    baseline_holdout: dict[str, Any],
    use_severity: bool,
) -> dict[str, Any]:
    """Metadados completos de uma versão (também base do relatório de treino)."""
    champion = outcome.results[outcome.champion]
    cv_all = {name: r.to_dict() for name, r in outcome.results.items()}
    cv_all[BASELINE_NAME] = outcome.baseline.to_dict()
    return {
        "version": version,
        "wave": wave,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_sha256": data.data_sha256,
        "use_severity": use_severity,
        "candidate": champion.name,
        "hyperparameters": champion.best_params,
        "threshold": champion.threshold,
        "classes": [str(c) for c in champion_model.classes_],
        "cv_metrics": cv_all,
        "holdout_metrics": holdout_metrics,
        "holdout_metrics_baseline": baseline_holdout,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "counts": {
            "raw": data.n_raw,
            "labeled": len(data.dataset),
            "conflicts_resolved": data.conflicts,
            "wave_train": _class_counts(train),
            "holdout": _class_counts(holdout),
        },
    }


def _pct(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def _ci(metrics: dict[str, Any], key: str) -> str:
    low, high = metrics["ci95"][key]
    return f"{_pct(metrics[key])} (IC 95%: {_pct(low)} a {_pct(high)})"


def render_markdown(meta: dict[str, Any]) -> str:
    """Resumo legível do treino em PT-BR."""
    rows = [
        "| Candidato | F2 urgente (CV, média ± dp) | Recall urgente | F1 macro | Limiar |",
        "|---|---|---|---|---|",
    ]
    for name, res in meta["cv_metrics"].items():
        cv = res["cv"]
        mark = " **(campeão)**" if name == meta["candidate"] else ""
        rows.append(
            f"| {name}{mark} | {cv['f2_urgent_mean']:.3f} ± {cv['f2_urgent_std']:.3f} "
            f"| {cv['recall_urgent']:.3f} | {cv['f1_macro']:.3f} | {res['threshold']:.2f} |"
        )
    hold, base = meta["holdout_metrics"], meta["holdout_metrics_baseline"]
    lines = [
        "# Relatório de treino",
        "",
        f"- Versão: `{meta['version']}` (onda {meta['wave']})",
        f"- Dados: {meta['counts']['labeled']} laudos rotulados de {meta['counts']['raw']} brutos; "
        f"{meta['counts']['conflicts_resolved']} rótulos ajustados por conflito; "
        f"regra de gravidade: {'sim' if meta['use_severity'] else 'não'}",
        f"- Treino da onda: {meta['counts']['wave_train']}",
        f"- Holdout: {meta['counts']['holdout']}",
        "",
        "## Validação cruzada agrupada (só treino)",
        "",
        *rows,
        "",
        f"## Holdout (uma única avaliação) - campeão `{meta['candidate']}`",
        "",
        f"- F2 urgente: {_ci(hold, 'f2_urgent')}",
        f"- Recall urgente: {_ci(hold, 'recall_urgent')}",
        f"- Precisão urgente: {_pct(hold['precision_urgent'])}",
        f"- F1 macro: {_pct(hold['f1_macro'])}; acurácia: {_pct(hold['accuracy'])}",
        f"- Urgente previsto como normal: {_pct(hold['urgent_as_normal_rate'])}",
        f"- Matriz de confusão ({', '.join(hold['confusion_order'])}): {hold['confusion_matrix']}",
        "",
        "## Holdout - baseline de regras (referência)",
        "",
        f"- F2 urgente: {_ci(base, 'f2_urgent')}",
        f"- Recall urgente: {_ci(base, 'recall_urgent')}",
        f"- Urgente previsto como normal: {_pct(base['urgent_as_normal_rate'])}",
        "",
    ]
    return "\n".join(lines)


def write_reports(meta: dict[str, Any], reports_dir: Path) -> Path:
    """Grava ``reports/training/<versão>.json`` e ``latest.md``."""
    target = reports_dir / REPORT_SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    dump_json(meta, target / f"{meta['version']}.json")
    (target / LATEST_REPORT).write_text(render_markdown(meta), encoding="utf-8")
    return target


def run_training(
    wave: int, *, promote_champion: bool, use_severity: bool, settings: Settings | None = None
) -> dict[str, Any]:
    """Executa o pipeline completo e devolve os metadados da versão gerada."""
    settings = settings or get_settings()
    data = prepare_data(settings, use_severity=use_severity)
    train, holdout = select_wave(data.dataset, data.splits, wave)
    logger.info("Onda %d: %d laudos de treino, %d no holdout.", wave, len(train), len(holdout))
    outcome = train_candidates(train, seed=settings.seed)
    champion = outcome.results[outcome.champion]
    logger.info("Campeão na CV: %s (limiar %.2f).", champion.name, champion.threshold)
    model = fit_final(champion.estimator, train)
    holdout_metrics = evaluate_on_holdout(model, champion.threshold, holdout, seed=settings.seed)
    baseline = RuleBasedClassifier().fit(train["text"])
    baseline_holdout = evaluate_on_holdout(
        baseline, DEFAULT_URGENT_THRESHOLD, holdout, seed=settings.seed
    )
    version = make_version(data.data_sha256, wave)
    meta = build_metadata(
        version=version,
        wave=wave,
        data=data,
        outcome=outcome,
        train=train,
        holdout=holdout,
        champion_model=model,
        holdout_metrics=holdout_metrics,
        baseline_holdout=baseline_holdout,
        use_severity=use_severity,
    )
    path = save_version(model, meta, settings.registry_dir)
    write_reports(meta, settings.reports_dir)
    logger.info("Versão %s salva em %s.", version, path)
    if promote_champion:
        promote(version, settings.registry_dir, settings.champion_path)
        logger.info("Versão %s promovida a campeã.", version)
    return meta


def build_parser() -> argparse.ArgumentParser:
    """Parser do CLI."""
    parser = argparse.ArgumentParser(prog="python -m triage.pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="treina os candidatos para uma onda")
    train.add_argument("--wave", type=int, required=True, choices=range(1, len(WAVE_FRACTIONS) + 1))
    train.add_argument("--promote", action="store_true", help="promove a versão a campeã")
    train.add_argument("--no-severity", action="store_true", help="desliga a regra de gravidade")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI."""
    args = build_parser().parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run_training(
        args.wave,
        promote_champion=args.promote,
        use_severity=not args.no_severity,
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
