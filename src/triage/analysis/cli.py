"""CLI da avaliação do dataset: ``python -m triage.analysis <subcomando>``.

Os subcomandos gravam ``reports/dataset/*.json`` e figuras ``.png``. ``review-sample`` imprime os
laudos **no terminal** (para leitura); nada de texto de laudo é gravado em disco.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from triage.analysis import plots
from triage.analysis.agreement import agreement_report, merge_labels
from triage.analysis.baseline import baseline_gain
from triage.analysis.common import (
    champion_spec,
    load_raw,
    load_train_holdout,
    output_dir,
    write_result,
)
from triage.analysis.coverage import length_and_sections, section_dependence
from triage.analysis.grouping import grouped_vs_naive
from triage.analysis.learning_curve import learning_curve
from triage.analysis.review import (
    COL_DIRECTION,
    assemble_review,
    discordances,
    sample_cases,
    summarize_review,
    validate_review,
)
from triage.analysis.second_labeler import download_llm_labels, load_llm_labels
from triage.analysis.severity import severity_sensitivity
from triage.analysis.stats import half_width
from triage.config import (
    BASELINE_MIN_GAIN,
    COL_UID,
    LLM_LABEL_COLUMNS,
    LLM_PRESENT,
    METADATA_FILENAME,
    REVIEW_FILENAME,
    URGENT_CI_MAX_HALF_WIDTH,
    Settings,
    get_settings,
)
from triage.data.preprocess import build_dataset
from triage.models.registry import load_champion
from triage.orchestration.steps import read_json

logger = logging.getLogger("triage.analysis")


def _merged(settings: Settings, raw: pd.DataFrame, *, use_severity: bool = True) -> pd.DataFrame:
    llm = load_llm_labels(download_llm_labels(settings.external_dir))
    return merge_labels(build_dataset(raw, use_severity=use_severity), llm)


def run_download(settings: Settings) -> None:
    """Baixa (se faltar) os rótulos do LLM para ``data/external``."""
    path = download_llm_labels(settings.external_dir)
    logger.info("Rótulos do LLM em %s.", path)


def run_learning_curve(settings: Settings) -> None:
    """Curva de aprendizado do campeão (frações 25, 50, 75 e 100 por cento do treino)."""
    train, holdout = load_train_holdout(settings, load_raw(settings))
    curve = learning_curve(train, holdout, champion_spec(settings), seed=settings.seed)
    write_result(settings, "learning_curve", curve)
    plots.plot_learning_curve(curve, output_dir(settings) / "learning_curve.png")


def run_urgent_ci(settings: Settings) -> None:
    """Meia largura do IC 95% do campeão no holdout (lida do ``metadata.json`` do campeão)."""
    meta = read_json(settings.champion_path / METADATA_FILENAME)
    holdout = meta["holdout_metrics"]
    result: dict[str, Any] = {
        "version": meta["version"],
        "n_samples": holdout["n_samples"],
        "criterion_max_half_width": URGENT_CI_MAX_HALF_WIDTH,
    }
    for name in ("recall_urgent", "f2_urgent"):
        interval = tuple(holdout["ci95"][name])
        result[name] = {
            "value": holdout[name],
            "ci95": list(interval),
            "half_width": half_width((interval[0], interval[1])),
            "passes_criterion": half_width((interval[0], interval[1])) <= URGENT_CI_MAX_HALF_WIDTH,
        }
    write_result(settings, "urgent_ci", result)


def run_agreement(settings: Settings) -> None:
    """Concordância MeSH x LLM, com e sem a regra de gravidade."""
    raw = load_raw(settings)
    reports = {
        "Com regra de gravidade": agreement_report(_merged(settings, raw), raw),
        "Sem regra de gravidade": agreement_report(_merged(settings, raw, use_severity=False), raw),
    }
    write_result(
        settings,
        "label_agreement",
        {
            "with_severity": reports["Com regra de gravidade"],
            "without_severity": reports["Sem regra de gravidade"],
        },
    )
    plots.plot_agreement(reports, output_dir(settings) / "label_agreement.png")


def _present_findings(llm: pd.DataFrame, uid: int) -> str:
    row = llm[llm["report_id"] == uid].iloc[0]
    return ", ".join(c for c in LLM_LABEL_COLUMNS if row[c] == LLM_PRESENT) or "(nenhum)"


def run_review_sample(settings: Settings) -> None:
    """Imprime no terminal os casos sorteados (texto só na tela, nunca em disco)."""
    raw = load_raw(settings)
    llm = load_llm_labels(download_llm_labels(settings.external_dir))
    sample = sample_cases(merge_labels(build_dataset(raw), llm), settings.seed)
    by_uid = raw.set_index(COL_UID)
    for _, case in sample.iterrows():
        uid = int(case[COL_UID])
        row = by_uid.loc[uid]
        print(f"=== {uid} | {case[COL_DIRECTION]} | mesh={case['label']} llm={case['llm_label']}")
        print(f"MeSH: {row['MeSH']}")
        print(f"LLM presente: {_present_findings(llm, uid)}")
        print(f"FINDINGS: {row['findings']}")
        print(f"IMPRESSION: {row['impression']}")


def run_review_assemble(settings: Settings, verdicts_path: str) -> None:
    """Monta ``manual_review.csv`` a partir de um CSV ``report_id,verdict,reason_code``."""
    raw = load_raw(settings)
    sample = sample_cases(_merged(settings, raw), settings.seed)
    verdicts = pd.read_csv(verdicts_path)
    review = assemble_review(sample, raw, verdicts)
    review.to_csv(output_dir(settings) / REVIEW_FILENAME, index=False)
    logger.info("Revisão gravada: %d casos.", len(review))


def run_review_summary(settings: Settings) -> None:
    """Resume ``manual_review.csv`` (contagens, taxa de ruído com IC de Wilson)."""
    raw = load_raw(settings)
    merged = _merged(settings, raw)
    review = pd.read_csv(output_dir(settings) / REVIEW_FILENAME)
    validate_review(review)
    cases = discordances(merged)
    population = {direction: len(part) for direction, part in cases.items()}
    agreement = agreement_report(merged, raw)["urgent_axis"]
    write_result(
        settings,
        "manual_review_summary",
        summarize_review(review, population, agreement["both_urgent"]),
    )


def run_severity(settings: Settings) -> None:
    """Candidato campeão treinado com e sem a regra de gravidade."""
    raw = load_raw(settings)
    result = severity_sensitivity(
        load_train_holdout(settings, raw, use_severity=True),
        load_train_holdout(settings, raw, use_severity=False),
        champion_spec(settings),
        seed=settings.seed,
    )
    write_result(settings, "severity_sensitivity", result)


def run_baseline_gain(settings: Settings) -> None:
    """Ganho do ML sobre o baseline de regras (treino completo e campeão versionado)."""
    train, holdout = load_train_holdout(settings, load_raw(settings))
    result = baseline_gain(train, holdout, champion_spec(settings), seed=settings.seed)
    meta = read_json(settings.champion_path / METADATA_FILENAME)
    ml, rules = meta["holdout_metrics"], meta["holdout_metrics_baseline"]
    result["champion_versioned"] = {
        "version": meta["version"],
        "ml_f2_urgent": ml["f2_urgent"],
        "baseline_f2_urgent": rules["f2_urgent"],
        "f2_gain": ml["f2_urgent"] - rules["f2_urgent"],
        "passes_criterion": bool(ml["f2_urgent"] - rules["f2_urgent"] >= BASELINE_MIN_GAIN),
    }
    write_result(settings, "baseline_gain", result)


def run_grouping(settings: Settings) -> None:
    """CV agrupada x ingênua e estatística de duplicados."""
    train, _ = load_train_holdout(settings, load_raw(settings))
    write_result(settings, "grouped_vs_naive", grouped_vs_naive(train, champion_spec(settings)))


def run_coverage(settings: Settings) -> None:
    """Comprimento, seções presentes e dependência da impressão."""
    raw = load_raw(settings)
    dataset = build_dataset(raw)
    _, holdout = load_train_holdout(settings, raw)
    model, meta = load_champion(settings.champion_path)
    result = {
        "dataset": length_and_sections(dataset, raw),
        "section_dependence": section_dependence(
            model, float(meta["threshold"]), holdout, raw, seed=settings.seed
        ),
    }
    write_result(settings, "coverage", result)
    plots.plot_text_length(dataset, output_dir(settings) / "text_length.png")


ALL_STEPS: dict[str, Callable[[Settings], None]] = {
    "urgent-ci": run_urgent_ci,
    "agreement": run_agreement,
    "baseline-gain": run_baseline_gain,
    "grouped-vs-naive": run_grouping,
    "coverage": run_coverage,
    "learning-curve": run_learning_curve,
    "severity": run_severity,
}
"""Análises automáticas (as da revisão manual dependem da adjudicação e rodam à parte)."""


def run_all(settings: Settings) -> None:
    """Roda todas as análises automáticas em sequência."""
    for name, func in ALL_STEPS.items():
        logger.info("Análise: %s", name)
        func(settings)


COMMANDS: dict[str, Callable[[Settings], None]] = {
    **ALL_STEPS,
    "all": run_all,
    "download-llm-labels": run_download,
    "review-sample": run_review_sample,
    "review-summary": run_review_summary,
}


def build_parser() -> argparse.ArgumentParser:
    """Parser do CLI."""
    parser = argparse.ArgumentParser(prog="python -m triage.analysis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download-llm-labels", help="baixa os rótulos do LLM (opcional)")
    for name, func in ALL_STEPS.items():
        summary = (func.__doc__ or "").strip().splitlines()[0]
        commands.add_parser(name, help=summary.replace("%", "%%"))  # argparse formata o help com %
    commands.add_parser("all", help="roda todas as análises automáticas")
    commands.add_parser("review-sample", help="imprime os casos sorteados para leitura")
    assemble = commands.add_parser("review-assemble", help="monta manual_review.csv")
    assemble.add_argument("--verdicts", required=True, help="CSV report_id,verdict,reason_code")
    commands.add_parser("review-summary", help="resume manual_review.csv")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI."""
    args = build_parser().parse_args(argv)
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "review-assemble":
        run_review_assemble(settings, args.verdicts)
    else:
        COMMANDS[args.command](settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
