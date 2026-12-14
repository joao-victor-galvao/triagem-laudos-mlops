"""Relatório legível (JSON + Markdown em PT-BR) do treino de uma versão."""

from pathlib import Path
from typing import Any

from triage.config import TRAINING_LATEST_REPORT, TRAINING_REPORT_SUBDIR
from triage.models.registry import dump_json


def _pct(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def _ci(metrics: dict[str, Any], key: str) -> str:
    low, high = metrics["ci95"][key]
    return f"{_pct(metrics[key])} (IC 95%: {_pct(low)} a {_pct(high)})"


def _parity_lines(parity: dict[str, Any] | None) -> list[str]:
    if parity is None:
        return []
    if "error" in parity:
        return ["## Paridade ONNX", "", f"- Exportação falhou: {parity['error']}", ""]
    return [
        "## Paridade ONNX (holdout inteiro)",
        "",
        f"- Concordância de classe (com o limiar): {parity['class_agreement']:.4%} "
        f"({parity['n_disagreements']} divergências em {parity['n_samples']} laudos)",
        f"- Diferença absoluta de probabilidade: máx. {parity['max_abs_prob_diff']:.2e}, "
        f"média {parity['mean_abs_prob_diff']:.2e}",
        f"- Critério (concordância >= {parity['min_agreement']:.1%} e máx. < "
        f"{parity['max_prob_diff']:.0e}): **{'aprovado' if parity['passed'] else 'reprovado'}**",
        "",
    ]


def render_markdown(meta: dict[str, Any]) -> str:
    """Resumo legível do treino em PT-BR (exige as métricas de holdout já preenchidas)."""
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
        f"- Ruído de rótulos no treino: {_pct(meta['label_noise'])}",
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
        *_parity_lines(meta.get("parity")),
    ]
    return "\n".join(lines)


def write_reports(meta: dict[str, Any], reports_dir: Path) -> Path:
    """Grava ``reports/training/<versão>.json`` e ``latest.md``."""
    target = reports_dir / TRAINING_REPORT_SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    dump_json(meta, target / f"{meta['version']}.json")
    (target / TRAINING_LATEST_REPORT).write_text(render_markdown(meta), encoding="utf-8")
    return target
