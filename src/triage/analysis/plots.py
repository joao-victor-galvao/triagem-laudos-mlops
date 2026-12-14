"""Figuras da avaliação do dataset (matplotlib, backend sem tela)."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from triage.config import COL_LABEL, COL_TEXT

DPI = 130
COLORS = {"cv": "#4C78A8", "holdout": "#F58518", "grid": "#D9D9D9"}


def plot_learning_curve(curve: dict[str, Any], path: Path) -> None:
    """F2 e recall do urgente por fração do treino: CV (média ± dp) e holdout (IC 95%)."""
    points = curve["points"]
    n_train = [p["n_train"] for p in points]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    series = (
        ("F2 da classe urgente", "f2_urgent_mean", "f2_urgent_std", "f2_urgent"),
        (
            "Recall da classe urgente",
            "recall_urgent_fold_mean",
            "recall_urgent_fold_std",
            "recall_urgent",
        ),
    )
    for ax, (title, mean_key, std_key, holdout_key) in zip(axes, series, strict=True):
        ax.errorbar(
            n_train,
            [p["cv"][mean_key] for p in points],
            yerr=[p["cv"][std_key] for p in points],
            marker="o",
            capsize=3,
            color=COLORS["cv"],
            label="CV no treino (média ± dp)",
        )
        low = [p["holdout"]["ci95"][holdout_key][0] for p in points]
        high = [p["holdout"]["ci95"][holdout_key][1] for p in points]
        values = [p["holdout"][holdout_key] for p in points]
        ax.errorbar(
            [n + 15 for n in n_train],
            values,
            yerr=[np.subtract(values, low), np.subtract(high, values)],
            marker="s",
            capsize=3,
            color=COLORS["holdout"],
            label="Holdout (IC 95% bootstrap)",
        )
        ax.set_title(title)
        ax.set_xlabel("Laudos de treino (25%, 50%, 75%, 100%)")
        ax.set_xticks(n_train)
        ax.grid(color=COLORS["grid"], linewidth=0.6)
    axes[0].set_ylabel("Valor da métrica")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_agreement(reports: dict[str, dict[str, Any]], path: Path) -> None:
    """Matrizes de confusão MeSH (linhas) x LLM (colunas), uma por versão da regra."""
    fig, axes = plt.subplots(1, len(reports), figsize=(5.2 * len(reports), 4.4))
    for ax, (title, report) in zip(np.atleast_1d(axes), reports.items(), strict=True):
        matrix = np.asarray(report["confusion_matrix_mesh_rows_llm_cols"])
        labels = report["confusion_order"]
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Rótulo do LLM")
        ax.set_ylabel("Rótulo MeSH")
        ax.set_title(f"{title}\nconcordância {report['accuracy']:.1%}, kappa {report['kappa']:.2f}")
        for (i, j), value in np.ndenumerate(matrix):
            dark = value > matrix.max() / 2
            ax.text(j, i, str(value), ha="center", va="center", color="white" if dark else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_text_length(dataset: pd.DataFrame, path: Path) -> None:
    """Histograma do comprimento (palavras) por classe."""
    words = dataset[COL_TEXT].map(lambda text: len(text.split()))
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, float(words.quantile(0.99)), 40).tolist()
    for label, part in dataset.groupby(COL_LABEL):
        ax.hist(words[part.index], bins=bins, alpha=0.55, label=str(label))
    ax.set_xlabel("Palavras por laudo (findings + impression)")
    ax.set_ylabel("Laudos")
    ax.legend()
    ax.grid(color=COLORS["grid"], linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
