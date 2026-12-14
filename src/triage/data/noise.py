"""Ruído de rótulos para demonstração do quality gate (nunca aplicado ao holdout)."""

import numpy as np
import pandas as pd

from triage.config import COL_LABEL, LABEL_NOISE_MAX


def shuffle_labels(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Embaralha, de forma determinística, ``fraction`` dos rótulos de ``df``.

    Escolhe ``round(fraction * n)`` linhas com a semente e permuta os rótulos entre elas
    (a distribuição de classes se mantém; só a associação laudo-rótulo se perde). Devolve uma
    **cópia**; o DataFrame original não é alterado. Existe só para provar que o gate recusa um
    modelo pior: use-o apenas no treino da onda, jamais no holdout.

    Raises:
        ValueError: se ``fraction`` estiver fora de [0, ``LABEL_NOISE_MAX``].
    """
    if not 0.0 <= fraction <= LABEL_NOISE_MAX:
        msg = f"label_noise deve estar em [0, {LABEL_NOISE_MAX}]; recebido {fraction}."
        raise ValueError(msg)
    noisy = df.copy()
    n_shuffled = round(fraction * len(noisy))
    if n_shuffled < 2:  # noqa: PLR2004 - permutar menos de 2 linhas não muda nada
        return noisy
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(noisy), size=n_shuffled, replace=False)
    labels = noisy[COL_LABEL].to_numpy().copy()
    labels[chosen] = labels[rng.permutation(chosen)]
    noisy[COL_LABEL] = labels
    return noisy
