"""Baseline de regras por palavra-chave, sem ML, com negação simples.

É a régua que o modelo de ML precisa superar. Segue a API de estimador do scikit-learn
(``fit``, ``predict``, ``predict_proba``, ``classes_``) para entrar na mesma avaliação.
"""

import re
from collections.abc import Iterable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from triage.config import NEGATION_WINDOW
from triage.labels import LABEL_VALUES, Label

URGENT_KEYWORDS: tuple[str, ...] = (
    "pneumothorax",
    "effusion",
    "effusions",
    "airspace disease",
    "pulmonary edema",
    "edema",
    "congestion",
    "pneumonia",
    "consolidation",
    "infiltrate",
    "infiltrates",
    "mass",
    "masses",
    "heart failure",
    "fracture",
    "fractures",
)
"""Achados agudos (inglês, sobre o texto já limpo)."""

ATTENTION_KEYWORDS: tuple[str, ...] = (
    "opacity",
    "opacities",
    "atelectasis",
    "cardiomegaly",
    "enlarged",
    "granuloma",
    "granulomas",
    "granulomatous",
    "calcification",
    "calcifications",
    "calcified",
    "scoliosis",
    "degenerative",
    "nodule",
    "nodules",
    "scarring",
    "scar",
    "emphysema",
    "hyperinflation",
    "hyperinflated",
    "thickening",
    "tortuous",
    "hernia",
    "deformity",
    "osteophytes",
    "copd",
    "fibrosis",
    "bronchiectasis",
    "elevated",
    "prominent",
)
"""Achados que pedem atenção, mas não são agudos."""

NEGATION_CUES: tuple[tuple[str, ...], ...] = (
    ("no",),
    ("without",),
    ("negative", "for"),
    ("free", "of"),
    ("resolved",),
)

_SENTENCE_BREAK = re.compile(r"[.;:]")
_TOKEN = re.compile(r"[a-z']+")


def _tokenize_sentences(text: str) -> list[list[str]]:
    """Divide o texto em sentenças e cada sentença em tokens (a negação não cruza sentenças)."""
    return [_TOKEN.findall(part) for part in _SENTENCE_BREAK.split(text)]


def _contains_sequence(tokens: list[str], sequence: tuple[str, ...]) -> bool:
    size = len(sequence)
    return any(tuple(tokens[i : i + size]) == sequence for i in range(len(tokens) - size + 1))


def _is_negated(window: list[str]) -> bool:
    return any(_contains_sequence(window, cue) for cue in NEGATION_CUES)


def _positive_hits(tokens: list[str], keywords: Iterable[str], window: int) -> bool:
    """Há alguma palavra-chave não negada na sentença?"""
    for keyword in keywords:
        words = tuple(keyword.split())
        for start in range(len(tokens) - len(words) + 1):
            if tuple(tokens[start : start + len(words)]) != words:
                continue
            if not _is_negated(tokens[max(0, start - window) : start]):
                return True
    return False


def _any_positive(sentences: list[list[str]], keywords: Iterable[str], window: int) -> bool:
    keyword_list = list(keywords)
    return any(_positive_hits(tokens, keyword_list, window) for tokens in sentences)


def classify_text(text: str, window: int = NEGATION_WINDOW) -> Label:
    """Classifica um texto limpo: urgente > atenção > normal."""
    sentences = _tokenize_sentences(text)
    if _any_positive(sentences, URGENT_KEYWORDS, window):
        return Label.URGENT
    if _any_positive(sentences, ATTENTION_KEYWORDS, window):
        return Label.ATTENTION
    return Label.NORMAL


class RuleBasedClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Classificador de regras compatível com o scikit-learn (``fit`` não faz nada)."""

    def __init__(self, window: int = NEGATION_WINDOW) -> None:
        """Define a janela (em tokens) em que uma negação anula um termo."""
        self.window = window

    def fit(self, X: Iterable[str], y: object = None) -> "RuleBasedClassifier":  # noqa: N803
        """Não treina; só fixa ``classes_`` (ordenadas, como o scikit-learn faz)."""
        self.classes_ = np.array(sorted(LABEL_VALUES))
        return self

    def predict(self, X: Iterable[str]) -> np.ndarray:  # noqa: N803
        """Rótulos previstos (strings)."""
        return np.array([classify_text(str(text), self.window).value for text in X])

    def predict_proba(self, X: Iterable[str]) -> np.ndarray:  # noqa: N803
        """Probabilidades one-hot na ordem de ``classes_``."""
        predicted = self.predict(X)
        onehot: np.ndarray = (predicted[:, None] == self.classes_[None, :]).astype(float)
        return onehot
