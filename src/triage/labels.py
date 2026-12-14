"""Rótulos de urgência e sua ordem de gravidade."""

from enum import StrEnum


class Label(StrEnum):
    """Classe de urgência de um laudo. Os valores são ASCII e estáveis (contrato da API)."""

    NORMAL = "normal"
    ATTENTION = "atencao"
    URGENT = "urgente"


DISPLAY_NAMES: dict[Label, str] = {
    Label.NORMAL: "Normal",
    Label.ATTENTION: "Atenção",
    Label.URGENT: "Urgente",
}
"""Nomes de exibição em PT-BR (a API usa os valores ASCII)."""

SEVERITY_ORDER: tuple[Label, ...] = (Label.NORMAL, Label.ATTENTION, Label.URGENT)
"""Da menos para a mais grave. A posição é o ``rank`` de gravidade."""

LABEL_VALUES: tuple[str, ...] = tuple(label.value for label in SEVERITY_ORDER)


def severity_rank(label: Label | str) -> int:
    """Posição do rótulo em :data:`SEVERITY_ORDER` (maior = mais grave)."""
    return SEVERITY_ORDER.index(Label(label))
