"""Rotulagem de urgência a partir da coluna ``MeSH``.

Prioridade: termos de descarte são ignorados; depois normal > urgente > atenção (ver
:func:`label_from_mesh`). O rótulo vem
**somente** do MeSH; o texto do laudo nunca é consultado aqui.
"""

from triage.config import (
    DROP_TERMS,
    MESH_ITEM_SEPARATOR,
    MESH_NORMAL_TERM,
    MESH_PART_SEPARATOR,
    MILD_QUALIFIERS,
    URGENT_TERMS,
)
from triage.labels import Label

_URGENT = frozenset(term.casefold() for term in URGENT_TERMS)
_MILD = frozenset(term.casefold() for term in MILD_QUALIFIERS)
_DROP = frozenset(term.casefold() for term in DROP_TERMS)

MeshItem = tuple[str, frozenset[str]]


def parse_mesh(mesh: str) -> list[MeshItem]:
    """Converte ``"Termo/qual1/qual2;Outro"`` em ``[(termo, {qual1, qual2}), (outro, {})]``.

    Espaços ao redor são removidos e tudo é comparado em minúsculas.
    """
    items: list[MeshItem] = []
    for raw_item in mesh.split(MESH_ITEM_SEPARATOR):
        parts = [part.strip().casefold() for part in raw_item.split(MESH_PART_SEPARATOR)]
        if parts[0]:
            items.append((parts[0], frozenset(part for part in parts[1:] if part)))
    return items


def _is_urgent_item(item: MeshItem, *, use_severity: bool) -> bool:
    term, qualifiers = item
    if term not in _URGENT:
        return False
    return not (use_severity and qualifiers & _MILD)


def label_from_mesh(mesh: str, *, use_severity: bool = True) -> Label | None:
    """Deriva o rótulo de urgência de uma string MeSH.

    Args:
        mesh: valor da coluna ``MeSH`` (itens separados por ``;``).
        use_severity: se verdadeiro, achados urgentes com qualificador leve viram atenção.

    Returns:
        O rótulo, ou ``None`` quando o laudo deve ser descartado (vazio ou só termos de
        indexação/qualidade técnica).
    """
    items = parse_mesh(mesh)
    terms = {term for term, _ in items} - _DROP
    if not terms:
        return None
    if terms <= {MESH_NORMAL_TERM}:
        return Label.NORMAL
    if any(_is_urgent_item(item, use_severity=use_severity) for item in items):
        return Label.URGENT
    return Label.ATTENTION
