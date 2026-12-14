"""Contratos de entrada e saída da API (exemplos escritos para o projeto, não do dataset)."""

from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
)

from triage.config import MAX_BATCH, MAX_TEXT_CHARS
from triage.labels import DISPLAY_NAMES, Label

EXAMPLE_REPORT = (
    "Frontal and lateral views of the chest. There is a moderate right pleural effusion "
    "with adjacent basilar consolidation. The cardiac silhouette is mildly enlarged. "
    "No pneumothorax is seen."
)
EXAMPLE_PROBABILITIES: dict[str, JsonValue] = {"atencao": 0.31, "normal": 0.05, "urgente": 0.64}

ReportText = Annotated[str, StringConstraints(min_length=1, max_length=MAX_TEXT_CHARS)]


def _reject_blank(value: str) -> str:
    if not value.strip():
        msg = "o texto do laudo não pode conter só espaços"
        raise ValueError(msg)
    return value


class PredictRequest(BaseModel):
    """Um laudo a classificar."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"text": EXAMPLE_REPORT}]})

    text: ReportText = Field(
        description=f"Texto do laudo, de 1 a {MAX_TEXT_CHARS} caracteres, sem ser só espaços."
    )

    _check_text = field_validator("text")(_reject_blank)


class BatchRequest(BaseModel):
    """Vários laudos, classificados numa única chamada vetorizada."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"texts": [EXAMPLE_REPORT, "The lungs are clear. The heart is normal."]}]
        }
    )

    texts: list[ReportText] = Field(
        min_length=1,
        max_length=MAX_BATCH,
        description=f"De 1 a {MAX_BATCH} laudos.",
    )

    @field_validator("texts")
    @classmethod
    def _check_texts(cls, values: list[str]) -> list[str]:
        for value in values:
            _reject_blank(value)
        return values


class PredictionItem(BaseModel):
    """Classificação de um laudo."""

    label: Label = Field(description="Classe prevista (valor estável, ASCII).")
    label_display: str = Field(description="Nome de exibição em PT-BR.")
    probabilities: dict[str, float] = Field(description="Probabilidade de cada classe.")

    @classmethod
    def build(cls, label: Label, probabilities: dict[str, float]) -> "PredictionItem":
        """Monta o item a partir do rótulo e das probabilidades."""
        return cls(label=label, label_display=DISPLAY_NAMES[label], probabilities=probabilities)


class PredictResponse(PredictionItem):
    """Resposta de ``POST /predict``."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "label": "urgente",
                    "label_display": "Urgente",
                    "probabilities": EXAMPLE_PROBABILITIES,
                    "urgent_threshold": 0.4,
                    "model_version": "20261214T154510Z-2c2fdcf3-w1",
                    "backend": "sklearn",
                    "latency_ms": 1.8,
                }
            ]
        }
    )

    urgent_threshold: float = Field(description="Limiar de P(urgente) do modelo em uso.")
    model_version: str = Field(description="Versão do modelo que respondeu.")
    backend: str = Field(description="Backend de inferência efetivamente usado.")
    latency_ms: float = Field(description="Tempo de inferência do modelo, em milissegundos.")


class BatchResponse(BaseModel):
    """Resposta de ``POST /predict/batch``."""

    predictions: list[PredictionItem] = Field(description="Uma classificação por laudo, na ordem.")
    model_version: str
    backend: str
    latency_ms: float = Field(description="Tempo de inferência do lote inteiro, em ms.")


class HealthResponse(BaseModel):
    """Resposta de ``GET /health``."""

    status: str = Field(examples=["ok"])


class ReadyResponse(BaseModel):
    """Resposta de ``GET /ready``."""

    status: str = Field(examples=["ready"])
    model_version: str


class ModelInfo(BaseModel):
    """Resposta de ``GET /model``."""

    version: str
    candidate: str = Field(description="Algoritmo do campeão (ex.: logreg).")
    wave: int = Field(description="Onda de dados usada no treino.")
    created_at: str = Field(description="Data de treino (ISO 8601, UTC).")
    urgent_threshold: float
    classes: list[str]
    backend: str
    holdout_metrics: dict[str, Any] = Field(
        description="Métricas no holdout, com IC 95% (bootstrap) para F2 e recall de urgente."
    )


class ReloadResponse(BaseModel):
    """Resposta de ``POST /admin/reload``."""

    previous_version: str | None
    current_version: str


class ErrorBody(BaseModel):
    """Detalhe de um erro."""

    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """Formato padronizado de erro."""

    error: ErrorBody
