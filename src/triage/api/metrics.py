"""Métricas Prometheus da API.

Cada aplicação cria o próprio :class:`ApiMetrics` (com um ``CollectorRegistry`` isolado), então
testes e várias instâncias não compartilham estado global.

Regras de cardinalidade e privacidade:

* ``route`` é o **template** da rota (``/predict``), nunca o caminho cru; sem rota casada vale
  ``"unmatched"``. ``method`` fora da lista padrão vira ``"OTHER"``.
* Nenhum rótulo contém texto de laudo; só classes, versões e nomes de backend/endpoint.
* ``/metrics`` e ``/health`` entram em ``http_requests_total`` (são requisições HTTP), mas nunca em
  ``predictions_total``.
"""

from collections.abc import Iterable, Sequence

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from triage.config import (
    CONFIDENCE_BUCKETS,
    LATENCY_BUCKETS_S,
    METRIC_OTHER_METHOD,
    TEXT_LENGTH_BUCKETS,
)
from triage.inference.predictor import Prediction, Predictor
from triage.labels import LABEL_VALUES

KNOWN_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
RELOAD_SUCCESS = "success"
RELOAD_FAILURE = "failure"


class ApiMetrics:
    """Coletores Prometheus da API, num registro próprio."""

    content_type = CONTENT_TYPE_LATEST

    def __init__(self) -> None:
        """Cria o registro e todos os coletores."""
        self.registry = CollectorRegistry()
        self.http_requests = Counter(
            "http_requests_total",
            "Requisições HTTP por método, rota (template) e status.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.http_duration = Histogram(
            "http_request_duration_seconds",
            "Duração das requisições HTTP (s), por método e rota (template).",
            ["method", "route"],
            buckets=LATENCY_BUCKETS_S,
            registry=self.registry,
        )
        self.in_flight = Gauge(
            "http_requests_in_flight",
            "Requisições HTTP em andamento.",
            registry=self.registry,
        )
        self.inference_duration = Histogram(
            "model_inference_duration_seconds",
            "Tempo só da inferência do modelo (s), por backend e endpoint.",
            ["backend", "endpoint"],
            buckets=LATENCY_BUCKETS_S,
            registry=self.registry,
        )
        self.predictions = Counter(
            "predictions_total",
            "Laudos classificados, por classe prevista (o lote conta cada laudo).",
            ["label"],
            registry=self.registry,
        )
        self.confidence = Histogram(
            "prediction_confidence",
            "Probabilidade da classe prevista, por classe.",
            ["label"],
            buckets=CONFIDENCE_BUCKETS,
            registry=self.registry,
        )
        self.text_length = Histogram(
            "request_text_length_chars",
            "Tamanho (caracteres) de cada laudo recebido: indicador de mudança na entrada.",
            buckets=TEXT_LENGTH_BUCKETS,
            registry=self.registry,
        )
        self.model_info = Gauge(
            "model_info",
            "Modelo em produção (valor 1); só uma série fica ativa.",
            ["version", "backend", "candidate", "wave"],
            registry=self.registry,
        )
        self.reloads = Counter(
            "model_reloads_total",
            "Recargas do modelo, por resultado.",
            ["result"],
            registry=self.registry,
        )
        for label in LABEL_VALUES:  # séries em 0 desde o início (rate e razões sem "buracos")
            self.predictions.labels(label=label)
        for result in (RELOAD_SUCCESS, RELOAD_FAILURE):
            self.reloads.labels(result=result)
        self._model_labels: tuple[str, str, str, str] | None = None

    def observe_request(self, method: str, route: str, status: int, duration_s: float) -> None:
        """Registra uma requisição HTTP concluída."""
        method = method if method in KNOWN_METHODS else METRIC_OTHER_METHOD
        self.http_requests.labels(method=method, route=route, status=str(status)).inc()
        self.http_duration.labels(method=method, route=route).observe(duration_s)

    def observe_texts(self, texts: Iterable[str]) -> None:
        """Registra o tamanho de cada laudo recebido (só o comprimento, nunca o texto)."""
        for text in texts:
            self.text_length.observe(len(text))

    def observe_inference(self, backend: str, endpoint: str, duration_s: float) -> None:
        """Registra o tempo só do modelo."""
        self.inference_duration.labels(backend=backend, endpoint=endpoint).observe(duration_s)

    def observe_predictions(self, predictions: Sequence[Prediction]) -> None:
        """Conta cada laudo por classe e registra a confiança (probabilidade da classe prevista)."""
        for prediction in predictions:
            label = str(prediction.label.value)
            self.predictions.labels(label=label).inc()
            self.confidence.labels(label=label).observe(prediction.probabilities[label])

    def set_model(self, predictor: Predictor) -> None:
        """Publica o modelo em produção, removendo a série do anterior (uma só série ativa)."""
        meta = predictor.metadata
        labels = (
            str(predictor.version),
            str(predictor.backend),
            str(meta.get("candidate", "")),
            str(meta.get("wave", "")),
        )
        if self._model_labels is not None and self._model_labels != labels:
            self.model_info.remove(*self._model_labels)
        self.model_info.labels(*labels).set(1)
        self._model_labels = labels

    def record_reload(self, *, success: bool) -> None:
        """Conta uma tentativa de recarga."""
        self.reloads.labels(result=RELOAD_SUCCESS if success else RELOAD_FAILURE).inc()

    def render(self) -> bytes:
        """Corpo do ``/metrics`` no formato de exposição do Prometheus."""
        return generate_latest(self.registry)
