from pathlib import Path
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from synthetic import ADMIN_TOKEN, make_champion
from triage.api.app import create_app
from triage.api.metrics import ApiMetrics
from triage.config import Settings

SECRET_TEXT = "ZZSEGREDOCLINICO paciente confidencial lungs clear"
HEADER = "X-Admin-Token"
EXPECTED_METRICS = {
    "http_requests",
    "http_request_duration_seconds",
    "http_requests_in_flight",
    "model_inference_duration_seconds",
    "predictions",
    "prediction_confidence",
    "request_text_length_chars",
    "model_info",
    "model_reloads",
}


def _samples(client: TestClient) -> dict[str, list[tuple[dict[str, str], float]]]:
    body = client.get("/metrics").text
    out: dict[str, list[tuple[dict[str, str], float]]] = {}
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            out.setdefault(sample.name, []).append((sample.labels, sample.value))
    return out


def _value(
    samples: dict[str, list[tuple[dict[str, str], float]]], name: str, **labels: str
) -> float:
    return sum(
        value
        for found, value in samples.get(name, [])
        if all(found.get(k) == v for k, v in labels.items())
    )


def test_metrics_endpoint_exposes_all_metrics(client: TestClient) -> None:
    client.post("/predict", json={"text": SECRET_TEXT})
    client.post("/predict/batch", json={"texts": [SECRET_TEXT, "heart normal", "pneumothorax"]})
    client.post("/predict", json={"text": "  "})
    client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    families = {f.name for f in text_string_to_metric_families(response.text)}
    assert families >= EXPECTED_METRICS
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_routes_use_template_and_status_counts(client: TestClient) -> None:
    client.post("/predict", json={"text": "lungs clear"})
    client.post("/predict", json={"text": ""})
    client.get("/nao-existe/123")
    client.get("/health")

    samples = _samples(client)

    assert _value(samples, "http_requests_total", route="/predict", status="200") == 1
    assert _value(samples, "http_requests_total", route="/predict", status="422") == 1
    assert _value(samples, "http_requests_total", route="unmatched", status="404") == 1
    assert _value(samples, "http_requests_total", route="/health", status="200") == 1
    routes = {labels["route"] for labels, _ in samples["http_requests_total"]}
    assert "/nao-existe/123" not in routes
    assert _value(samples, "http_request_duration_seconds_count", route="/predict") == 2
    assert _value(samples, "http_requests_in_flight") == 1  # a própria chamada a /metrics


def test_unknown_method_is_bucketed(client: TestClient) -> None:
    client.request("BREW", "/predict")

    methods = {labels["method"] for labels, _ in _samples(client)["http_requests_total"]}

    assert "OTHER" in methods and "BREW" not in methods


def test_predictions_count_each_report_of_the_batch(client: TestClient) -> None:
    texts = ["lungs clear heart normal", "small granuloma", "large pneumothorax effusion"]
    client.post("/predict", json={"text": texts[0]})
    batch = client.post("/predict/batch", json={"texts": texts}).json()["predictions"]
    client.get("/health")
    client.get("/ready")

    samples = _samples(client)

    assert _value(samples, "predictions_total") == 4
    assert _value(samples, "prediction_confidence_count") == 4
    assert _value(samples, "request_text_length_chars_count") == 4
    assert _value(samples, "request_text_length_chars_sum") == sum(len(t) for t in texts) + len(
        texts[0]
    )
    for label in {item["label"] for item in batch}:
        assert _value(samples, "predictions_total", label=label) >= 1
    assert _value(samples, "model_inference_duration_seconds_count", endpoint="predict") == 1
    assert _value(samples, "model_inference_duration_seconds_count", endpoint="predict_batch") == 1
    assert _value(samples, "model_inference_duration_seconds_count", backend="sklearn") == 2


def test_validation_error_does_not_count_predictions(client: TestClient) -> None:
    client.post("/predict", json={"text": ""})

    assert _value(_samples(client), "predictions_total") == 0


def test_model_info_has_single_series_after_reload(client: TestClient, champion_dir: Path) -> None:
    first = _samples(client)["model_info"]
    assert len(first) == 1 and first[0][1] == 1
    assert first[0][0]["version"] == "v1" and first[0][0]["backend"] == "sklearn"
    assert set(first[0][0]) == {"version", "backend", "candidate", "wave"}

    make_champion(champion_dir, "v2")
    client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})
    second = _samples(client)["model_info"]
    client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})  # mesma versão: continua uma série
    third = _samples(client)["model_info"]

    assert [labels["version"] for labels, _ in second] == ["v2"]
    assert [labels["version"] for labels, _ in third] == ["v2"]


def test_reload_counter_by_result(client: TestClient, champion_dir: Path) -> None:
    client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})
    (champion_dir / "model.joblib").write_bytes(b"corrompido")
    client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})

    samples = _samples(client)

    assert _value(samples, "model_reloads_total", result="success") == 1
    assert _value(samples, "model_reloads_total", result="failure") == 1
    assert [labels["version"] for labels, _ in samples["model_info"]] == ["v1"]


def test_reload_counters_start_at_zero(client: TestClient) -> None:
    samples = _samples(client)

    assert _value(samples, "model_reloads_total", result="success") == 0
    assert any(labels["result"] == "failure" for labels, _ in samples["model_reloads_total"])


def test_no_model_means_no_model_info(empty_client: TestClient) -> None:
    assert "model_info" not in _samples(empty_client)


def test_report_text_never_appears_in_metrics(client: TestClient) -> None:
    client.post("/predict", json={"text": SECRET_TEXT})
    client.post("/predict/batch", json={"texts": [SECRET_TEXT]})
    client.post("/predict", json={"text": SECRET_TEXT * 2000})  # > limite: 422

    body = client.get("/metrics").text

    assert "ZZSEGREDO" not in body and "confidencial" not in body


def test_each_app_has_an_isolated_registry(settings: Settings) -> None:
    with TestClient(create_app(settings)) as one, TestClient(create_app(settings)) as two:
        one.post("/predict", json={"text": "lungs clear"})

        assert _value(_samples(one), "predictions_total") == 1
        assert _value(_samples(two), "predictions_total") == 0


def test_set_model_replaces_previous_series() -> None:
    class Fake:
        backend = "sklearn"
        metadata: ClassVar[dict[str, object]] = {"candidate": "logreg", "wave": 1}

        def __init__(self, version: str) -> None:
            self.version = version

    metrics = ApiMetrics()
    metrics.set_model(Fake("a"))  # type: ignore[arg-type]
    metrics.set_model(Fake("a"))  # type: ignore[arg-type]
    metrics.set_model(Fake("b"))  # type: ignore[arg-type]

    versions = [
        s.labels["version"]
        for f in text_string_to_metric_families(metrics.render().decode())
        if f.name == "model_info"
        for s in f.samples
    ]
    assert versions == ["b"]


@pytest.mark.parametrize("path", ["/health", "/metrics"])
def test_health_and_metrics_never_count_predictions(client: TestClient, path: str) -> None:
    client.get(path)

    assert _value(_samples(client), "predictions_total") == 0
