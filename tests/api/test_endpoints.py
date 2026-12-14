from fastapi.testclient import TestClient

from synthetic import REPORT

LABELS = {"normal", "atencao", "urgente"}


def test_predict_ok(client: TestClient) -> None:
    response = client.post("/predict", json={"text": REPORT})

    body = response.json()
    assert response.status_code == 200
    assert body["label"] in LABELS
    assert body["label_display"] in {"Normal", "Atenção", "Urgente"}
    assert set(body["probabilities"]) == LABELS
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert body["urgent_threshold"] == 0.4
    assert body["model_version"] == "v1"
    assert body["backend"] == "sklearn"
    assert body["latency_ms"] >= 0


def test_predict_batch_keeps_order(client: TestClient) -> None:
    texts = [REPORT, "The lungs are clear and no acute disease is seen."]

    response = client.post("/predict/batch", json={"texts": texts})

    body = response.json()
    single = [client.post("/predict", json={"text": t}).json()["label"] for t in texts]
    assert response.status_code == 200
    assert [p["label"] for p in body["predictions"]] == single
    assert body["model_version"] == "v1" and body["backend"] == "sklearn"
    assert body["latency_ms"] >= 0


def test_predict_rejects_invalid_text(client: TestClient) -> None:
    for text in ("", "   \n\t ", "x" * 20_001):
        response = client.post("/predict", json={"text": text})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"
    assert client.post("/predict", json={}).status_code == 422


def test_predict_batch_rejects_invalid(client: TestClient) -> None:
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["a"] * 65}).status_code == 422
    assert client.post("/predict/batch", json={"texts": [REPORT, "  "]}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["a"] * 64}).status_code == 200


def test_health_does_not_need_model(empty_client: TestClient) -> None:
    assert empty_client.get("/health").json() == {"status": "ok"}


def test_ready(client: TestClient, empty_client: TestClient) -> None:
    assert client.get("/ready").json() == {"status": "ready", "model_version": "v1"}
    response = empty_client.get("/ready")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"


def test_predict_without_model_is_503(empty_client: TestClient) -> None:
    assert empty_client.post("/predict", json={"text": REPORT}).status_code == 503


def test_model_info(client: TestClient) -> None:
    body = client.get("/model").json()

    assert body["version"] == "v1"
    assert body["candidate"] == "logreg"
    assert body["wave"] == 1
    assert body["urgent_threshold"] == 0.4
    assert body["classes"] == ["atencao", "normal", "urgente"]
    assert body["backend"] == "sklearn"
    assert set(body["holdout_metrics"]["ci95"]) == {"f2_urgent", "recall_urgent"}


def test_openapi_documented_in_portuguese(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()

    assert "Classifica um laudo" in spec["paths"]["/predict"]["post"]["summary"]
    assert set(spec["paths"]) >= {
        "/predict",
        "/predict/batch",
        "/health",
        "/ready",
        "/model",
        "/admin/reload",
    }
