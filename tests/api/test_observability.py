import logging
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from synthetic import REPORT
from triage.api.app import create_app
from triage.config import Settings

SECRET_TEXT = "ZZSEGREDOCLINICO paciente confidencial"


def test_request_id_generated_and_echoed(client: TestClient) -> None:
    generated = client.get("/health").headers["X-Request-ID"]
    echoed = client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"]
    replaced = client.get("/health", headers={"X-Request-ID": "invalido com espaco"}).headers[
        "X-Request-ID"
    ]

    assert len(generated) == 32
    assert echoed == "abc-123"
    assert replaced != "invalido com espaco" and len(replaced) == 32


def test_validation_error_format_and_no_text_echo(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "  "}, headers={"X-Request-ID": "rid-1"})

    error = response.json()["error"]
    assert response.status_code == 422
    assert set(error) == {"code", "message", "request_id"}
    assert error["request_id"] == "rid-1" == response.headers["X-Request-ID"]
    assert "text" in error["message"]


def test_http_errors_use_standard_format(client: TestClient) -> None:
    not_found = client.get("/nao-existe")
    wrong_method = client.get("/predict")

    assert not_found.status_code == 404 and not_found.json()["error"]["code"] == "not_found"
    assert wrong_method.status_code == 405
    assert wrong_method.json()["error"]["code"] == "method_not_allowed"


def test_malformed_json_is_422(client: TestClient) -> None:
    response = client.post(
        "/predict", content=b"{nao e json", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_unhandled_error_is_500_without_stack(settings: Settings) -> None:
    app: FastAPI = create_app(settings)

    @app.get("/boom")
    def boom() -> None:
        msg = f"falha com {SECRET_TEXT}"
        raise RuntimeError(msg)

    with TestClient(app) as client:
        response = client.get("/boom", headers={"X-Request-ID": "rid-boom"})

    body = response.json()["error"]
    assert response.status_code == 500
    assert body["code"] == "internal_error" and body["request_id"] == "rid-boom"
    assert response.headers["X-Request-ID"] == "rid-boom"
    assert "RuntimeError" not in response.text and SECRET_TEXT not in response.text


def test_logs_never_contain_report_text(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    client.post("/predict", json={"text": SECRET_TEXT})
    client.post("/predict/batch", json={"texts": [SECRET_TEXT, REPORT]})
    client.post("/predict", json={"text": "  "})
    client.post("/predict", json={"text": SECRET_TEXT * 5000})

    assert "http_request" in caplog.text
    assert "ZZSEGREDOCLINICO" not in caplog.text
    assert "pneumothorax" not in caplog.text.lower()


def test_access_log_has_structured_fields(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="triage.api.access")

    client.post("/predict", json={"text": "abcde"}, headers={"X-Request-ID": "rid-log"})

    line = next(r.getMessage() for r in caplog.records if "http_request" in r.getMessage())
    for fragment in ('"method":"POST"', '"route":"/predict"', '"status":200', '"text_chars":5'):
        assert fragment in line
    assert "duration_ms" in line and "rid-log" in line


def test_startup_survives_missing_champion(tmp_path: Path, settings: Settings) -> None:
    broken = settings.model_copy(update={"champion_path": tmp_path / "ausente"})
    with TestClient(create_app(broken)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
