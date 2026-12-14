from pathlib import Path

from fastapi.testclient import TestClient

from synthetic import ADMIN_TOKEN, make_champion
from triage.api.app import create_app
from triage.config import Settings

HEADER = "X-Admin-Token"


def test_reload_disabled_without_configured_token(settings: Settings) -> None:
    open_settings = settings.model_copy(update={"admin_token": None})
    with TestClient(create_app(open_settings)) as client:
        response = client.post("/admin/reload", headers={HEADER: "qualquer"})

    assert response.status_code == 403
    assert "desabilitado" in response.json()["error"]["message"]


def test_reload_rejects_wrong_or_missing_token(client: TestClient) -> None:
    assert client.post("/admin/reload").status_code == 401
    assert client.post("/admin/reload", headers={HEADER: "errado"}).status_code == 401
    assert client.post("/admin/reload", headers={HEADER: "açaí".encode()}).status_code == 401


def test_reload_swaps_version(client: TestClient, champion_dir: Path) -> None:
    make_champion(champion_dir, "v2")

    response = client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})

    assert response.status_code == 200
    assert response.json() == {"previous_version": "v1", "current_version": "v2"}
    assert client.get("/model").json()["version"] == "v2"


def test_reload_failure_keeps_previous_version(client: TestClient, champion_dir: Path) -> None:
    (champion_dir / "model.joblib").write_bytes(b"corrompido")

    response = client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "reload_failed"
    assert client.get("/model").json()["version"] == "v1"
    assert client.post("/predict", json={"text": "lungs clear"}).status_code == 200


def test_reload_loads_model_when_none_was_loaded(empty_client: TestClient) -> None:
    app_settings: Settings = empty_client.app.state.settings  # type: ignore[attr-defined]
    make_champion(app_settings.champion_path, "v9")

    response = empty_client.post("/admin/reload", headers={HEADER: ADMIN_TOKEN})

    assert response.json() == {"previous_version": None, "current_version": "v9"}


def test_settings_can_tighten_limits(settings: Settings) -> None:
    strict = settings.model_copy(update={"max_batch": 2, "max_text_chars": 10})
    with TestClient(create_app(strict)) as client:
        assert client.post("/predict", json={"text": "x" * 11}).status_code == 422
        assert client.post("/predict/batch", json={"texts": ["a", "b", "c"]}).status_code == 422
        assert client.post("/predict/batch", json={"texts": ["a", "b"]}).status_code == 200
