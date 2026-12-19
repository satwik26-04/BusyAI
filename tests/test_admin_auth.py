from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.settings import Settings


def test_admin_disabled_without_key(client: TestClient) -> None:
    assert client.post("/admin/ingest").status_code == 503


def test_admin_rejects_wrong_key(client: TestClient, settings: Settings) -> None:
    settings.admin_api_key = SecretStr("right")
    assert client.post("/admin/ingest", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert client.post("/admin/ingest").status_code == 401


def test_admin_search_validates_query(client: TestClient, settings: Settings) -> None:
    settings.admin_api_key = SecretStr("right")
    response = client.get("/admin/search", params={"q": ""}, headers={"X-Admin-Key": "right"})
    assert response.status_code == 422
