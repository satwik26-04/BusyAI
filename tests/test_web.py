from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


def test_home_renders(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "decisions out" in response.text
    assert "/static/css/app.css" in response.text


def test_static_assets_are_served(client: TestClient) -> None:
    for path in ("/static/css/app.css", "/static/js/status.js", "/static/favicon.svg"):
        assert client.get(path).status_code == 200, path


def test_openapi_docs_available(client: TestClient) -> None:
    assert client.get("/api/docs").status_code == 200
    assert "The agent pipeline" in client.get("/docs").text
    paths = client.get("/openapi.json").json()["paths"]
    assert "/healthz" in paths
    assert "/" not in paths  # web pages stay out of the API schema


def test_unhandled_error_returns_clean_envelope(settings: Settings) -> None:
    app: FastAPI = create_app(settings)

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("internal detail that must not leak")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]
    assert "internal detail" not in response.text
