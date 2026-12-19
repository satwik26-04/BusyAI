import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api import health
from app.db import pool
from app.settings import Settings


def test_healthz(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_request_id_is_generated(client: TestClient) -> None:
    response = client.get("/healthz")
    assert len(response.headers["X-Request-ID"]) == 32


def test_request_id_is_echoed(client: TestClient) -> None:
    response = client.get("/healthz", headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"


def test_overlong_request_id_is_replaced(client: TestClient) -> None:
    response = client.get("/healthz", headers={"X-Request-ID": "x" * 200})
    assert response.headers["X-Request-ID"] != "x" * 200


def test_readyz_without_dependencies_is_ready(client: TestClient) -> None:
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["database"]["status"] == "not_configured"
    assert body["checks"]["models"]["status"] == "not_configured"
    assert body["checks"]["knowledge_base"]["status"] == "not_configured"
    assert body["model_chain"] == []


def test_readyz_fails_when_database_unreachable(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(fn: object) -> None:
        raise psycopg.OperationalError("connection refused to secret-host")

    monkeypatch.setattr(pool, "pool_is_open", lambda: True)
    monkeypatch.setattr(pool, "run", refuse)
    settings.database_url = SecretStr("postgresql://user:pw@secret-host/db")

    response = client.get("/readyz")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"] == {
        "status": "fail",
        "latency_ms": None,
        "detail": "OperationalError",
    }
    assert "secret-host" not in response.text


def test_readyz_reports_empty_knowledge_base(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pool, "pool_is_open", lambda: True)
    monkeypatch.setattr(pool, "run", lambda fn: {"n": -1})
    settings.database_url = SecretStr("postgresql://x")
    body = client.get("/readyz").json()
    assert body["status"] == "ready"
    assert body["checks"]["database"]["status"] == "ok"
    assert body["checks"]["knowledge_base"]["status"] == "not_configured"


def test_model_chain_keeps_fallback_order(settings: Settings) -> None:
    settings.openrouter_api_key = SecretStr("or-key")
    settings.gemini_api_key = SecretStr("g-key")
    assert settings.configured_models == ["gemini", "openrouter"]
    assert health.check_models(settings).status == "ok"


def test_service_api_keys_parse_from_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVICE_API_KEYS", "one, two ,,three")
    keys = Settings(_env_file=None).service_api_keys
    assert [k.get_secret_value() for k in keys] == ["one", "two", "three"]


def test_secrets_are_not_printed(settings: Settings) -> None:
    settings.gemini_api_key = SecretStr("super-secret")
    assert "super-secret" not in repr(settings)


def test_blank_env_values_count_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DATABASE_URL", "  ")
    s = Settings(_env_file=None)
    assert s.gemini_api_key is None
    assert s.database_url is None
