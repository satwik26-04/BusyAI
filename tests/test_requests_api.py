from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.graph import runtime
from app.settings import Settings
from tests.test_graph import Harness, big_approval, parsed, script, small_approval

KEY = {"X-API-Key": "k1"}


@pytest.fixture
def harness(settings: Settings, client: TestClient) -> Iterator[Harness]:
    settings.service_api_keys = [SecretStr("k1"), SecretStr("k2")]
    from tests.fakes import FakeSearch
    from tests.test_graph import POLICY_CHUNKS

    h = Harness(settings, script(draft=[small_approval()]), FakeSearch(POLICY_CHUNKS))
    runtime._service = h.service
    yield h
    runtime.reset_service()


def submit(client: TestClient, headers: dict[str, str] = KEY, **body: Any) -> Any:
    body.setdefault("text", "8 laptops from Altora Systems for 8,800 EUR by 2027-02-15")
    return client.post("/requests", json=body, headers=headers)


def test_requires_api_key(client: TestClient, harness: Harness) -> None:
    assert submit(client, headers={}).status_code == 401
    assert submit(client, headers={"X-API-Key": "nope"}).status_code == 401


def test_completed_request(client: TestClient, harness: Harness) -> None:
    response = submit(client, cost_center="CC-1001")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["result"]["decision"]["recommendation"] == "approve"
    assert response.headers["X-Request-ID"]


def test_pending_request_returns_202_and_can_be_polled(
    client: TestClient, harness: Harness
) -> None:
    harness.llm.script["parse"] = [parsed(quantity=40, amount=30000.0)]
    harness.llm.script["draft"] = [big_approval()]
    response = submit(client)
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    polled = client.get(f"/requests/{run_id}", headers=KEY).json()
    assert polled["status"] == "pending_approval"
    assert polled["pending"]["kind"] == "review"


def test_runs_are_private_to_their_api_key(client: TestClient, harness: Harness) -> None:
    run_id = submit(client).json()["run_id"]
    assert client.get(f"/requests/{run_id}", headers={"X-API-Key": "k2"}).status_code == 404
    assert client.get("/requests/run_missing", headers=KEY).status_code == 404


def test_background_mode(client: TestClient, harness: Harness) -> None:
    response = client.post(
        "/requests", params={"wait": "false"}, json={"text": "8 laptops from Altora"}, headers=KEY
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    # TestClient runs background tasks before returning, so the run is already finished.
    assert client.get(f"/requests/{run_id}", headers=KEY).json()["status"] == "completed"


def test_validation(client: TestClient, harness: Harness) -> None:
    assert submit(client, text="hi").status_code == 422
    assert submit(client, text="x" * 4001).status_code == 422


def test_503_without_service(client: TestClient, settings: Settings) -> None:
    settings.service_api_keys = [SecretStr("k1")]
    runtime.reset_service()
    assert submit(client).status_code == 503


def test_model_failure_is_a_clean_error(client: TestClient, harness: Harness) -> None:
    from tests.fakes import unavailable

    harness.llm.script["parse"] = [unavailable("parse")]
    body = submit(client).json()
    assert body["status"] == "failed"
    assert body["error"]["code"] == "model_unavailable"
    assert "Traceback" not in str(body)
