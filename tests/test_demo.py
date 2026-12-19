"""Public live demo: real pipeline, isolated from real work, protected by limits."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.graph import runtime
from app.main import create_app
from app.settings import Settings
from app.web import demo
from app.web.scenarios import SCENARIOS
from tests.fakes import FakeSearch
from tests.test_graph import POLICY_CHUNKS, Harness, big_approval, parsed, script, small_approval

ALEX = {"X-Reviewer-Key": "rk-alex-0123456789"}
TEXT = {"text": "8 laptops from Altora Systems for 8,800 EUR, CC-1001"}


def _client(settings: Settings, llm: Any) -> Iterator[tuple[TestClient, Harness]]:
    settings.reviewer_keys = [SecretStr("alex:rk-alex-0123456789")]
    settings.service_api_keys = [SecretStr("svc-key")]
    h = Harness(settings, llm, FakeSearch(POLICY_CHUNKS))
    demo.daily_cap.reset()
    with TestClient(create_app(settings)) as client:
        runtime._service = h.service
        yield client, h
    runtime.reset_service()


@pytest.fixture
def auto(settings: Settings) -> Iterator[tuple[TestClient, Harness]]:
    yield from _client(settings, script(draft=[small_approval()]))


@pytest.fixture
def paused(settings: Settings) -> Iterator[tuple[TestClient, Harness]]:
    yield from _client(
        settings, script(parse=[parsed(quantity=40, amount=30000.0)], draft=[big_approval()])
    )


def _run(client: TestClient, text: dict[str, str] = TEXT) -> dict[str, Any]:
    started = client.post("/demo/runs", json=text)
    assert started.status_code == 202, started.text
    view = client.get(f"/demo/runs/{started.json()['run_id']}")  # background task already ran
    assert view.status_code == 200
    out: dict[str, Any] = view.json()
    return out


def test_page_lists_scenarios(auto: tuple[TestClient, Harness]) -> None:
    client, _ = auto
    page = client.get("/demo")
    assert page.status_code == 200
    for s in SCENARIOS:
        assert s["title"] in page.text
    assert 'data-available="true"' in page.text


def test_page_says_offline_without_models(settings: Settings) -> None:
    runtime.reset_service()
    runtime._service = None
    with TestClient(create_app(settings)) as client:
        page = client.get("/demo")
        assert 'data-available="false"' in page.text
        assert "resting" in page.text
        assert client.post("/demo/runs", json=TEXT).status_code == 503


def test_home_page_links_to_the_demo(auto: tuple[TestClient, Harness]) -> None:
    client, _ = auto
    home = client.get("/").text
    assert 'href="/demo"' in home
    assert f'href="/demo?scenario={SCENARIOS[0]["id"]}"' in home


def test_full_run_is_visible_step_by_step(auto: tuple[TestClient, Harness]) -> None:
    client, h = auto
    view = _run(client)
    assert view["status"] == "completed"
    nodes = [e["node"] for e in view["events"]]
    assert nodes[0] == "parse" and nodes[-1] == "finalize"
    assert view["draft"]["recommendation"] == "approve"
    assert view["route"]["mode"] == "auto"
    assert view["sources"] and all(s["content"] for s in view["sources"])
    assert {t["tool"] for t in view["tools"]} == {"check_vendor_risk", "get_budget"}
    assert view["result"]["decision"]["recommendation"] == "approve"
    rec = h.store.get(view["run_id"])
    assert rec is not None and rec.api_key_label == "demo" and rec.create_po is False
    assert h.po.created == []


def test_visitor_reviews_a_paused_run(paused: tuple[TestClient, Harness]) -> None:
    client, h = paused
    view = _run(client)
    assert view["status"] == "pending_approval"
    assert view["pending"]["kind"] == "review"
    assert view["pending"]["reasons"]
    assert "draft" not in view["pending"]  # only the fields the page needs

    url = f"/demo/runs/{view['run_id']}/answer"
    assert client.post(url, json={"action": "answer", "fields": {"x": 1}}).status_code == 422
    assert client.post(url, json={"action": "approve", "comment": "fine"}).status_code == 202
    done = client.get(f"/demo/runs/{view['run_id']}").json()
    assert done["status"] == "completed"
    assert done["review"]["action"] == "approve"
    assert h.store.audit_trail(view["run_id"])[-1].actor == "Demo reviewer"
    assert h.po.created == []
    assert client.post(url, json={"action": "approve"}).status_code == 409


def test_reject_without_a_comment_gets_a_default_reason(paused: tuple[TestClient, Harness]) -> None:
    client, _ = paused
    view = _run(client)
    assert (
        client.post(f"/demo/runs/{view['run_id']}/answer", json={"action": "reject"}).status_code
        == 202
    )
    done = client.get(f"/demo/runs/{view['run_id']}").json()
    assert done["status"] == "rejected"
    assert done["review"]["comment"] == "Rejected in the demo"


def test_visitor_answers_a_clarification(settings: Settings) -> None:
    llm = script(parse=[parsed(cost_center=None)], draft=[small_approval()])
    for client, _ in _client(settings, llm):
        view = _run(client)
        assert view["pending"]["kind"] == "clarification"
        assert view["pending"]["missing_fields"] == ["cost_center"]
        answer = {"action": "answer", "fields": {"cost_center": "CC-1001"}}
        assert client.post(f"/demo/runs/{view['run_id']}/answer", json=answer).status_code == 202
        assert client.get(f"/demo/runs/{view['run_id']}").json()["status"] == "completed"


def test_demo_runs_stay_out_of_the_real_queue(paused: tuple[TestClient, Harness]) -> None:
    client, h = paused
    demo_run = _run(client)["run_id"]
    real = h.start()  # a real request from a service key
    ids = [a["id"] for a in client.get("/approvals", headers=ALEX).json()]
    assert ids == [real.run_id]
    client.post("/review/login", data={"key": "rk-alex-0123456789"})
    queue = client.get("/review").text
    assert real.run_id in queue and demo_run not in queue


def test_real_runs_are_not_readable_or_answerable_from_the_demo(
    paused: tuple[TestClient, Harness],
) -> None:
    client, h = paused
    real = h.start()
    assert client.get(f"/demo/runs/{real.run_id}").status_code == 404
    answer = client.post(f"/demo/runs/{real.run_id}/answer", json={"action": "approve"})
    assert answer.status_code == 404
    assert h.store.get(real.run_id).status == "pending_approval"  # type: ignore[union-attr]


def test_daily_cap(settings: Settings) -> None:
    settings.demo_daily_limit = 2
    for client, _ in _client(settings, script(draft=[small_approval()])):
        assert [client.post("/demo/runs", json=TEXT).status_code for _ in range(2)] == [202, 202]
        over = client.post("/demo/runs", json=TEXT)
        assert over.status_code == 429
        assert "tomorrow" in str(over.json())
        assert "0 runs left today" in client.get("/demo").text


def test_runs_are_rate_limited_per_visitor(settings: Settings) -> None:
    settings.rate_limit_demo = "2/minute"
    for client, _ in _client(settings, script(draft=[small_approval()])):
        codes = [client.post("/demo/runs", json=TEXT).status_code for _ in range(3)]
        assert codes == [202, 202, 429]


def test_demo_can_be_switched_off(settings: Settings) -> None:
    settings.demo_enabled = False
    for client, _ in _client(settings, script(draft=[small_approval()])):
        assert 'data-available="false"' in client.get("/demo").text
        assert client.post("/demo/runs", json=TEXT).status_code == 503


def test_input_bounds(auto: tuple[TestClient, Harness]) -> None:
    client, _ = auto
    assert client.post("/demo/runs", json={"text": "short"}).status_code == 422
    assert client.post("/demo/runs", json={"text": "x" * 1501}).status_code == 422
