"""Milestone 5: approvals API, reviewer pages, audit trail and the review webhook."""

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.graph import runtime
from app.graph.service import RunRecord
from app.notify import build_message, make_notifier, payload_for
from app.settings import Settings
from tests.fakes import FakeSearch
from tests.test_graph import POLICY_CHUNKS, Harness, big_approval, parsed, script, small_approval

ALEX = {"X-Reviewer-Key": "rk-alex-0123456789"}
SAM = {"X-Reviewer-Key": "rk-sam-0123456789"}


@pytest.fixture
def harness(settings: Settings, client: TestClient) -> Iterator[Harness]:
    settings.reviewer_keys = [
        SecretStr("alex:rk-alex-0123456789"),
        SecretStr("sam:rk-sam-0123456789"),
    ]
    h = Harness(
        settings,
        script(parse=[parsed(quantity=40, amount=30000.0)], draft=[big_approval()]),
        FakeSearch(POLICY_CHUNKS),
    )
    runtime._service = h.service
    yield h
    runtime.reset_service()


def paused(h: Harness, **kw: Any) -> RunRecord:
    rec: RunRecord = h.start(**kw)
    assert rec.status == "pending_approval"
    return rec


# --- API --------------------------------------------------------------------------------------


def test_reviewer_key_required(client: TestClient, harness: Harness) -> None:
    assert client.get("/approvals").status_code == 401
    assert client.get("/approvals", headers={"X-Reviewer-Key": "nope"}).status_code == 401
    assert client.get("/approvals", headers=ALEX).status_code == 200


def test_503_when_no_reviewers(client: TestClient, settings: Settings, harness: Harness) -> None:
    settings.reviewer_keys = []
    assert client.get("/approvals", headers=ALEX).status_code == 503


def test_list_and_detail(client: TestClient, harness: Harness) -> None:
    rec = paused(harness)
    items = client.get("/approvals", headers=ALEX).json()
    assert [i["id"] for i in items] == [rec.run_id]
    assert items[0]["kind"] == "review"
    assert items[0]["amount"] == 30000.0
    assert items[0]["recommendation"] == "approve"

    detail = client.get(f"/approvals/{rec.run_id}", headers=ALEX).json()
    assert detail["run"]["pending"]["sources"]
    assert detail["run"]["pending"]["tool_results"]
    assert [e["action"] for e in detail["audit"]] == ["paused"]
    assert client.get("/approvals/run_missing", headers=ALEX).status_code == 404


def test_approve_records_reviewer_and_audit(client: TestClient, harness: Harness) -> None:
    rec = paused(harness, create_po=True)
    done = client.post(
        f"/approvals/{rec.run_id}", json={"action": "approve", "reviewer": "spoofed"}, headers=ALEX
    ).json()
    assert done["status"] == "completed"
    assert done["result"]["review"]["reviewer"] == "alex"  # the key decides, not the body
    assert harness.po.created == [(f"{rec.run_id}:po", "alex")]
    audit = client.get(f"/approvals/{rec.run_id}", headers=ALEX).json()["audit"]
    assert [(e["actor"], e["action"], e["kind"]) for e in audit] == [
        ("agent", "paused", "review"),
        ("alex", "approve", "review"),
    ]


def test_purchase_order_confirmation(client: TestClient, harness: Harness) -> None:
    harness.llm.script["parse"] = [parsed()]
    harness.llm.script["draft"] = [small_approval()]
    rec = paused(harness, create_po=True)
    assert rec.pending is not None and rec.pending["kind"] == "confirm_purchase_order"
    url = f"/approvals/{rec.run_id}"
    assert client.post(url, json={"action": "edit", "decision": {}}, headers=SAM).status_code == 422
    done = client.post(url, json={"action": "approve"}, headers=SAM).json()
    assert done["result"]["purchase_order"]["output"]["po_number"] == "PO-2026-000001"
    assert harness.po.created == [(f"{rec.run_id}:po", "sam")]


def test_reject_needs_a_reason(client: TestClient, harness: Harness) -> None:
    rec = paused(harness)
    url = f"/approvals/{rec.run_id}"
    assert client.post(url, json={"action": "reject"}, headers=ALEX).status_code == 422
    body = client.post(url, json={"action": "reject", "comment": "over budget"}, headers=ALEX)
    assert body.json()["status"] == "rejected"
    assert client.post(url, json={"action": "approve"}, headers=ALEX).status_code == 409


def test_edit_is_audited_with_changed_fields(client: TestClient, harness: Harness) -> None:
    rec = paused(harness)
    edited = big_approval().model_dump()
    edited["recommendation"] = "reject"
    edited["summary"] = "Split into two orders next quarter."
    response = client.post(
        f"/approvals/{rec.run_id}",
        json={"action": "edit", "decision": edited, "comment": "split it"},
        headers=ALEX,
    )
    assert response.json()["result"]["decision"]["recommendation"] == "reject"
    last = client.get(f"/approvals/{rec.run_id}", headers=ALEX).json()["audit"][-1]
    assert last["action"] == "edit"
    assert {"recommendation", "summary"} <= set(last["changes"])
    assert last["comment"] == "split it"


def test_action_must_fit_the_question(client: TestClient, harness: Harness) -> None:
    rec = paused(harness)
    r = client.post(
        f"/approvals/{rec.run_id}", json={"action": "answer", "fields": {"x": 1}}, headers=ALEX
    )
    assert r.status_code == 422
    assert (
        client.post(f"/approvals/{rec.run_id}", json={"action": "edit"}, headers=ALEX).status_code
        == 422
    )


def test_reviewer_cannot_approve_own_request(client: TestClient, harness: Harness) -> None:
    rec = paused(harness, requester="alex")
    r = client.post(f"/approvals/{rec.run_id}", json={"action": "approve"}, headers=ALEX)
    assert r.status_code == 403
    assert (
        client.post(f"/approvals/{rec.run_id}", json={"action": "approve"}, headers=SAM).status_code
        == 200
    )


def test_clarification_answer(client: TestClient, harness: Harness) -> None:
    harness.llm.script["parse"] = [parsed(cost_center=None)]
    harness.llm.script["draft"] = [small_approval()]
    rec = paused(harness)
    assert rec.pending is not None and rec.pending["kind"] == "clarification"
    done = client.post(
        f"/approvals/{rec.run_id}",
        json={"action": "answer", "fields": {"cost_center": "CC-1001"}},
        headers=ALEX,
    ).json()
    assert done["status"] == "completed"
    audit = client.get(f"/approvals/{rec.run_id}", headers=ALEX).json()["audit"]
    assert audit[-1]["changes"] == ["spec.cost_center"]


# --- reviewer pages ---------------------------------------------------------------------------


def login(client: TestClient, key: str = "rk-alex-0123456789") -> None:
    r = client.post("/review/login", data={"key": key}, follow_redirects=False)
    assert r.status_code == 303
    assert "httponly" in r.headers["set-cookie"].lower()
    assert "samesite=strict" in r.headers["set-cookie"].lower()


def test_review_page_needs_sign_in(client: TestClient, harness: Harness) -> None:
    page = client.get("/review")
    assert page.status_code == 200
    assert "Reviewer key" in page.text
    bad = client.post("/review/login", data={"key": "wrong"})
    assert bad.status_code == 401
    assert "not valid" in bad.text
    assert client.get("/review/anything", follow_redirects=False).status_code == 303


def test_queue_and_detail_pages(client: TestClient, harness: Harness) -> None:
    rec = paused(harness)
    login(client)
    queue = client.get("/review")
    assert "Signed in as" in queue.text
    assert f"/review/{rec.run_id}" in queue.text
    detail = client.get(f"/review/{rec.run_id}")
    assert detail.status_code == 200
    for text in ("Draft decision", "Groundedness", "Sources", "Tool results", "Audit trail"):
        assert text in detail.text
    assert 'hx-post="/review/' in detail.text
    assert "approval-matrix#" in detail.text  # sources are shown with their chunk ids


def test_decide_through_the_page(client: TestClient, harness: Harness) -> None:
    rec = paused(harness)
    login(client)
    missing_reason = client.post(f"/review/{rec.run_id}/decide", data={"action": "reject"})
    assert missing_reason.status_code == 422
    assert "needs a reason" in missing_reason.text
    ok = client.post(f"/review/{rec.run_id}/decide", data={"action": "approve", "comment": "fine"})
    assert ok.status_code == 200
    assert "Saved." in ok.text
    again = client.post(f"/review/{rec.run_id}/decide", data={"action": "approve"})
    assert "already handled" in again.text


def test_edit_through_the_page_reports_bad_json(client: TestClient, harness: Harness) -> None:
    rec = paused(harness)
    login(client)
    r = client.post(
        f"/review/{rec.run_id}/decide", data={"action": "edit", "decision_json": "{not json"}
    )
    assert r.status_code == 422
    assert "not valid JSON" in r.text


def test_page_blocks_self_review_and_cross_site_posts(client: TestClient, harness: Harness) -> None:
    rec = paused(harness, requester="alex")
    login(client)
    assert "another reviewer has to decide" in client.get(f"/review/{rec.run_id}").text
    r = client.post(f"/review/{rec.run_id}/decide", data={"action": "approve"})
    assert "your own request" in r.text
    cross = client.post(
        f"/review/{rec.run_id}/decide",
        data={"action": "approve"},
        headers={"Origin": "https://evil.example"},
    )
    assert cross.status_code == 403


def test_logout_clears_cookie(client: TestClient, harness: Harness) -> None:
    login(client)
    client.post("/review/logout")
    assert "Reviewer key" in client.get("/review").text


# --- notifications ----------------------------------------------------------------------------


def test_notifier_is_called_when_a_run_pauses(harness: Harness) -> None:
    seen: list[RunRecord] = []
    harness.service.notify = seen.append
    rec = paused(harness)
    assert [r.run_id for r in seen] == [rec.run_id]


def test_notifier_failure_does_not_break_the_run(harness: Harness) -> None:
    def boom(rec: RunRecord) -> None:
        raise RuntimeError("webhook down")

    harness.service.notify = boom
    assert paused(harness).status == "pending_approval"


def test_message_and_payloads(harness: Harness) -> None:
    rec = paused(harness)
    message = build_message(rec, "https://busyai.example/")
    assert "needs a review" in message
    assert f"https://busyai.example/review/{rec.run_id}" in message
    assert "content" in payload_for("https://discord.com/api/webhooks/1/x", message)
    assert "text" in payload_for("https://hooks.slack.com/services/x", message)


def test_make_notifier_posts(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, harness: Harness
) -> None:
    assert make_notifier(settings) is None
    posted: list[dict[str, Any]] = []

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> httpx.Response:
        posted.append(json)
        return httpx.Response(204, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    settings.review_webhook_url = SecretStr("https://hooks.slack.com/services/x")
    notify = make_notifier(settings)
    assert notify is not None
    import threading

    before = set(threading.enumerate())
    notify(paused(harness))
    for t in set(threading.enumerate()) - before:
        t.join(timeout=2)
    assert posted and "needs a review" in posted[0]["text"]
