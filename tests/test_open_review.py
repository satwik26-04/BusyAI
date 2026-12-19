"""Open preview: the reviewer pages need no key until `open_review_until`, then lock again."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.graph import runtime
from app.settings import Settings
from app.web.review import GUEST_REVIEWER
from tests.fakes import FakeSearch
from tests.test_graph import POLICY_CHUNKS, Harness, big_approval, parsed, script

ALEX = {"X-Reviewer-Key": "rk-alex-0123456789"}


@pytest.fixture
def harness(settings: Settings, client: TestClient) -> Iterator[Harness]:
    settings.reviewer_keys = [SecretStr("alex:rk-alex-0123456789")]
    h = Harness(
        settings,
        script(parse=[parsed(quantity=40, amount=30000.0)], draft=[big_approval()]),
        FakeSearch(POLICY_CHUNKS),
    )
    runtime._service = h.service
    yield h
    runtime.reset_service()


def _open(settings: Settings, days: float = 10) -> None:
    settings.open_review_until = datetime.now(UTC) + timedelta(days=days)


def test_window_is_a_moment_in_time(settings: Settings) -> None:
    settings.open_review_until = datetime(2027, 1, 14, tzinfo=UTC)
    assert settings.review_is_open(datetime(2027, 1, 13, 23, 0, tzinfo=UTC))
    assert not settings.review_is_open(datetime(2027, 1, 14, 0, 1, tzinfo=UTC))
    settings.open_review_until = None
    assert not settings.review_is_open()


def test_default_window_is_25_days_from_launch() -> None:
    until = Settings(_env_file=None).open_review_until
    assert until == datetime(2026, 12, 19, 18, 30, tzinfo=UTC) + timedelta(days=25)


def test_anyone_can_review_while_open(
    client: TestClient, settings: Settings, harness: Harness
) -> None:
    _open(settings, days=10)
    rec = harness.start()
    queue = client.get("/review")
    assert queue.status_code == 200
    assert rec.run_id in queue.text
    assert "Open preview" in queue.text and "10 days left" in queue.text
    assert GUEST_REVIEWER in queue.text

    page = client.get(f"/review/{rec.run_id}")
    assert page.status_code == 200
    done = client.post(f"/review/{rec.run_id}/decide", data={"action": "approve", "comment": "ok"})
    assert done.status_code == 200, done.text
    stored = harness.store.get(rec.run_id)
    assert stored is not None and stored.status == "completed"
    assert harness.store.audit_trail(rec.run_id)[-1].actor == GUEST_REVIEWER


def test_named_reviewers_can_still_sign_in_while_open(
    client: TestClient, settings: Settings, harness: Harness
) -> None:
    _open(settings)
    assert "Reviewer key" in client.get("/review/login").text
    client.post("/review/login", data={"key": "rk-alex-0123456789"})
    assert "Signed in as <strong>alex</strong>" in client.get("/review").text


def test_demo_runs_join_the_queue_only_while_open(
    client: TestClient, settings: Settings, harness: Harness
) -> None:
    demo_run = harness.start(api_key_label="demo")
    _open(settings)
    assert demo_run.run_id in client.get("/review").text
    settings.open_review_until = None
    client.post("/review/login", data={"key": "rk-alex-0123456789"})
    assert demo_run.run_id not in client.get("/review").text


def test_queue_locks_again_when_the_window_ends(
    client: TestClient, settings: Settings, harness: Harness
) -> None:
    rec = harness.start()
    settings.open_review_until = datetime.now(UTC) - timedelta(seconds=1)
    page = client.get("/review")
    assert "Sign in to the review queue" in page.text and "Open preview" not in page.text
    assert client.get(f"/review/{rec.run_id}", follow_redirects=False).status_code == 303
    refused = client.post(f"/review/{rec.run_id}/decide", data={"action": "approve"})
    assert refused.status_code == 401


def test_approvals_api_always_needs_a_key(
    client: TestClient, settings: Settings, harness: Harness
) -> None:
    _open(settings)
    assert client.get("/approvals").status_code == 401
    assert client.get("/approvals", headers=ALEX).status_code == 200
