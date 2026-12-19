"""Langfuse tracing: trace ids follow request ids, runs are sessions, scores are posted."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic import SecretStr

from app.log import request_id_var
from app.observability import LangfuseTracer, make_tracer, trace_id_for
from app.settings import Settings
from tests.fakes import FakeSearch
from tests.test_graph import POLICY_CHUNKS, Harness, big_approval, parsed, script, small_approval


class FakeTracer:
    def __init__(self, fail: bool = False) -> None:
        self.runs: list[dict[str, Any]] = []
        self.scores: list[tuple[str, float, dict[str, Any]]] = []
        self.fail = fail
        self.flushes = 0

    @contextmanager
    def run(self, **kw: Any) -> Iterator[list[Any]]:
        if self.fail:
            raise RuntimeError("langfuse down")
        self.runs.append(kw)
        yield []

    def score(self, name: str, value: float, **kw: Any) -> None:
        self.scores.append((name, value, kw))

    def flush(self) -> None:
        self.flushes += 1


def test_trace_id_for() -> None:
    rid = "0123456789abcdef0123456789abcdef"
    assert trace_id_for(rid) == rid
    derived = trace_id_for("client-supplied-id")
    assert len(derived) == 32 and derived == trace_id_for("client-supplied-id")
    assert len(trace_id_for(None)) == 32


def test_make_tracer_needs_both_keys(settings: Settings) -> None:
    assert make_tracer(settings) is None
    settings.langfuse_public_key = SecretStr("pk-lf-test")
    assert make_tracer(settings) is None


def test_runs_are_traced_and_scored(settings: Settings) -> None:
    h = Harness(settings, script(draft=[small_approval()]), FakeSearch(POLICY_CHUNKS))
    tracer = FakeTracer()
    h.service.tracer = tracer
    token = request_id_var.set("ab" * 16)
    try:
        rec = h.start()
    finally:
        request_id_var.reset(token)
    assert rec.status == "completed"
    [run] = tracer.runs
    assert run["trace_id"] == "ab" * 16  # same id as the request id in the logs
    assert run["session_id"] == rec.run_id
    assert run["user_id"] == "key-test"
    names = {name: value for name, value, _ in tracer.scores}
    assert names == {"groundedness": 1.0, "checks_passed": 1.0, "needs_human": 0.0}
    assert tracer.flushes == 1


def test_reviewer_decision_scores_the_session(settings: Settings) -> None:
    h = Harness(
        settings,
        script(parse=[parsed(quantity=40, amount=30000.0)], draft=[big_approval()]),
        FakeSearch(POLICY_CHUNKS),
    )
    tracer = FakeTracer()
    h.service.tracer = tracer
    rec = h.start()
    assert ("needs_human", 1.0) in [(n, v) for n, v, _ in tracer.scores]
    h.service.resume(rec.run_id, {"action": "reject", "comment": "no"}, actor="sam")
    name, value, kw = tracer.scores[-1]
    assert (name, value, kw["session_id"]) == ("reviewer_agreement", 0.0, rec.run_id)
    assert [r["name"] for r in tracer.runs] == [
        "purchase-request:start",
        "purchase-request:resume",
    ]


def test_tracing_failure_never_breaks_a_run(settings: Settings) -> None:
    h = Harness(settings, script(draft=[small_approval()]), FakeSearch(POLICY_CHUNKS))
    h.service.tracer = FakeTracer(fail=True)
    assert h.start().status == "completed"


def test_real_handler_runs_through_the_graph(settings: Settings) -> None:
    """The real Langfuse client and LangChain handler, exporting to an unreachable host."""
    settings.langfuse_public_key = SecretStr("pk-lf-test")
    settings.langfuse_secret_key = SecretStr("sk-lf-test")
    settings.langfuse_host = "http://127.0.0.1:9"
    tracer = make_tracer(settings)
    assert isinstance(tracer, LangfuseTracer)
    h = Harness(settings, script(draft=[small_approval()]), FakeSearch(POLICY_CHUNKS))
    h.service.tracer = tracer
    assert h.start().status == "completed"
