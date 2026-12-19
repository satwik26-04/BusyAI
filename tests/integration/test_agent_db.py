"""The agent on real Postgres: checkpointer, run store, retrieval. The model is scripted."""

from datetime import date

import pytest

from app.db import pool
from app.graph.builder import build_graph
from app.graph.checkpoint import PooledPostgresSaver
from app.graph.nodes import Deps
from app.graph.runtime import make_search
from app.graph.service import AgentService, PgRunStore, RunNotPendingError
from app.settings import Settings
from app.tools.registry import get_runner
from app.tools.vendors import known_vendor_aliases
from tests.fakes import ScriptedLLM
from tests.test_graph import PLAN, all_supported, big_approval, parsed

pytestmark = pytest.mark.integration


def _service(settings: Settings, llm: ScriptedLLM) -> AgentService:
    saver = PooledPostgresSaver(pool.get_pool())
    saver.setup()
    deps = Deps(settings, llm, get_runner(), make_search(settings), known_vendor_aliases())
    return AgentService(build_graph(deps, saver), PgRunStore())


def test_pause_survives_a_new_service_instance_and_creates_po(indexed: Settings) -> None:
    settings = indexed.model_copy(update={"fx_mode": "fixture"})

    def script() -> ScriptedLLM:
        return ScriptedLLM(
            {
                "parse": [parsed(quantity=40, amount=30000.0)],
                "plan": [PLAN],
                "draft": [big_approval()],
                "judge": [all_supported],
            }
        )

    first = _service(settings, script())
    rec = first.start(
        text="40 laptops from Altora for 30,000 EUR",
        requester="dana@example.com",
        api_key_label="key-it",
        create_po=True,
        today=date(2026, 12, 19),
    )
    try:
        assert rec.status == "pending_approval", rec.error
        assert rec.pending is not None and rec.pending["kind"] == "review"
        retrieved = rec.pending["checks"]
        assert retrieved["abstain"]["triggered"] is False  # real hybrid search found the policy

        # A brand-new service (as after a restart) resumes from Postgres alone.
        second = _service(settings, script())
        done = second.resume(rec.run_id, {"action": "approve", "reviewer": "finance@example.com"})
        assert done.status == "completed", done.error
        assert done.result is not None
        po = done.result["purchase_order"]
        assert po["ok"] and po["output"]["po_number"].startswith("PO-")
        with pytest.raises(RunNotPendingError):
            second.resume(rec.run_id, {"action": "approve"})

        trail = second.store.audit_trail(rec.run_id)
        assert [(e.actor, e.action, e.kind) for e in trail] == [
            ("agent", "paused", "review"),
            ("finance@example.com", "approve", "review"),
        ]
        assert trail[1].after is not None and trail[1].after["status"] == "completed"
        assert rec.run_id in [r.run_id for r in second.store.list_runs("completed", 500)]
    finally:
        pool.run(
            lambda conn: conn.execute("DELETE FROM audit_log WHERE run_id = %s", (rec.run_id,))
        )
        pool.run(
            lambda conn: conn.execute(
                "DELETE FROM purchase_orders WHERE run_id = %s", (rec.run_id,)
            )
        )
        pool.run(lambda conn: conn.execute("DELETE FROM runs WHERE run_id = %s", (rec.run_id,)))
