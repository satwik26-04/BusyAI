import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.db import pool
from app.settings import Settings
from app.tools.base import Approval, ToolContext
from app.tools.registry import get_runner

pytestmark = pytest.mark.integration


def _args(key: str) -> dict[str, object]:
    return {
        "idempotency_key": key,
        "vendor": "Altora Systems",
        "item": "Standard business laptop",
        "quantity": 8,
        "amount": 8800,
        "currency": "EUR",
        "amount_eur": 8800,
        "cost_center": "CC-1001",
        "requester": "test@example.com",
    }


def test_purchase_order_is_idempotent(db_settings: Settings) -> None:
    key = f"test-{uuid.uuid4()}"
    ctx = ToolContext(
        settings=db_settings,
        run_id="it-run",
        approval=Approval(approved_by="reviewer@example.com", approval_id="ap-1"),
    )
    runner = get_runner()
    try:
        first = runner.call("create_purchase_order", _args(key), ctx)
        assert first.ok, first.error
        assert first.output is not None and first.output["created"] is True
        assert first.output["po_number"].startswith("PO-")

        # Concurrent retries of the same call (e.g. a resumed run) return the same PO.
        with ThreadPoolExecutor(4) as ex:
            again = list(
                ex.map(lambda _: runner.call("create_purchase_order", _args(key), ctx), range(4))
            )
        assert all(o.ok for o in again)
        assert {o.output["po_number"] for o in again if o.output} == {first.output["po_number"]}
        assert not any(o.output and o.output["created"] for o in again)

        count = pool.run(
            lambda conn: conn.execute(
                "SELECT count(*) AS n FROM purchase_orders WHERE idempotency_key = %s", (key,)
            ).fetchone()
        )
        assert count is not None and count["n"] == 1
    finally:
        pool.run(
            lambda conn: conn.execute(
                "DELETE FROM purchase_orders WHERE idempotency_key = %s", (key,)
            )
        )
