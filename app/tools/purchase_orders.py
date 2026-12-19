"""create_purchase_order: the side-effect tool. Always needs a human approval.

Idempotent: the same idempotency key always returns the same PO, so a retried or resumed run can
never create a second order.
"""

from typing import Annotated

import psycopg
from psycopg.rows import DictRow
from pydantic import BaseModel, Field, StringConstraints

from app.db import pool
from app.tools.base import ToolContext, ToolError, ToolSpec
from app.tools.budget import CostCenter
from app.tools.fx import Currency


class CreatePurchaseOrderInput(BaseModel):
    idempotency_key: Annotated[str, StringConstraints(min_length=8, max_length=128)]
    vendor: str = Field(min_length=1, max_length=200)
    item: str = Field(min_length=1, max_length=500)
    quantity: int = Field(gt=0, le=1_000_000)
    amount: float = Field(gt=0, le=1e9, description="Total in the original currency")
    currency: Currency
    amount_eur: float = Field(gt=0, le=1e9)
    cost_center: CostCenter
    requester: str = Field(min_length=1, max_length=200)


class CreatePurchaseOrderOutput(BaseModel):
    po_number: str
    created: bool = Field(description="False when an existing PO was returned for the same key")
    status: str
    approved_by: str


def create_purchase_order(
    args: CreatePurchaseOrderInput, ctx: ToolContext
) -> CreatePurchaseOrderOutput:
    if ctx.approval is None:  # the runner checks too; never rely on one layer for side effects
        raise ToolError("A human approval is required to create a purchase order")
    approval = ctx.approval

    def write(conn: psycopg.Connection[DictRow]) -> CreatePurchaseOrderOutput:
        row = conn.execute(
            """
            INSERT INTO purchase_orders (
                po_number, idempotency_key, run_id, vendor, item, quantity, amount, currency,
                amount_eur, cost_center, requester, approved_by, approval_id
            )
            VALUES (
                'PO-' || to_char(now(), 'YYYY') || '-' || lpad(nextval('po_number_seq')::text, 6, '0'),
                %(key)s, %(run_id)s, %(vendor)s, %(item)s, %(quantity)s, %(amount)s, %(currency)s,
                %(amount_eur)s, %(cost_center)s, %(requester)s, %(approved_by)s, %(approval_id)s
            )
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING po_number, status, approved_by
            """,
            {
                "key": args.idempotency_key,
                "run_id": ctx.run_id,
                "vendor": args.vendor,
                "item": args.item,
                "quantity": args.quantity,
                "amount": args.amount,
                "currency": args.currency,
                "amount_eur": args.amount_eur,
                "cost_center": args.cost_center,
                "requester": args.requester,
                "approved_by": approval.approved_by,
                "approval_id": approval.approval_id,
            },
        ).fetchone()
        if row is not None:
            return CreatePurchaseOrderOutput(created=True, **row)
        existing = conn.execute(
            "SELECT po_number, status, approved_by FROM purchase_orders WHERE idempotency_key = %s",
            (args.idempotency_key,),
        ).fetchone()
        if existing is None:  # pragma: no cover - conflict implies the row exists
            raise ToolError("Purchase order conflict could not be resolved", retryable=True)
        return CreatePurchaseOrderOutput(created=False, **existing)

    return pool.run(write)


CREATE_PURCHASE_ORDER = ToolSpec(
    name="create_purchase_order",
    description=(
        "Create a purchase order. Commits company funds, so it only runs after a human approved "
        "the request; never call it during planning."
    ),
    input_model=CreatePurchaseOrderInput,
    output_model=CreatePurchaseOrderOutput,
    fn=create_purchase_order,
    read_only=False,
    requires_approval=True,
)
