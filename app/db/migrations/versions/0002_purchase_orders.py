"""Purchase orders created by the side-effect tool, keyed by an idempotency key.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-19
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE SEQUENCE po_number_seq START 1")
    op.execute(
        """
        CREATE TABLE purchase_orders (
            id              bigserial PRIMARY KEY,
            po_number       text NOT NULL UNIQUE,
            idempotency_key text NOT NULL UNIQUE,
            run_id          text NOT NULL,
            vendor          text NOT NULL,
            item            text NOT NULL,
            quantity        integer NOT NULL CHECK (quantity > 0),
            amount          numeric(14, 2) NOT NULL CHECK (amount > 0),
            currency        char(3) NOT NULL,
            amount_eur      numeric(14, 2) NOT NULL CHECK (amount_eur > 0),
            cost_center     text NOT NULL,
            requester       text NOT NULL,
            approved_by     text NOT NULL,
            approval_id     text NOT NULL,
            status          text NOT NULL DEFAULT 'created',
            created_at      timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX purchase_orders_run_id ON purchase_orders (run_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS purchase_orders")
    op.execute("DROP SEQUENCE IF EXISTS po_number_seq")
