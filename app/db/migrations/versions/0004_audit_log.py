"""Audit log: who did what to a run, when, and what changed.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-19
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE audit_log (
            id         bigserial PRIMARY KEY,
            run_id     text NOT NULL,
            actor      text NOT NULL,
            action     text NOT NULL,
            kind       text,
            comment    text,
            changes    jsonb,
            before     jsonb,
            after      jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX audit_log_run_id ON audit_log (run_id, created_at)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS audit_log")
