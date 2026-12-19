"""Runs (one per request) and the dead-letter table for unrecoverable failures.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-19
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE runs (
            run_id        text PRIMARY KEY,
            status        text NOT NULL CHECK (
                              status IN ('running', 'pending_approval', 'completed', 'rejected', 'failed')
                          ),
            requester     text NOT NULL,
            api_key_label text NOT NULL,
            request_text  text NOT NULL,
            create_po     boolean NOT NULL DEFAULT false,
            pending       jsonb,
            result        jsonb,
            error         jsonb,
            created_at    timestamptz NOT NULL DEFAULT now(),
            updated_at    timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX runs_status_updated ON runs (status, updated_at DESC)")
    op.execute(
        """
        CREATE TABLE dead_letters (
            id         bigserial PRIMARY KEY,
            run_id     text NOT NULL,
            stage      text NOT NULL,
            error_type text NOT NULL,
            message    text NOT NULL,
            details    jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX dead_letters_run_id ON dead_letters (run_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS dead_letters")
    op.execute("DROP TABLE IF EXISTS runs")
