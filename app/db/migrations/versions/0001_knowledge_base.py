"""Knowledge base chunks with pgvector embeddings and full-text search.

Revision ID: 0001
Revises:
Create Date: 2026-12-19
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE kb_chunks (
            id           text PRIMARY KEY,
            source       text NOT NULL,
            title        text NOT NULL,
            section      text NOT NULL,
            position     integer NOT NULL,
            content      text NOT NULL,
            content_hash text NOT NULL,
            embedding    vector(384) NOT NULL,
            tsv          tsvector GENERATED ALWAYS AS (
                             to_tsvector('english', title || ' ' || section || ' ' || content)
                         ) STORED,
            updated_at   timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "CREATE INDEX kb_chunks_embedding_hnsw ON kb_chunks "
        "USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute("CREATE INDEX kb_chunks_tsv_gin ON kb_chunks USING gin (tsv)")
    op.execute("CREATE INDEX kb_chunks_source ON kb_chunks (source)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS kb_chunks")
