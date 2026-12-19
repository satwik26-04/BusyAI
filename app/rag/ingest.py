"""Ingestion pipeline: load -> chunk -> embed (only what changed) -> upsert -> prune."""

import logging
import time
from dataclasses import dataclass

import psycopg
from psycopg.rows import DictRow

from app.rag.chunking import Chunk, load_corpus
from app.rag.embeddings import Embedder, to_pgvector
from app.settings import Settings

logger = logging.getLogger(__name__)

EMBED_BATCH = 32


@dataclass(frozen=True)
class IngestReport:
    sources: int
    chunks: int
    embedded: int
    unchanged: int
    deleted: int
    duration_ms: float


def ingest(
    conn: psycopg.Connection[DictRow], settings: Settings, embedder: Embedder
) -> IngestReport:
    started = time.perf_counter()
    if not settings.kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {settings.kb_dir}")
    chunks = load_corpus(
        settings.kb_dir,
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    if not chunks:
        raise ValueError(f"No markdown documents found in {settings.kb_dir}")
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk ids; check for repeated headings")

    existing = {
        row["id"]: row["content_hash"]
        for row in conn.execute("SELECT id, content_hash FROM kb_chunks").fetchall()
    }
    changed = [c for c in chunks if existing.get(c.id) != c.content_hash]
    unchanged = [c for c in chunks if existing.get(c.id) == c.content_hash]

    vectors: list[list[float]] = []
    for i in range(0, len(changed), EMBED_BATCH):
        vectors.extend(
            embedder.embed_passages([c.embedding_text for c in changed[i : i + EMBED_BATCH]])
        )

    with conn.transaction():
        for chunk, vec in zip(changed, vectors, strict=True):
            _upsert(conn, chunk, to_pgvector(vec))
        # Unchanged chunks may still have moved position within their document.
        for chunk in unchanged:
            conn.execute(
                "UPDATE kb_chunks SET position = %s WHERE id = %s AND position <> %s",
                (chunk.position, chunk.id, chunk.position),
            )
        stale = sorted(set(existing) - set(ids))
        if stale:
            conn.execute("DELETE FROM kb_chunks WHERE id = ANY(%s)", (stale,))

    report = IngestReport(
        sources=len({c.source for c in chunks}),
        chunks=len(chunks),
        embedded=len(changed),
        unchanged=len(unchanged),
        deleted=len(stale),
        duration_ms=round((time.perf_counter() - started) * 1000, 1),
    )
    logger.info("ingest complete", extra=report.__dict__)
    return report


def _upsert(conn: psycopg.Connection[DictRow], chunk: Chunk, vector: str) -> None:
    conn.execute(
        """
        INSERT INTO kb_chunks (id, source, title, section, position, content, content_hash, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT (id) DO UPDATE SET
            source = EXCLUDED.source,
            title = EXCLUDED.title,
            section = EXCLUDED.section,
            position = EXCLUDED.position,
            content = EXCLUDED.content,
            content_hash = EXCLUDED.content_hash,
            embedding = EXCLUDED.embedding,
            updated_at = now()
        """,
        (
            chunk.id,
            chunk.source,
            chunk.title,
            chunk.section,
            chunk.position,
            chunk.content,
            chunk.content_hash,
            vector,
        ),
    )
