"""Hybrid retrieval: pgvector cosine similarity + Postgres full-text, fused with Reciprocal Rank Fusion.

Full-text uses an OR of the query's stemmed lexemes (websearch_to_tsquery would AND them, which
rarely matches a natural-language question). Every hit carries its cosine similarity, which the
abstain rule uses, and its chunk id, which citations use.
"""

from dataclasses import dataclass

import psycopg
from psycopg.rows import DictRow

from app.rag.embeddings import Embedder, to_pgvector

RRF_K = 60

HYBRID_SQL = """
WITH q AS (
    SELECT %(emb)s::vector AS emb,
           to_tsquery('simple', coalesce((
               SELECT string_agg(quote_literal(lexeme), ' | ')
               FROM unnest(tsvector_to_array(to_tsvector('english', %(text)s))) AS lexeme
           ), '')) AS tsq
),
vec AS (
    SELECT id, row_number() OVER (ORDER BY dist) AS rnk
    FROM (
        SELECT c.id, c.embedding <=> q.emb AS dist
        FROM kb_chunks c, q
        ORDER BY dist
        LIMIT %(n)s
    ) nearest
),
txt AS (
    SELECT id, row_number() OVER (ORDER BY rank DESC, id) AS rnk
    FROM (
        SELECT c.id, ts_rank_cd(c.tsv, q.tsq) AS rank
        FROM kb_chunks c, q
        WHERE c.tsv @@ q.tsq
        ORDER BY rank DESC, c.id
        LIMIT %(n)s
    ) matched
),
fused AS (
    SELECT id,
           sum(1.0 / (%(rrf_k)s + rnk)) AS score,
           min(rnk) FILTER (WHERE src = 'vec') AS vector_rank,
           min(rnk) FILTER (WHERE src = 'txt') AS text_rank
    FROM (
        SELECT id, rnk, 'vec' AS src FROM vec
        UNION ALL
        SELECT id, rnk, 'txt' AS src FROM txt
    ) ranked
    GROUP BY id
)
SELECT c.id, c.source, c.title, c.section, c.content,
       1 - (c.embedding <=> q.emb) AS similarity,
       f.score, f.vector_rank, f.text_rank
FROM fused f
JOIN kb_chunks c USING (id)
CROSS JOIN q
ORDER BY f.score DESC, similarity DESC
LIMIT %(k)s
"""


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    source: str
    title: str
    section: str
    content: str
    similarity: float
    score: float
    vector_rank: int | None
    text_rank: int | None


def hybrid_search(
    conn: psycopg.Connection[DictRow],
    embedder: Embedder,
    query: str,
    *,
    k: int = 5,
    candidates: int = 20,
) -> list[RetrievedChunk]:
    query = query.strip()
    if not query:
        return []
    rows = conn.execute(
        HYBRID_SQL,
        {
            "emb": to_pgvector(embedder.embed_query(query)),
            "text": query,
            "n": max(candidates, k),
            "k": k,
            "rrf_k": RRF_K,
        },
    ).fetchall()
    return [
        RetrievedChunk(
            id=row["id"],
            source=row["source"],
            title=row["title"],
            section=row["section"],
            content=row["content"],
            similarity=float(row["similarity"]),
            score=float(row["score"]),
            vector_rank=row["vector_rank"],
            text_rank=row["text_rank"],
        )
        for row in rows
    ]


def get_chunks(conn: psycopg.Connection[DictRow], ids: list[str]) -> dict[str, RetrievedChunk]:
    """Fetch chunks by id (the citation check and reviewer page use this)."""
    rows = conn.execute(
        "SELECT id, source, title, section, content FROM kb_chunks WHERE id = ANY(%s)", (ids,)
    ).fetchall()
    return {
        row["id"]: RetrievedChunk(
            id=row["id"],
            source=row["source"],
            title=row["title"],
            section=row["section"],
            content=row["content"],
            similarity=1.0,
            score=0.0,
            vector_rank=None,
            text_rank=None,
        )
        for row in rows
    }
