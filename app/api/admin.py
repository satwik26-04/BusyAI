"""Admin endpoints: re-index the knowledge base and inspect retrieval. Admin key required."""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from app.api.deps import SettingsDep, require_admin
from app.db import pool
from app.rag.embeddings import get_embedder
from app.rag.ingest import ingest
from app.rag.retrieval import hybrid_search

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class IngestResponse(BaseModel):
    sources: int
    chunks: int
    embedded: int
    unchanged: int
    deleted: int
    duration_ms: float


class SearchHit(BaseModel):
    id: str
    source: str
    section: str
    similarity: float
    score: float
    vector_rank: int | None
    text_rank: int | None
    content: str


@router.post("/ingest", response_model=IngestResponse)
def ingest_kb(settings: SettingsDep) -> IngestResponse:
    embedder = get_embedder(settings)
    report = pool.run(lambda conn: ingest(conn, settings, embedder))
    return IngestResponse(**asdict(report))


@router.get("/search", response_model=list[SearchHit])
def search_kb(
    settings: SettingsDep,
    q: Annotated[str, Query(min_length=1, max_length=500)],
    k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> list[SearchHit]:
    embedder = get_embedder(settings)
    hits = pool.run(
        lambda conn: hybrid_search(conn, embedder, q, k=k, candidates=settings.retrieval_candidates)
    )
    return [SearchHit(**{f: getattr(h, f) for f in SearchHit.model_fields}) for h in hits]
