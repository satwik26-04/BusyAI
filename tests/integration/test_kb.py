from pathlib import Path

import pytest

from app.db import pool
from app.rag.embeddings import Embedder
from app.rag.ingest import ingest
from app.rag.retrieval import get_chunks, hybrid_search
from app.settings import Settings

pytestmark = pytest.mark.integration


def test_reingest_is_incremental(indexed: Settings, embedder: Embedder) -> None:
    report = pool.run(lambda conn: ingest(conn, indexed, embedder))
    assert report.embedded == 0
    assert report.deleted == 0
    assert report.unchanged == report.chunks > 20


def test_changed_and_removed_documents(
    indexed: Settings, embedder: Embedder, tmp_path: Path
) -> None:
    kb = tmp_path / "kb"
    (kb / "vendors").mkdir(parents=True)
    src = indexed.kb_dir
    for rel in ("approval-matrix.md", "vendors/altora-systems.md"):
        (kb / rel).write_text((src / rel).read_text(encoding="utf-8"), encoding="utf-8")
    altora = kb / "vendors/altora-systems.md"
    altora.write_text(altora.read_text(encoding="utf-8").replace("97 percent", "91 percent"))

    small = indexed.model_copy(update={"kb_dir": kb})
    try:
        report = pool.run(lambda conn: ingest(conn, small, embedder))
        assert report.embedded == 1  # only the edited section is re-embedded
        assert report.deleted > 0  # chunks of documents that disappeared are pruned
    finally:
        restored = pool.run(lambda conn: ingest(conn, indexed, embedder))
    assert restored.deleted == 0
    assert restored.embedded > 0


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Who has to approve a 30,000 EUR purchase?", "approval-matrix#approval-levels"),
        (
            "Can the assistant approve requests above 10,000 euros on its own?",
            "approval-matrix#automatic-approval-limit",
        ),
        ("Is Redmark Logistics allowed as a vendor?", "vendors/redmark-logistics#blocked-status"),
        ("FA-2026-014 discount", "vendors/altora-systems#framework-agreement"),
    ],
)
def test_hybrid_search_finds_expected_chunk(
    indexed: Settings, embedder: Embedder, query: str, expected: str
) -> None:
    hits = pool.run(lambda conn: hybrid_search(conn, embedder, query, k=5))
    assert expected in [h.id for h in hits]
    assert all(0 <= h.similarity <= 1.0001 for h in hits)


def test_unrelated_query_scores_below_abstain_cutoff(indexed: Settings, embedder: Embedder) -> None:
    hits = pool.run(
        lambda conn: hybrid_search(conn, embedder, "best pizza dough hydration ratio", k=5)
    )
    assert max(h.similarity for h in hits) < indexed.abstain_similarity


def test_get_chunks_by_id(indexed: Settings) -> None:
    found = pool.run(
        lambda conn: get_chunks(conn, ["approval-matrix#approval-levels", "missing#nope"])
    )
    assert set(found) == {"approval-matrix#approval-levels"}
