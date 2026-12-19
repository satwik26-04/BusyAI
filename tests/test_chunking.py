from pathlib import Path

from app.rag.chunking import chunk_document, estimate_tokens, load_corpus, slugify

KB_DIR = Path(__file__).parents[1] / "data" / "kb"

DOC = """# Approval matrix

Intro paragraph about the matrix.

## Approval levels

Up to 5,000 EUR: team lead.

## Automatic approval limit

Requests above 10,000 EUR need a human.
"""


def test_sections_become_chunks_with_stable_ids() -> None:
    chunks = chunk_document(DOC, "approval-matrix.md")
    assert [c.id for c in chunks] == [
        "approval-matrix#overview",
        "approval-matrix#approval-levels",
        "approval-matrix#automatic-approval-limit",
    ]
    assert all(c.title == "Approval matrix" for c in chunks)
    assert chunks[2].content == "Requests above 10,000 EUR need a human."
    assert [c.position for c in chunks] == [0, 1, 2]


def test_embedding_text_carries_heading_path() -> None:
    chunk = chunk_document(DOC, "approval-matrix.md")[1]
    assert chunk.embedding_text.startswith("Approval matrix - Approval levels")


def test_hash_changes_with_content_only() -> None:
    a = chunk_document(DOC, "approval-matrix.md")[1]
    b = chunk_document(DOC.replace("5,000", "6,000"), "approval-matrix.md")[1]
    c = chunk_document(DOC, "approval-matrix.md")[1]
    assert a.content_hash != b.content_hash
    assert a.content_hash == c.content_hash


def test_long_sections_are_windowed_with_overlap() -> None:
    words = [f"w{i}" for i in range(1000)]
    doc = "# T\n\n## Long\n\n" + " ".join(words)
    chunks = chunk_document(doc, "t.md", max_tokens=200, overlap_tokens=40)
    assert len(chunks) > 1
    assert [c.id for c in chunks][:2] == ["t#long-1", "t#long-2"]
    assert all(estimate_tokens(c.content) <= 200 for c in chunks)
    first, second = chunks[0].content.split(), chunks[1].content.split()
    assert first[-30:] == second[:30]  # 40 tokens ~= 30 words of overlap
    assert chunks[-1].content.split()[-1] == "w999"  # nothing dropped at the end


def test_duplicate_headings_get_unique_ids() -> None:
    doc = "# T\n\n## Notes\n\na\n\n## Notes\n\nb\n"
    ids = [c.id for c in chunk_document(doc, "t.md")]
    assert len(ids) == len(set(ids))


def test_slugify() -> None:
    assert slugify("Approval levels (EUR)") == "approval-levels-eur"
    assert slugify("!!!") == "section"


def test_real_corpus_chunks_cleanly() -> None:
    chunks = load_corpus(KB_DIR)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert "approval-matrix#automatic-approval-limit" in ids
    assert "vendors/redmark-logistics#blocked-status" in ids
    assert all(estimate_tokens(c.content) <= 500 for c in chunks)
    assert {c.source for c in chunks} >= {"procurement-policy.md", "vendors/altora-systems.md"}
