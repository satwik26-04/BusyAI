"""Split markdown documents into section-aware chunks with stable ids.

Chunk ids look like `approval-matrix#automatic-approval-limit` (plus `-2`, `-3` when a long section
is windowed). They stay the same across re-ingestion as long as the heading does not change, so the
golden set and stored citations keep pointing at the right text.

Token counts are approximated as words x 4/3, which is close enough for English prose with the
bge tokenizer and avoids loading a tokenizer just to chunk.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

TOKENS_PER_WORD = 4 / 3
_HEADING_1 = re.compile(r"^#\s+(.+?)\s*$")
_HEADING_2 = re.compile(r"^##\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    section: str
    position: int
    content: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.embedding_text.encode()).hexdigest()

    @property
    def embedding_text(self) -> str:
        """Text that gets embedded: the heading path gives a short section its context."""
        return f"{self.title} - {self.section}\n\n{self.content}"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def estimate_tokens(text: str) -> int:
    return round(len(text.split()) * TOKENS_PER_WORD)


def _windows(words: list[str], max_words: int, overlap_words: int) -> list[list[str]]:
    if len(words) <= max_words:
        return [words]
    step = max(1, max_words - overlap_words)
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + max_words])
        if start + max_words >= len(words):
            break
    return out


def split_sections(markdown: str, fallback_title: str) -> tuple[str, list[tuple[str, str]]]:
    """Return the document title and its (section heading, body) pairs.

    Text before the first `##` heading becomes an "Overview" section.
    """
    title = fallback_title
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in markdown.splitlines():
        if (m := _HEADING_1.match(line)) and title == fallback_title:
            title = m.group(1)
            continue
        if m := _HEADING_2.match(line):
            sections.append((m.group(1), []))
            continue
        sections[-1][1].append(line)
    cleaned = [(name, "\n".join(lines).strip()) for name, lines in sections]
    return title, [(name, body) for name, body in cleaned if body]


def chunk_document(
    markdown: str, source: str, *, max_tokens: int = 500, overlap_tokens: int = 60
) -> list[Chunk]:
    doc_slug = source.removesuffix(".md")
    title, sections = split_sections(markdown, fallback_title=Path(doc_slug).name)
    max_words = max(1, int(max_tokens / TOKENS_PER_WORD))
    overlap_words = int(overlap_tokens / TOKENS_PER_WORD)

    chunks: list[Chunk] = []
    seen: set[str] = set()
    for section, body in sections:
        base_id = f"{doc_slug}#{slugify(section)}"
        while base_id in seen:  # duplicate headings in one document
            base_id += "-dup"
        seen.add(base_id)
        windows = _windows(body.split(" "), max_words, overlap_words)
        for i, words in enumerate(windows):
            chunks.append(
                Chunk(
                    id=base_id if len(windows) == 1 else f"{base_id}-{i + 1}",
                    source=source,
                    title=title,
                    section=section,
                    position=len(chunks),
                    content=" ".join(words).strip(),
                )
            )
    return chunks


def load_corpus(kb_dir: Path, *, max_tokens: int = 500, overlap_tokens: int = 60) -> list[Chunk]:
    """Chunk every markdown file under `kb_dir`; sources are posix paths relative to it."""
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.rglob("*.md")):
        source = path.relative_to(kb_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        chunks.extend(
            chunk_document(text, source, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        )
    return chunks
