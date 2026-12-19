"""Local CPU embeddings with fastembed. Knowledge base text never leaves the service."""

import threading
from collections.abc import Sequence
from typing import Protocol

from fastembed import TextEmbedding

from app.settings import Settings


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model_name: str, dim: int, cache_dir: str | None = None) -> None:
        self.dim = dim
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()  # type: ignore[no-any-return]


_lock = threading.Lock()
_embedder: Embedder | None = None


def get_embedder(settings: Settings) -> Embedder:
    """Load the model once per process (about 70 MB on disk, ~130 MB in memory)."""
    global _embedder
    with _lock:
        if _embedder is None:
            cache = str(settings.fastembed_cache_dir) if settings.fastembed_cache_dir else None
            _embedder = FastEmbedder(settings.embedding_model, settings.embedding_dim, cache)
        return _embedder


def set_embedder(embedder: Embedder | None) -> None:
    """Swap the embedder (tests use a deterministic fake)."""
    global _embedder
    with _lock:
        _embedder = embedder


def to_pgvector(vec: Sequence[float]) -> str:
    """pgvector text literal, cast with ::vector in SQL."""
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"
