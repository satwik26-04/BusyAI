"""Build the production agent: real models, tools, retrieval and the Postgres checkpointer."""

import logging
import threading

from app.db import pool
from app.graph.builder import build_graph
from app.graph.checkpoint import PooledPostgresSaver
from app.graph.nodes import Deps, SearchFn
from app.graph.service import AgentService, PgRunStore
from app.llm.client import ChainLLM
from app.notify import make_notifier
from app.observability import make_tracer
from app.rag.embeddings import get_embedder
from app.rag.retrieval import RetrievedChunk, hybrid_search
from app.settings import Settings
from app.tools.registry import get_runner
from app.tools.vendors import known_vendor_aliases

__all__ = ["AgentService", "get_service", "init_service", "reset_service"]

logger = logging.getLogger(__name__)

_service: AgentService | None = None
_lock = threading.Lock()


def make_search(settings: Settings) -> SearchFn:
    def search(query: str, k: int) -> list[RetrievedChunk]:
        embedder = get_embedder(settings)
        return pool.run(
            lambda conn: hybrid_search(
                conn, embedder, query, k=k, candidates=settings.retrieval_candidates
            )
        )

    return search


def init_service(settings: Settings) -> AgentService:
    """Create the checkpointer tables and the service. Requires an open pool."""
    global _service
    with _lock:
        if _service is None:
            checkpointer = PooledPostgresSaver(pool.get_pool())
            checkpointer.setup()
            llm = ChainLLM(settings)
            deps = Deps(
                settings=settings,
                llm=llm,
                runner=get_runner(),
                search=make_search(settings),
                known_vendors=known_vendor_aliases(),
            )
            _service = AgentService(
                build_graph(deps, checkpointer),
                PgRunStore(),
                models_available=lambda: bool(llm.providers()),
                notify=make_notifier(settings),
                tracer=make_tracer(settings),
            )
        return _service


def get_service() -> AgentService | None:
    return _service


def reset_service() -> None:
    global _service
    _service = None
