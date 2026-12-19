"""Langfuse tracing. Optional: without keys every function here is a no-op.

One HTTP request that drives the agent is one Langfuse trace, and the trace id is the request id
from the logs (or a stable hash of it when it is not 32 hex characters). All traces of a run share
the run id as their session, so a paused run and the reviewer's resume read as one story.
"""

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol

from app import __version__
from app.settings import Settings

logger = logging.getLogger(__name__)

_HEX32 = re.compile(r"^[0-9a-f]{32}$")


class Tracer(Protocol):
    def run(
        self, *, name: str, trace_id: str, session_id: str, user_id: str, metadata: dict[str, Any]
    ) -> Any: ...
    def score(
        self,
        name: str,
        value: float,
        *,
        trace_id: str | None = None,
        session_id: str | None = None,
        comment: str | None = None,
    ) -> None: ...
    def flush(self) -> None: ...


def trace_id_for(request_id: str | None) -> str:
    """A valid Langfuse trace id: the request id itself when it already is one."""
    from langfuse import Langfuse

    if request_id and _HEX32.match(request_id):
        return request_id
    return Langfuse.create_trace_id(seed=request_id) if request_id else Langfuse.create_trace_id()


class LangfuseTracer:
    def __init__(self, settings: Settings) -> None:
        from langfuse import Langfuse

        assert settings.langfuse_public_key and settings.langfuse_secret_key
        self.client = Langfuse(
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_host,
            environment=settings.environment,
            release=__version__,
        )

    @contextmanager
    def run(
        self, *, name: str, trace_id: str, session_id: str, user_id: str, metadata: dict[str, Any]
    ) -> Iterator[list[Any]]:
        """Open the root span; yields the callbacks to pass to the graph."""
        from langfuse import propagate_attributes
        from langfuse.langchain import CallbackHandler

        with (
            self.client.start_as_current_observation(
                as_type="agent", name=name, trace_context={"trace_id": trace_id}
            ) as span,
            propagate_attributes(
                session_id=session_id,
                user_id=user_id,
                metadata={k: str(v)[:200] for k, v in metadata.items()},
                version=__version__,
            ),
        ):
            handler = CallbackHandler()
            try:
                yield [handler]
            finally:
                span.update(metadata={"run_id": session_id})

    def score(
        self,
        name: str,
        value: float,
        *,
        trace_id: str | None = None,
        session_id: str | None = None,
        comment: str | None = None,
    ) -> None:
        try:
            self.client.create_score(
                name=name, value=value, trace_id=trace_id, session_id=session_id, comment=comment
            )
        except Exception:
            logger.warning("langfuse score failed", extra={"score": name})

    def flush(self) -> None:
        try:
            self.client.flush()
        except Exception:
            logger.warning("langfuse flush failed")


def make_tracer(settings: Settings) -> Tracer | None:
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        return LangfuseTracer(settings)
    except Exception:
        logger.exception("langfuse disabled: client could not start")
        return None
