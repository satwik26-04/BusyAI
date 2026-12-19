"""Postgres connection pool (sync psycopg).

Sync on purpose: FastAPI runs sync handlers in its threadpool, LangGraph's PostgresSaver uses the same
pool, and it sidesteps psycopg's async limits on Windows. Connections use autocommit and dict rows,
which the LangGraph checkpointer requires, and disable server-side prepared statements so they work
behind Neon's PgBouncer pooler.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from app.settings import Settings

logger = logging.getLogger(__name__)


_pool: ConnectionPool[psycopg.Connection[DictRow]] | None = None


class DatabaseNotConfiguredError(RuntimeError):
    pass


def connection_kwargs() -> dict[str, Any]:
    return {"autocommit": True, "prepare_threshold": None, "row_factory": dict_row}


def open_pool(settings: Settings) -> ConnectionPool[psycopg.Connection[DictRow]]:
    """Create the process-wide pool. Does not block: Neon may still be waking up."""
    global _pool
    if settings.database_url is None:
        raise DatabaseNotConfiguredError("DATABASE_URL is not set")
    if _pool is None:
        _pool = ConnectionPool(
            settings.database_url.get_secret_value(),
            min_size=1,
            max_size=settings.db_pool_max_size,
            kwargs={**connection_kwargs(), "connect_timeout": int(settings.db_connect_timeout_s)},
            # Neon suspends idle computes; check connections before handing them out.
            check=ConnectionPool.check_connection,
            max_idle=240,
            timeout=settings.db_connect_timeout_s * 2,
            open=False,
            name="busyai",
        )
        _pool.open(wait=False)
    return _pool


def get_pool() -> ConnectionPool[psycopg.Connection[DictRow]]:
    if _pool is None:
        raise DatabaseNotConfiguredError("Database pool is not open")
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def pool_is_open() -> bool:
    return _pool is not None


# Retries cover Neon's scale-to-zero wake-up and brief network blips. Query errors are not retried.
db_retry = retry(
    retry=retry_if_exception_type((psycopg.OperationalError, psycopg.errors.AdminShutdown)),
    wait=wait_random_exponential(multiplier=0.5, max=5),
    stop=stop_after_attempt(3),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING),
)


@contextmanager
def connection() -> Iterator[psycopg.Connection[DictRow]]:
    with get_pool().connection() as conn:
        yield conn


def run[T](fn: Callable[[psycopg.Connection[DictRow]], T]) -> T:
    """Run `fn` with a pooled connection, retrying connection-level failures."""

    @db_retry
    def _attempt() -> T:
        with connection() as conn:
            return fn(conn)

    return _attempt()


def sqlalchemy_url(url: str) -> str:
    """Alembic goes through SQLAlchemy, which needs the psycopg 3 driver named explicitly."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url
