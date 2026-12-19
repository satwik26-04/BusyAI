"""Postgres checkpointer without the process-wide lock.

LangGraph's PostgresSaver wraps every query in one `threading.Lock`, which protects a single shared
connection. With a connection pool each query checks out its own connection, so the lock only
serialises the checkpoint I/O of every run in the process: the load test showed eight concurrent
runs finishing one after another. With a pool (and no pipeline) the lock is not needed.
"""

from contextlib import nullcontext
from typing import Any, cast

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool


class PooledPostgresSaver(PostgresSaver):
    def __init__(self, pool: ConnectionPool[Any]) -> None:
        super().__init__(pool)
        self.lock = cast(Any, nullcontext())
