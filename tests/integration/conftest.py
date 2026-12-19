"""Integration fixtures: a real Postgres with pgvector, never the production database.

Uses TEST_DATABASE_URL (a Neon branch locally, a pgvector service container in CI).
Skipped when it is not set.
"""

from collections.abc import Iterator

import pytest

from app.db import pool
from app.db.migrate import upgrade_to_head
from app.rag.embeddings import Embedder, get_embedder
from app.rag.ingest import ingest
from app.settings import Settings


@pytest.fixture(scope="session")
def db_settings() -> Iterator[Settings]:
    base = Settings()
    if base.test_database_url is None:
        pytest.skip("TEST_DATABASE_URL is not set")
    test_url = base.test_database_url.get_secret_value()
    if base.database_url is not None and base.database_url.get_secret_value() == test_url:
        pytest.fail("TEST_DATABASE_URL must not be the production DATABASE_URL")
    settings = base.model_copy(update={"database_url": base.test_database_url})
    upgrade_to_head(test_url)
    pool.close_pool()
    pool.open_pool(settings)
    yield settings
    pool.close_pool()


@pytest.fixture(scope="session")
def embedder(db_settings: Settings) -> Embedder:
    return get_embedder(db_settings)


@pytest.fixture(scope="session")
def indexed(db_settings: Settings, embedder: Embedder) -> Settings:
    """The real knowledge base, ingested once per test session."""
    pool.run(lambda conn: ingest(conn, db_settings, embedder))
    return db_settings
