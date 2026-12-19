from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


@pytest.fixture
def settings() -> Settings:
    # _env_file=None keeps a developer's local .env out of the tests. The open review preview is
    # off by default here; tests/test_open_review.py switches it on.
    return Settings(_env_file=None, environment="test", open_review_until=None)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client
