import os

import psycopg
import pytest

from hybrid_rag.config import Settings
from hybrid_rag.db import init_schema, open_pool
from hybrid_rag.providers import OfflineEmbedder
from hybrid_rag.search import Searcher

# A separate database: every test empties the tables.
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag_test"
)


@pytest.fixture(scope="session")
def _pool():
    if not psycopg.conninfo.conninfo_to_dict(TEST_DATABASE_URL)["dbname"].endswith("_test"):
        pytest.exit("TEST_DATABASE_URL must name a database ending in _test; tests empty it.")
    init_schema(TEST_DATABASE_URL)
    with open_pool(TEST_DATABASE_URL) as pool:
        yield pool


@pytest.fixture
def pool(_pool):
    with _pool.connection() as conn:
        conn.execute("TRUNCATE documents, reports CASCADE")
    return _pool


@pytest.fixture
def settings():
    return Settings(_env_file=None, database_url=TEST_DATABASE_URL, provider="offline")


@pytest.fixture
def embedder():
    return OfflineEmbedder()


@pytest.fixture
def searcher(pool, embedder, settings):
    return Searcher(pool, embedder, None, settings)
