"""Fixtures shared by the tests that need a real database.

They use their own database, docurag_test, which is created and deleted here.
If the database is not reachable the tests are skipped, unless
REQUIRE_DATABASE=1 is set (as in CI): then they fail.
"""

import os
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from app.config import database_url

TEST_DB = "docurag_test"
ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"


def migration_config(url):
    """Return the Alembic settings, pointed at the given database."""
    config = Config(str(ALEMBIC_INI))
    config.attributes["url"] = url  # read by migrations/env.py
    return config


@pytest.fixture(scope="session")
def test_url():
    """Create an empty test database once, and delete it after all tests."""
    try:
        url = database_url()
        if urlsplit(url).hostname not in ("127.0.0.1", "localhost"):
            pytest.skip("database tests only run against a local database")
        # autocommit: CREATE and DROP DATABASE cannot run inside a transaction.
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except (RuntimeError, psycopg.OperationalError) as error:
        if os.environ.get("REQUIRE_DATABASE") == "1":
            pytest.fail(f"database not available: {error}")
        else:
            pytest.skip(f"database not available: {error}")

    new_url = urlsplit(url)._replace(path=f"/{TEST_DB}").geturl()
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
        command.upgrade(migration_config(new_url), "head")
        yield new_url
        admin.execute(f"DROP DATABASE {TEST_DB} WITH (FORCE)")


@pytest.fixture
def alembic_config(test_url):
    """Alembic settings for the test database."""
    return migration_config(test_url)
