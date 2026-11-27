import os

os.environ.setdefault("APP_ENV", "dev")  # tests use the demo header sign-in

import psycopg
import pytest

from policyassist.config import get_settings
from policyassist.db import connect, init_db

TEST_DB = "helios_test"
TABLES = "documents, chunks, leave_balances, leave_requests, tickets, pending_actions, response_cache"


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """Separate database so tests never touch data ingested for the app."""
    base = get_settings().database_url
    admin = psycopg.connect(base, autocommit=True)
    exists = admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)).fetchone()
    if not exists:
        admin.execute(f"CREATE DATABASE {TEST_DB}")
    admin.close()
    return base.rsplit("/", 1)[0] + f"/{TEST_DB}"


@pytest.fixture
def db(test_db_url):
    conn = connect(test_db_url)
    init_db(conn)
    conn.execute(f"TRUNCATE {TABLES} RESTART IDENTITY CASCADE")
    yield conn
    conn.close()
