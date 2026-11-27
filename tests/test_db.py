import pytest

from policyassist.db import connect, init_db

pytestmark = pytest.mark.integration


def test_init_db_creates_tables():
    conn = connect()
    init_db(conn)
    init_db(conn)  # idempotent
    rows = conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    ).fetchall()
    names = {r[0] for r in rows}
    assert {"chunks", "pending_actions", "leave_requests", "tickets", "response_cache"} <= names
