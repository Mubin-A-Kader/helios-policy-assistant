from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from policyassist.config import get_settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect(url: str | None = None) -> psycopg.Connection:
    """Open a connection with the pgvector type registered."""
    conn = psycopg.connect(url or get_settings().database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    # With a WHERE filter, a plain HNSW scan fetches ~40 nearest rows and THEN filters,
    # so a restricted-heavy neighbourhood can return fewer than k results. Iterative
    # scan (pgvector >= 0.8) keeps searching until LIMIT is satisfied.
    conn.execute("SET hnsw.iterative_scan = relaxed_order")
    return conn


def init_db(conn: psycopg.Connection) -> None:
    """Create tables and indexes. Safe to run repeatedly."""
    conn.execute(SCHEMA_PATH.read_text())
