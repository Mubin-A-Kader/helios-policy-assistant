"""First-stage retrieval (vector + keyword) with permission filtering in SQL."""

from dataclasses import dataclass
from typing import Literal

import psycopg

from policyassist.retrieval.fuse import rrf_fuse


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    score: float


# Permissions are applied inside the query, before ranking and LIMIT. Filtering
# afterwards would let restricted chunks take top-k slots and then vanish,
# returning fewer results and hinting that hidden documents exist.
_VISIBLE = "JOIN documents d ON d.doc_id = c.doc_id WHERE d.status = 'ready' AND d.groups && %(groups)s"

_COLUMNS = "c.id, c.doc_id, c.doc_title, c.section, c.text"


def _hits(rows) -> list[Hit]:
    return [Hit(*row) for row in rows]


def vector_search(conn: psycopg.Connection, qvec: list[float], groups: list[str], k: int = 20) -> list[Hit]:
    # outer ORDER BY re-sorts because iterative HNSW scans may return rows slightly out of order
    sql = f"""
        SELECT * FROM (
            SELECT {_COLUMNS}, 1 - (c.embedding <=> %(q)s::vector) AS score
            FROM chunks c {_VISIBLE}
            ORDER BY c.embedding <=> %(q)s::vector
            LIMIT %(k)s
        ) t ORDER BY score DESC
    """
    return _hits(conn.execute(sql, {"q": qvec, "groups": groups, "k": k}).fetchall())


def keyword_search(conn: psycopg.Connection, query: str, groups: list[str], k: int = 20) -> list[Hit]:
    # plainto_tsquery ANDs every word, so "how many sick days do I get" would need
    # a chunk containing all of them. Swapping & for | matches any term and lets
    # ts_rank_cd reward chunks that match more of them.
    sql = f"""
        WITH q AS (
            SELECT to_tsquery('english', replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')) AS tsq
        )
        SELECT {_COLUMNS}, ts_rank_cd(c.tsv, q.tsq) AS score
        FROM q, chunks c {_VISIBLE} AND c.tsv @@ q.tsq
        ORDER BY score DESC
        LIMIT %(k)s
    """
    return _hits(conn.execute(sql, {"text": query, "groups": groups, "k": k}).fetchall())


def retrieve(
    conn: psycopg.Connection,
    query: str,
    groups: list[str],
    embedder,
    reranker,
    mode: Literal["vector", "hybrid"] = "hybrid",
    top_n: int = 5,
    k: int = 20,
) -> list[Hit]:
    """Get the top_n chunks the user is allowed to see.

    vector: embedding search only (baseline).
    hybrid: embedding + keyword search fused with RRF; keyword search catches
            exact terms (names, numbers, "Zurich") that embeddings blur.
    Either way the reranker makes the final cut.
    """
    candidates = vector_search(conn, embedder.embed_query(query), groups, k)
    if mode == "hybrid":
        candidates = rrf_fuse([candidates, keyword_search(conn, query, groups, k)])
    elif mode != "vector":
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return reranker.rerank(query, candidates, top_n=top_n)
