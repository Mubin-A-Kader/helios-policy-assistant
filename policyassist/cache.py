"""Response cache and confidence-based model routing.

Both cut cost and latency. Both are also easy to get wrong in ways that leak
data or serve stale answers, so the rules below are deliberately strict.
"""

import hashlib
import json
from dataclasses import asdict

import psycopg
from psycopg.types.json import Jsonb

from policyassist.generation.answer import Answer
from policyassist.retrieval.search import Hit


def corpus_version(conn: psycopg.Connection) -> str:
    """Fingerprint of everything that can change an answer: content, permissions, status.

    Part of the cache key, so re-indexing a policy or changing who may read it
    makes every old cache entry unreachable. No manual invalidation to forget.
    """
    row = conn.execute(
        "SELECT md5(coalesce(string_agg(doc_id || ':' || coalesce(file_hash, '') || ':' "
        "|| array_to_string(groups, ',') || ':' || status, '|' ORDER BY doc_id), '')) FROM documents"
    ).fetchone()
    return row[0]


def pipeline_variant(**settings) -> str:
    """Fingerprint of everything in the pipeline that can change an answer.

    Pass the prompt itself (not just its name), the models and retrieval
    settings. Editing the prompt or switching model then misses the cache
    instead of serving answers produced by the old setup.
    """
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cache_key(question: str, groups: list[str], variant: str, corpus: str = "") -> str:
    """Same question + same permissions + same pipeline + same corpus -> same key.

    Groups are in the key so a manager's cached answer is never served to an
    employee asking the identical question.
    """
    normalized = " ".join(question.lower().split())
    payload = json.dumps([normalized, sorted(set(groups)), variant, corpus])
    return hashlib.sha256(payload.encode()).hexdigest()


def get_cached(conn: psycopg.Connection, key: str) -> tuple[Answer, list[Hit]] | None:
    row = conn.execute("SELECT response FROM response_cache WHERE key = %s", (key,)).fetchone()
    if row is None:
        return None
    data = row[0]
    return Answer(**data["answer"]), [Hit(**h) for h in data["hits"]]


def put_cached(conn: psycopg.Connection, key: str, answer: Answer, hits: list[Hit]) -> None:
    """Store only real answers. Abstentions may be caused by a transient failure
    (bad JSON from the model), and caching them would make the failure sticky."""
    if answer.abstain:
        return
    payload = {"answer": answer.model_dump(), "hits": [asdict(h) for h in hits]}
    conn.execute(
        "INSERT INTO response_cache (key, response) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET response = EXCLUDED.response, created_at = now()",
        (key, Jsonb(payload)),
    )


def choose_model(hits: list[Hit], large: str, small: str, threshold: float) -> str:
    """Send easy questions to the cheap model.

    "Easy" = the reranker is confident (top score above threshold) AND the top two
    chunks come from the same policy, so the answer likely sits in one place.
    Anything multi-document or uncertain goes to the large model. Scores are
    cross-encoder logits, so this only makes sense when the reranker ran.
    """
    if not hits or hits[0].score < threshold:
        return large
    if len(hits) > 1 and hits[1].doc_id != hits[0].doc_id:
        return large
    return small
