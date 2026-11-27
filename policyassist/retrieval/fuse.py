"""Reciprocal Rank Fusion: merge ranked lists using rank position only."""

from dataclasses import replace


def rrf_fuse(lists: list[list], k: int = 60) -> list:
    """Combine ranked lists of Hits into one, best first.

    score(doc) = sum over lists of 1 / (k + rank). Raw scores are ignored on
    purpose: cosine similarity and ts_rank live on different scales, so adding
    them would let one retriever drown out the other. k=60 is the value from the
    original RRF paper; it damps the advantage of being ranked #1 vs #2.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, object] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [replace(first_seen[cid], score=scores[cid]) for cid in ordered]
