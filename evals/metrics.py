"""Small, dependency-free metric helpers."""


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float | None:
    """Fraction of expected documents that appear in the top-k retrieved chunks.

    Measured at document level: a question is answered from a policy, and any
    chunk of the right policy in the top k gives the model a chance to answer.
    Returns None when nothing is expected (abstain cases), so they're excluded.
    """
    if not expected_doc_ids:
        return None
    top = set(retrieved_doc_ids[:k])
    return sum(d in top for d in expected_doc_ids) / len(expected_doc_ids)


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float | None:
    """1/rank of the first relevant item (1.0 = ranked first). Averaged, this is MRR.

    Recall@5 only asks "is it in the top 5?". MRR also rewards putting it at #1,
    which matters because models lean on the first sources they read.
    """
    if not expected:
        return None
    wanted = set(expected)
    for rank, item in enumerate(retrieved, start=1):
        if item in wanted:
            return 1.0 / rank
    return 0.0


def abstain_accuracy(predicted: list[bool], expected: list[bool]) -> float:
    if not expected:
        return 0.0
    return sum(p == e for p, e in zip(predicted, expected, strict=True)) / len(expected)


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (same as numpy's default)."""
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * pct / 100
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
