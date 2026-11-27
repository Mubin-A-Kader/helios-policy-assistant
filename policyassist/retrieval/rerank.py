"""Second-stage ranking: score each (query, chunk) pair together."""

from dataclasses import replace
from functools import cached_property


class Reranker:
    """Cross-encoder reranker.

    The first stage embeds query and chunk separately (fast, approximate). A
    cross-encoder reads them together, so it catches things like negation and
    which section actually answers the question. Too slow for the whole corpus,
    fine for the top ~20 candidates.
    """

    def __init__(self, model_name: str | None = None):
        from policyassist.config import get_settings

        self.model_name = model_name or get_settings().rerank_model

    @cached_property
    def _model(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.model_name)

    def rerank(self, query: str, hits: list, top_n: int = 5) -> list:
        if not hits:
            return []
        scores = self._model.predict([(query, h.text) for h in hits])
        rescored = [replace(h, score=float(s)) for h, s in zip(hits, scores, strict=True)]
        return sorted(rescored, key=lambda h: h.score, reverse=True)[:top_n]


class IdentityReranker:
    """No-op reranker: keeps first-stage order. Used for the baseline and tests."""

    def rerank(self, query: str, hits: list, top_n: int = 5) -> list:
        return hits[:top_n]
