"""Text embeddings: a real local model and a deterministic fake for tests."""

import hashlib
import re
from functools import cached_property

import numpy as np

DIM = 384
# bge models retrieve better when queries (not documents) carry this instruction
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str | None = None):
        from policyassist.config import get_settings

        self.model_name = model_name or get_settings().embed_model

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer  # heavy import; load lazily

        return SentenceTransformer(self.model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self.embed([prefix + text])[0]


class FakeEmbedder:
    """Hashed bag-of-words vectors: same words -> similar vectors, no model download."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        v = np.zeros(DIM)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm else v).tolist()
