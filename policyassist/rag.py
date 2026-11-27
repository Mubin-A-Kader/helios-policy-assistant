"""The question-answering path shared by the API, CLI and eval suite."""

from dataclasses import dataclass
from typing import Literal

import psycopg

from policyassist.cache import cache_key, choose_model, corpus_version, get_cached, put_cached
from policyassist.generation.answer import DEFAULT_PROMPT, Answer, generate_answer
from policyassist.llm import LLMClient
from policyassist.retrieval.search import Hit, retrieve


@dataclass
class RAGResult:
    answer: Answer
    hits: list[Hit]
    cached: bool = False


def answer_question(
    conn: psycopg.Connection,
    question: str,
    groups: list[str],
    embedder,
    reranker,
    llm: LLMClient,
    model: str,
    mode: Literal["vector", "hybrid"] = "hybrid",
    top_n: int = 5,
    small_model: str | None = None,
    route_threshold: float = 4.0,
    use_cache: bool = False,
) -> RAGResult:
    """Retrieve, then answer.

    Optional optimisations (both off by default so baselines stay honest):
      use_cache   -> exact-match cache keyed on question + groups + prompt + corpus
      small_model -> route confident single-policy questions to a cheaper model
    """
    key = None
    if use_cache:
        key = cache_key(question, groups, DEFAULT_PROMPT, corpus_version(conn))
        if (hit := get_cached(conn, key)) is not None:
            return RAGResult(answer=hit[0], hits=hit[1], cached=True)

    hits = retrieve(conn, question, groups, embedder, reranker, mode=mode, top_n=top_n)
    if small_model:
        model = choose_model(hits, large=model, small=small_model, threshold=route_threshold)
    answer = generate_answer(question, hits, llm, model=model)

    if key is not None:
        put_cached(conn, key, answer, hits)
    return RAGResult(answer=answer, hits=hits)
