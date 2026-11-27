"""The question-answering path shared by the API, CLI and eval suite."""

from dataclasses import dataclass
from typing import Literal

import psycopg

from policyassist.generation.answer import Answer, generate_answer
from policyassist.llm import LLMClient
from policyassist.retrieval.search import Hit, retrieve


@dataclass
class RAGResult:
    answer: Answer
    hits: list[Hit]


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
) -> RAGResult:
    hits = retrieve(conn, question, groups, embedder, reranker, mode=mode, top_n=top_n)
    return RAGResult(answer=generate_answer(question, hits, llm, model=model), hits=hits)
