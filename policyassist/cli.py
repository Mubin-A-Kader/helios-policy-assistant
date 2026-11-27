"""Ask a question from the terminal.

Usage: uv run python -m policyassist.cli --user alice "How many days of annual leave do I get?"
"""

import argparse
import sys

from policyassist.config import get_settings
from policyassist.db import connect
from policyassist.generation.answer import generate_answer
from policyassist.ingest.embed import Embedder
from policyassist.llm import LiteLLMClient
from policyassist.retrieval.rerank import Reranker
from policyassist.retrieval.search import retrieve
from policyassist.users import get_user


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--user", default="alice")
    args = p.parse_args(argv)

    user = get_user(args.user)
    if user is None:
        print(f"Unknown user: {args.user}", file=sys.stderr)
        return 2

    settings = get_settings()
    hits = retrieve(connect(), args.question, user.groups, Embedder(), Reranker(), mode="hybrid", top_n=5)
    ans = generate_answer(args.question, hits, LiteLLMClient(), model=settings.llm_model)

    print(ans.answer)
    for c in ans.citations:
        print(f"  [{c.doc_title} > {c.section}]")
    if ans.usage:
        u = ans.usage
        print(f"\n({ans.model}, {ans.prompt_version}, {u.input_tokens}+{u.output_tokens} tokens, "
              f"${u.cost_usd:.5f}, {u.latency_ms:.0f} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
