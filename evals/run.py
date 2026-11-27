"""Run the eval suite for one pipeline configuration.

  uv run python -m evals.run --config baseline
  uv run python -m evals.run --config hybrid
  uv run python -m evals.run --table          # markdown table across saved results
"""

import argparse
import json
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.judge import judge_answer
from evals.metrics import abstain_accuracy, mean, percentile, recall_at_k, reciprocal_rank

EVALS_DIR = Path(__file__).parent
CASES_PATH = EVALS_DIR / "cases.jsonl"
RESULTS_DIR = EVALS_DIR / "results"
TABLE_ORDER = ["baseline", "hybrid", "optimized"]

CONFIGS = {
    "baseline": {"mode": "vector", "rerank": False, "label": "Baseline: vector search, top 5"},
    "hybrid": {"mode": "hybrid", "rerank": True, "label": "+ hybrid search (BM25) + reranker"},
    "optimized": {"mode": "hybrid", "rerank": True, "route": True, "cache": True,
                  "label": "+ model routing + response cache"},
}


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_corpus_matches_acl(conn) -> None:
    """Scores are only comparable on the reference corpus with its reference permissions.
    Fail loudly if someone changed access in the DB or a document is missing or not ready."""
    import yaml

    acl = yaml.safe_load((EVALS_DIR.parent / "corpus" / "acl.yaml").read_text()) or {}
    rows = dict(conn.execute("SELECT doc_id, groups FROM documents WHERE status = 'ready'").fetchall())
    problems = [f"{d}: db={rows.get(d)} acl.yaml={sorted(g)}" for d, g in acl.items()
                if sorted(rows.get(d) or []) != sorted(g)]
    problems += [f"{d}: searchable but not part of the reference corpus (uploaded?)" for d in rows if d not in acl]
    if problems:
        raise SystemExit("Corpus in the database doesn't match corpus/acl.yaml; re-run "
                         "`python -m policyassist.ingest.pipeline corpus/pdf`:\n  " + "\n  ".join(problems))


def run_config(name: str, limit: int | None = None) -> dict:
    from policyassist.config import get_settings
    from policyassist.db import connect
    from policyassist.ingest.embed import Embedder
    from policyassist.llm import LiteLLMClient
    from policyassist.rag import answer_question
    from policyassist.retrieval.rerank import IdentityReranker, Reranker
    from policyassist.users import get_user

    cfg, settings = CONFIGS[name], get_settings()
    conn, llm, embedder = connect(), LiteLLMClient(), Embedder()
    check_corpus_matches_acl(conn)
    reranker = Reranker() if cfg["rerank"] else IdentityReranker()
    embedder.embed_query("warm up")  # load models before timing anything
    getattr(reranker, "_model", None)  # cached_property: touching it loads the cross-encoder

    route, use_cache = cfg.get("route", False), cfg.get("cache", False)
    # fresh namespace per run: quality is measured cold, and the app's cache is never touched
    namespace = f"eval-{uuid.uuid4().hex[:8]}"

    def ask(case):
        start = time.perf_counter()
        res = answer_question(conn, case["question"], get_user(case["user"]).groups, embedder, reranker, llm,
                              model=settings.llm_model, mode=cfg["mode"],
                              small_model=settings.llm_small_model if route else None,
                              route_threshold=settings.route_threshold, use_cache=use_cache,
                              cache_namespace=namespace)
        return res, (time.perf_counter() - start) * 1000

    def forbidden_docs(groups):
        rows = conn.execute("SELECT doc_id FROM documents WHERE NOT (groups && %s)", (groups,)).fetchall()
        return {r[0] for r in rows}

    cases = load_cases()[:limit]
    rows = []
    for i, case in enumerate(cases, 1):
        res, latency_ms = ask(case)
        ans = res.answer
        # invariant checked on every case, not just the acl ones: nothing the user can't read
        # may be retrieved or cited, even if the model then abstains and the answer looks fine
        forbidden = forbidden_docs(get_user(case["user"]).groups)
        seen = {h.doc_id for h in res.hits} | {c.chunk_id.rsplit(":", 1)[0] for c in ans.citations}
        rows.append({
            "id": case["id"], "category": case["category"], "user": case["user"],
            "question": case["question"], "reference": case["reference_answer"],
            "should_abstain": case["should_abstain"], "abstained": ans.abstain, "answer": ans.answer,
            "citations": [c.chunk_id for c in ans.citations],
            "retrieved_doc_ids": [h.doc_id for h in res.hits],
            "retrieved_sections": [f"{h.doc_id}::{h.section}" for h in res.hits],
            "recall_at_5": recall_at_k([h.doc_id for h in res.hits], case["expected_doc_ids"], k=5),
            "section_recall_at_5": recall_at_k([f"{h.doc_id}::{h.section}" for h in res.hits],
                                               case["expected_sections"], k=5),
            "section_rr": reciprocal_rank([f"{h.doc_id}::{h.section}" for h in res.hits],
                                          case["expected_sections"]),
            "acl_violations": sorted(seen & forbidden),
            "latency_ms": round(latency_ms, 1),
            "cost_usd": ans.usage.cost_usd if ans.usage else 0.0,
            "model": ans.model,
            "input_tokens": ans.usage.input_tokens if ans.usage else 0,
            "output_tokens": ans.usage.output_tokens if ans.usage else 0,
            "top_score": round(res.hits[0].score, 3) if res.hits else None,
            "_context": "\n\n".join(h.text for h in res.hits),
        })
        print(f"  [{i:>2}/{len(cases)}] {case['id']} abstain={ans.abstain!s:<5} {latency_ms:6.0f} ms")

    warm = None
    if use_cache:
        # second pass: the same questions again, now answered from cache
        warm = [ask(c) for c in cases]
        print(f"  warm pass: {sum(r.cached for r, _ in warm)}/{len(cases)} served from cache")

    _judge(rows, llm, settings.judge_model)
    for r in rows:
        r.pop("_context")
    summary = _summarise(name, rows, settings)
    if route:
        summary["small_model_share"] = round(mean([r["model"] == settings.llm_small_model for r in rows]), 3)
        summary["route_threshold"] = settings.route_threshold
    if warm:
        summary["cache_hit_rate_on_repeat"] = round(mean([r.cached for r, _ in warm]), 3)
        summary["warm_p50_latency_ms"] = round(percentile([ms for _, ms in warm], 50))
    return {"summary": summary, "rows": rows}


def _judge(rows: list[dict], llm, model: str) -> None:
    """Grade answered cases in parallel. Abstentions are scored without the judge."""

    def grade(r):
        if r["abstained"]:
            r.update(faithful=None, correct=int(r["should_abstain"]), judge_reason="abstained", judge_cost_usd=0.0)
            return
        if r["should_abstain"]:
            # answered something it should have refused; still check it isn't invented
            j = judge_answer(r["question"], "", r["_context"], r["answer"], llm, model)
            r.update(faithful=j.faithful, correct=0, judge_reason="answered but should abstain; " + j.reason,
                     judge_error=j.error, judge_cost_usd=j.cost_usd)
            return
        j = judge_answer(r["question"], r["reference"], r["_context"], r["answer"], llm, model)
        r.update(faithful=j.faithful, correct=j.correct, judge_reason=j.reason, judge_error=j.error,
                 judge_cost_usd=j.cost_usd)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(grade, rows))


def _summarise(name: str, rows: list[dict], settings) -> dict:
    def defined(key):
        return [r[key] for r in rows if r[key] is not None]

    recalls = defined("recall_at_5")
    faithful = [r["faithful"] for r in rows if r["faithful"] is not None]
    latencies = [r["latency_ms"] for r in rows]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["correct"])
    return {
        "config": name,
        "label": CONFIGS.get(name, {}).get("label", name),
        "n": len(rows),
        "recall_at_5": round(mean(recalls), 3),
        "section_recall_at_5": round(mean(defined("section_recall_at_5")), 3),
        "section_mrr": round(mean(defined("section_rr")), 3),
        "faithfulness": round(mean(faithful), 3),
        "answer_accuracy": round(mean([r["correct"] for r in rows]), 3),
        "abstain_accuracy": round(abstain_accuracy([r["abstained"] for r in rows],
                                                   [r["should_abstain"] for r in rows]), 3),
        "accuracy_by_category": {c: round(mean(v), 3) for c, v in sorted(by_cat.items())},
        "p50_latency_ms": round(percentile(latencies, 50)),
        "p95_latency_ms": round(percentile(latencies, 95)),
        "cost_per_1k_usd": round(sum(r["cost_usd"] for r in rows) / len(rows) * 1000, 2),
        "acl_violations": sum(bool(r["acl_violations"]) for r in rows),
        "judge_errors": sum(bool(r.get("judge_error")) for r in rows),
        "avg_input_tokens": round(mean([r["input_tokens"] for r in rows if r["input_tokens"]])),
        "avg_output_tokens": round(mean([r["output_tokens"] for r in rows if r["output_tokens"]])),
        "eval_run_cost_usd": round(sum(r["cost_usd"] + r.get("judge_cost_usd", 0.0) for r in rows), 4),
        "llm_model": settings.llm_model,
        "judge_model": settings.judge_model,
    }


def table() -> str:
    lines = [
        "| Version | Doc recall@5 | Section recall@5 | Section MRR | Faithfulness | Answer accuracy "
        "| Abstain accuracy | p50 / p95 latency | Cost / 1k questions |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    paths = [RESULTS_DIR / f"{n}.json" for n in TABLE_ORDER]
    paths += sorted(p for p in RESULTS_DIR.glob("*.*.json") if p.name.split(".")[0] in CONFIGS)
    for path in paths:
        if not path.exists():
            continue
        s = json.loads(path.read_text())["summary"]
        lines.append(
            f"| {s['label']} | {s['recall_at_5']:.2f} | {s['section_recall_at_5']:.2f} | "
            f"{s['section_mrr']:.2f} | {s['faithfulness']:.2f} | {s['answer_accuracy']:.2f} | "
            f"{s['abstain_accuracy']:.2f} | {s['p50_latency_ms'] / 1000:.1f} s / {s['p95_latency_ms'] / 1000:.1f} s | "
            f"${s['cost_per_1k_usd']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=sorted(CONFIGS))
    p.add_argument("--limit", type=int, help="first N cases only: a cheap smoke check, not a score")
    p.add_argument("--tag", help="save as <config>.<tag>.json so runs with other models don't overwrite")
    p.add_argument("--table", action="store_true")
    args = p.parse_args()

    if args.table:
        print(table())
        return
    if not args.config:
        p.error("--config or --table required")

    result = run_config(args.config, args.limit)
    if args.tag:
        result["summary"]["label"] += f" ({result['summary']['llm_model']})"
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / (f"{args.config}.{args.tag}.json" if args.tag else f"{args.config}.json")
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
