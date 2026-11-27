"""LLM-as-judge for faithfulness and correctness, plus calibration against human labels.

Calibrate: uv run python -m evals.judge --calibrate
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from policyassist.llm import LLMClient

LABELS_PATH = Path(__file__).with_name("judge_labels.jsonl")

JUDGE_SYSTEM = """You grade answers from a company policy assistant. Be strict.

faithful = 1 only if EVERY factual claim in the answer is directly supported by
the CONTEXT. Any number, deadline, condition or extra benefit not stated in the
context, or anything contradicting it, makes faithful = 0. Ignore style.

correct = 1 if the answer agrees with the REFERENCE on the key facts (numbers,
limits, yes/no) and does not contradict it. Extra correct detail is fine.

Reply with JSON only: {"faithful": 0 or 1, "correct": 0 or 1, "reason": "<one sentence>"}"""

JUDGE_USER = """QUESTION: {question}

REFERENCE: {reference}

CONTEXT:
{context}

ANSWER: {answer}"""


@dataclass
class JudgeResult:
    faithful: int
    correct: int
    reason: str
    error: bool = False
    cost_usd: float = 0.0


def judge_answer(question: str, reference: str, context: str, answer: str, llm: LLMClient, model: str) -> JudgeResult:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_USER.format(
            question=question, reference=reference or "(none)", context=context, answer=answer)},
    ]
    result = llm.complete(messages, model=model, json_mode=True)
    try:
        data = json.loads(result.text)
        return JudgeResult(int(data["faithful"]), int(data["correct"]), str(data.get("reason", "")),
                           cost_usd=result.cost_usd)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # unparseable grade counts as a fail and is flagged, never silently as a pass
        return JudgeResult(0, 0, f"unparseable judge reply: {result.text[:100]}", error=True,
                           cost_usd=result.cost_usd)


def calibrate(labels_path: Path, llm: LLMClient, model: str, workers: int = 8) -> dict:
    """Agreement between the judge's faithfulness score and human labels."""
    rows = [json.loads(line) for line in Path(labels_path).read_text().splitlines() if line.strip()]

    def grade(r):
        return judge_answer(r["question"], "", r["context"], r["answer"], llm, model).faithful

    with ThreadPoolExecutor(max_workers=workers) as pool:
        preds = list(pool.map(grade, rows))
    human = [r["human"] for r in rows]
    disagreements = [
        {"answer": r["answer"], "human": h, "judge": p, "note": r.get("note", "")}
        for r, h, p in zip(rows, human, preds) if h != p
    ]
    return {
        "n": len(rows),
        "agreement": sum(h == p for h, p in zip(human, preds)) / len(rows),
        "false_pass": sum(h == 0 and p == 1 for h, p in zip(human, preds)),  # judge missed an error
        "false_fail": sum(h == 1 and p == 0 for h, p in zip(human, preds)),
        "disagreements": disagreements,
    }


def main() -> None:
    from policyassist.config import get_settings
    from policyassist.llm import LiteLLMClient

    p = argparse.ArgumentParser()
    p.add_argument("--calibrate", action="store_true", required=True)
    p.add_argument("--out", default="evals/results/judge_calibration.json")
    args = p.parse_args()
    model = get_settings().judge_model
    report = calibrate(LABELS_PATH, LiteLLMClient(), model)
    report["judge_model"] = model
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"judge={model} agreement={report['agreement']:.2f} "
          f"false_pass={report['false_pass']} false_fail={report['false_fail']} (n={report['n']})")
    for d in report["disagreements"]:
        print(f"  human={d['human']} judge={d['judge']} [{d['note']}] {d['answer']}")


if __name__ == "__main__":
    main()
