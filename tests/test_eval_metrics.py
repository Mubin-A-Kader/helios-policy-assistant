import json
import subprocess
import sys

import pytest

from evals.judge import calibrate, judge_answer
from evals.metrics import abstain_accuracy, percentile, recall_at_k, reciprocal_rank
from policyassist.llm import FakeLLM


def test_recall_at_k_counts_expected_docs_in_top_k():
    assert recall_at_k(["a", "b", "c"], ["a"], k=5) == 1.0
    assert recall_at_k(["a", "b"], ["a", "z"], k=5) == 0.5
    assert recall_at_k(["x", "x", "x", "x", "x", "a"], ["a"], k=5) == 0.0  # 6th place doesn't count


def test_recall_at_k_undefined_without_expected_docs():
    assert recall_at_k(["a"], [], k=5) is None


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b"], ["b", "a"]) == 1.0  # first relevant hit counts
    assert reciprocal_rank(["a"], ["z"]) == 0.0
    assert reciprocal_rank(["a"], []) is None


def test_cases_file_is_consistent():
    from evals.run import load_cases

    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert c["should_abstain"] == (not c["expected_doc_ids"]), c["id"]
        assert all(s.split("::")[0] in c["expected_doc_ids"] for s in c["expected_sections"]), c["id"]


def test_abstain_accuracy():
    preds = [True, False, True, False]
    truth = [True, False, False, True]
    assert abstain_accuracy(preds, truth) == 0.5


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert percentile([], 95) == 0.0


def test_judge_parses_scores():
    fake = FakeLLM(['{"faithful": 1, "correct": 0, "reason": "misses deadline"}'])
    r = judge_answer("q", "ref", "ctx", "ans", fake, model="j")
    assert (r.faithful, r.correct, r.reason) == (1, 0, "misses deadline")


def test_judge_malformed_reply_scores_zero_and_is_flagged():
    r = judge_answer("q", "ref", "ctx", "ans", FakeLLM(["oops"]), model="j")
    assert (r.faithful, r.correct) == (0, 0) and r.error


def test_calibrate_reports_agreement(tmp_path):
    labels = tmp_path / "labels.jsonl"
    rows = [{"question": "q", "context": "c", "answer": "a", "human": h} for h in (1, 0, 1, 0)]
    labels.write_text("\n".join(json.dumps(r) for r in rows))
    # judge agrees on 3 of 4
    replies = [f'{{"faithful": {f}, "correct": 1, "reason": ""}}' for f in (1, 0, 1, 1)]
    report = calibrate(labels, FakeLLM(replies), model="j", workers=1)
    assert report["agreement"] == 0.75 and report["false_pass"] == 1 and report["false_fail"] == 0


def test_gate_fails_below_threshold(tmp_path):
    res = tmp_path / "r.json"
    res.write_text(json.dumps({"summary": {"recall_at_5": 0.9, "section_recall_at_5": 0.9, "faithfulness": 0.7,
                                           "abstain_accuracy": 0.95, "acl_violations": 0}}))
    cmd = [sys.executable, "-m", "evals.gate", str(res), "--min-faithfulness", "0.85"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 1 and "faithfulness" in out.stdout


def test_gate_passes_above_threshold(tmp_path):
    res = tmp_path / "r.json"
    res.write_text(json.dumps({"summary": GOOD_SUMMARY}))
    out = subprocess.run([sys.executable, "-m", "evals.gate", str(res)], capture_output=True, text=True)
    assert out.returncode == 0


GOOD_SUMMARY = {"recall_at_5": 1.0, "section_recall_at_5": 0.95, "faithfulness": 0.9,
                "abstain_accuracy": 0.95, "acl_violations": 0}


@pytest.mark.parametrize("override", [{"section_recall_at_5": 0.6}, {"acl_violations": 1}, {"acl_violations": None}])
def test_gate_fails_on_section_recall_or_any_leak(tmp_path, override):
    res = tmp_path / "r.json"
    res.write_text(json.dumps({"summary": {**GOOD_SUMMARY, **override}}))
    out = subprocess.run([sys.executable, "-m", "evals.gate", str(res)], capture_output=True, text=True)
    assert out.returncode == 1
