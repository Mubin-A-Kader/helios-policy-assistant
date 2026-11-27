"""Fail CI when eval scores drop below thresholds.

Usage: uv run python -m evals.gate evals/results/hybrid.json --min-recall 0.8
"""

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--min-recall", type=float, default=0.80)
    p.add_argument("--min-section-recall", type=float, default=0.85)
    p.add_argument("--min-faithfulness", type=float, default=0.85)
    p.add_argument("--min-abstain", type=float, default=0.85)
    args = p.parse_args(argv)

    summary = json.load(open(args.results))["summary"]
    checks = [
        ("recall_at_5", args.min_recall),
        ("section_recall_at_5", args.min_section_recall),  # doc recall saturates; this one can fail
        ("faithfulness", args.min_faithfulness),
        ("abstain_accuracy", args.min_abstain),
    ]
    failed = False
    for metric, minimum in checks:
        value = summary[metric]
        ok = value >= minimum
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {metric:<19} {value:.3f}  (min {minimum:.2f})")
    # permission leaks are a hard zero, not a threshold
    leaks = summary.get("acl_violations")
    if leaks is None or leaks > 0:
        failed = True
        print(f"FAIL  acl_violations      {leaks}  (must be 0)")
    else:
        print("PASS  acl_violations      0")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
