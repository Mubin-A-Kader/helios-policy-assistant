"""One JSON line per request: what ran, which model, tokens, cost, latency.

JSONL on disk stands in for a tracing backend (Langfuse, OTel). The dashboard
reads this file. Free text is redacted before it is written.
"""

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from policyassist.llm import LLMResult
from policyassist.redact import redact

_write_lock = threading.Lock()  # API handlers run in a thread pool


class Trace:
    def __init__(self, request_id: str, user_id: str, question: str):
        self.record: dict = {
            "request_id": request_id,
            "user_id": user_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": redact(question),
            "route": None,
            "spans": [],
        }

    def span(self, name: str, usage: LLMResult | None = None, **fields) -> None:
        entry = {"name": name, **fields}
        if usage is not None:
            entry.update(model=usage.model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                         cost_usd=usage.cost_usd, latency_ms=round(usage.latency_ms, 1))
        self.record["spans"].append(entry)

    def set(self, **fields) -> None:
        self.record.update(fields)


@contextmanager
def trace(path: str | Path, request_id: str, user_id: str, question: str):
    """Always writes the line, even when the request fails, so errors show up in the dashboard."""
    t = Trace(request_id, user_id, question)
    start = time.perf_counter()
    try:
        yield t
    except Exception as exc:
        t.set(error=type(exc).__name__)
        raise
    finally:
        spans = t.record["spans"]
        t.set(total_latency_ms=round((time.perf_counter() - start) * 1000, 1),
              total_cost_usd=round(sum(s.get("cost_usd", 0.0) for s in spans), 6))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock, path.open("a") as f:
            f.write(json.dumps(t.record, default=str) + "\n")


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock, path.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")
