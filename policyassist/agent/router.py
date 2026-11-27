"""Decide whether a message is a policy question ("ask") or a request to do something ("act")."""

import json
from typing import Literal

from policyassist.llm import LLMClient, LLMResult

ROUTER_SYSTEM = """Classify the employee's message.
"act": they want something DONE for them now: check their own leave balance,
       book/file/request leave, or open an IT ticket.
"ask": anything else, including questions ABOUT policies ("how many days can I carry over?",
       "how do I request leave?").
Reply with JSON only: {"route": "ask"} or {"route": "act"}"""


def route(message: str, llm: LLMClient, model: str) -> tuple[Literal["ask", "act"], LLMResult]:
    """Unclear or unparseable → "ask". Answering a question is harmless;
    starting an action the user didn't want is not, so we fail toward "ask"."""
    result = llm.complete(
        [{"role": "system", "content": ROUTER_SYSTEM}, {"role": "user", "content": message}],
        model=model, json_mode=True,
    )
    try:
        value = json.loads(result.text).get("route")
    except (json.JSONDecodeError, AttributeError):
        value = None
    return ("act" if value == "act" else "ask"), result
