"""Decide whether a message is a policy question ("ask") or a request to do something ("act")."""

import json
from typing import Literal

from policyassist.llm import LLMClient, LLMResult

ROUTER_SYSTEM = """Classify the employee's message.
"act": they want something DONE for them now, or want THEIR OWN personal data:
       their own leave balance or days remaining, booking/filing/requesting leave,
       or opening an IT ticket.
       Examples: "how much leave do I have left?", "what's my balance?",
       "how many days off do i have", "book me leave 1-3 March", "open a ticket, my laptop is broken".
"ask": questions ABOUT policies or rules that apply to everyone.
       Examples: "how many days can I carry over?", "how do I request leave?",
       "how much notice do I need?", "what is the L5 salary midpoint?".
If unsure, choose "ask".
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
