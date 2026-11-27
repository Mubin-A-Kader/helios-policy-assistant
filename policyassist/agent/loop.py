"""Tool-calling agent loop with a hard step limit and confirmation for writes."""

import json
from dataclasses import dataclass, field
from datetime import date

import psycopg

from policyassist.agent.tools import (
    READ_TOOLS, TOOL_SCHEMAS, WRITE_TOOLS, PendingAction, ToolError, propose_write, run_read_tool,
)
from policyassist.llm import LLMClient, LLMResult

GAVE_UP = "I couldn't complete that request."

AGENT_SYSTEM = """You help Helios Labs employees with HR and IT tasks using the tools provided.
Today is {today}. Resolve relative dates ("next Monday") to YYYY-MM-DD.
Only call a tool when the user clearly asked for it. If details are missing
(e.g. dates), ask the user instead of guessing. You can only act for the
current user. When you have all the details, call the tool straight away: do NOT
ask "shall I proceed?" yourself. The system shows the user a confirmation step
before any write action runs. Never state HR policy rules (approvals, unpaid
leave, notice periods) from memory; for policy questions, tell the user to ask
the policy assistant."""


@dataclass
class AgentResult:
    message: str
    pending_action: PendingAction | None = None
    steps: int = 0
    usage: list[LLMResult] = field(default_factory=list)


def _assistant_turn(result: LLMResult) -> dict:
    """Echo the model's tool calls back in OpenAI format so tool results can reference them."""
    return {
        "role": "assistant",
        "content": result.text or None,
        "tool_calls": [
            {"id": tc["id"], "type": "function",
             "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
            for tc in result.tool_calls
        ],
    }


def run_agent(
    conn: psycopg.Connection,
    user_id: str,
    message: str,
    llm: LLMClient,
    model: str,
    max_steps: int = 4,
    today: date | None = None,
) -> AgentResult:
    messages = [
        {"role": "system", "content": AGENT_SYSTEM.format(today=(today or date.today()).isoformat())},
        {"role": "user", "content": message},
    ]
    usage: list[LLMResult] = []

    for step in range(1, max_steps + 1):
        result = llm.complete(messages, model=model, tools=TOOL_SCHEMAS)
        usage.append(result)
        if not result.tool_calls:
            return AgentResult(result.text or GAVE_UP, steps=step, usage=usage)

        # a write stops the loop: propose it and hand control back to the human
        write = next((tc for tc in result.tool_calls if tc["name"] in WRITE_TOOLS), None)
        if write is not None:
            try:
                pending = propose_write(conn, user_id, write["name"], write["arguments"])
            except ToolError as exc:
                return AgentResult(f"I can't do that: {exc}", steps=step, usage=usage)
            return AgentResult(pending.summary, pending_action=pending, steps=step, usage=usage)

        messages.append(_assistant_turn(result))
        for tc in result.tool_calls:
            try:
                if tc["name"] not in READ_TOOLS:
                    raise ToolError(f"Unknown tool: {tc['name']}")
                output = run_read_tool(conn, user_id, tc["name"], tc["arguments"])
            except ToolError as exc:
                output = {"error": str(exc)}
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(output)})

    return AgentResult(GAVE_UP, steps=max_steps, usage=usage)
