"""Single entry point for every LLM call, so tests can swap in FakeLLM."""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class LLMResult:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model: str = ""


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict],
        model: str,
        json_mode: bool = False,
        tools: list[dict] | None = None,
    ) -> LLMResult: ...


def _parse_args(raw: str | None) -> dict:
    """Tool arguments are model output: malformed JSON or a non-object becomes {}
    and the tool's own validation then rejects it with a readable error."""
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class LiteLLMClient:
    """Real client. Works with any provider LiteLLM supports."""

    def __init__(self):
        # use the price table bundled with the package instead of fetching it on import
        # (the fetch can hang for seconds; pin litellm and refresh prices by upgrading)
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm  # noqa: F401  heavy import: pay it at startup, not on the first request

    def complete(self, messages, model, json_mode=False, tools=None) -> LLMResult:
        import litellm

        kwargs: dict = {"model": model, "messages": messages, "temperature": 0}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = tools

        start = time.perf_counter()
        resp = litellm.completion(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        msg = resp.choices[0].message
        tool_calls = [
            {"id": tc.id, "name": tc.function.name, "arguments": _parse_args(tc.function.arguments)}
            for tc in (msg.tool_calls or [])
        ]
        try:
            cost = float(litellm.completion_cost(completion_response=resp))
        except Exception:
            cost = 0.0  # unknown model pricing; never fail a request over cost accounting

        return LLMResult(
            text=msg.content or "",
            tool_calls=tool_calls,
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            model=model,
        )


class FakeLLM:
    """Test double: returns queued responses in order and records every call."""

    def __init__(self, responses: list[LLMResult | str]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, model, json_mode=False, tools=None) -> LLMResult:
        self.calls.append({"messages": messages, "model": model, "json_mode": json_mode, "tools": tools})
        if not self._responses:
            raise AssertionError("FakeLLM ran out of queued responses")
        r = self._responses.pop(0)
        return r if isinstance(r, LLMResult) else LLMResult(text=r, model=model)
