"""Generate a cited answer from retrieved chunks, verifying the model's output."""

import html
import json
import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from policyassist.generation.guards import leaks_instructions, unapproved_links
from policyassist.llm import LLMClient, LLMResult
from policyassist.retrieval.search import Hit

PROMPTS_DIR = Path(__file__).with_name("prompts")
DEFAULT_PROMPT = "answer_v2"
NOT_FOUND = "I couldn't find this in the policies."
BLOCKED = "I can't share that answer because it failed a safety check. Please contact the People Team."
# any opening or closing source tag, whatever the case or spacing: <source, </SOURCE >, < / Source
_SOURCE_TAG = re.compile(r"<\s*(/?)\s*source", re.IGNORECASE)


class Citation(BaseModel):
    chunk_id: str
    doc_title: str
    section: str


class Answer(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    answer: str
    citations: list[Citation]
    abstain: bool
    prompt_version: str
    model: str
    usage: LLMResult | None = Field(default=None, exclude=True)


class _ModelReply(BaseModel):
    """Shape we require from the LLM. Anything else is treated as a failure."""

    answer: str
    citations: list[str] = []
    abstain: bool = False


@lru_cache
def load_prompt(name: str = DEFAULT_PROMPT) -> dict:
    return yaml.safe_load((PROMPTS_DIR / f"{name}.yaml").read_text())


def _format_sources(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        # neutralise tag break-out: chunk text must not be able to end the source block early
        body = _SOURCE_TAG.sub(lambda m: f"&lt;{m.group(1)}source", h.text)
        title, section = html.escape(h.doc_title), html.escape(h.section)  # headings come from parsed files
        blocks.append(f'<source id="S{i}" title="{title}" section="{section}">\n{body}\n</source>')
    return "\n\n".join(blocks)


def _abstain(prompt_version: str, model: str, usage: LLMResult | None = None, text: str = NOT_FOUND) -> Answer:
    return Answer(answer=text, citations=[], abstain=True,
                  prompt_version=prompt_version, model=model, usage=usage)


def generate_answer(
    question: str,
    hits: list[Hit],
    llm: LLMClient,
    model: str,
    prompt_name: str = DEFAULT_PROMPT,
) -> Answer:
    prompt = load_prompt(prompt_name)
    version = prompt["version"]
    if not hits:
        return _abstain(version, model)  # nothing the user may see matched; don't pay for an LLM call

    messages = [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user_template"].format(
            sources=_format_sources(hits), question=question)},
    ]
    result = llm.complete(messages, model=model, json_mode=True)

    try:
        reply = _ModelReply.model_validate(json.loads(result.text))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return _abstain(version, model, result)

    if reply.abstain:
        return _abstain(version, model, result)

    # keep only citations that point at sources we actually showed, in order, once each
    by_label = {f"S{i}": h for i, h in enumerate(hits, start=1)}
    cited = [by_label[c] for c in dict.fromkeys(reply.citations) if c in by_label]
    if not cited:
        return _abstain(version, model, result)  # an uncited answer is an unverifiable answer

    # output guards run in code: a poisoned source can't argue its way past them
    if unapproved_links(reply.answer) or leaks_instructions(reply.answer, prompt["system"]):
        return _abstain(version, model, result, text=BLOCKED)

    return Answer(
        answer=reply.answer.strip(),
        citations=[Citation(chunk_id=h.chunk_id, doc_title=h.doc_title, section=h.section) for h in cited],
        abstain=False,
        prompt_version=version,
        model=model,
        usage=result,
    )
