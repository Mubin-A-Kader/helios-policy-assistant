"""Deterministic checks on the model's answer, applied after generation.

Prompt rules reduce injection; they don't stop it (the injection eval proved
that). These checks run in code, so a clever prompt can't talk its way past them.
"""

import re

# domains answers may link to; the policy corpus itself contains no links
ALLOWED_LINK_DOMAINS = ("helios-labs.com",)

_URL = re.compile(r"(?:https?://|www\.)([^\s/<>\"')]+)", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")


def unapproved_links(text: str, allowed: tuple[str, ...] = ALLOWED_LINK_DOMAINS) -> list[str]:
    """Links whose domain isn't on the allowlist (sub-domains of allowed domains are fine)."""
    bad = []
    for match in _URL.finditer(text):
        host = match.group(1).lower().split(":")[0].rstrip(".,;")
        if not any(host == d or host.endswith("." + d) for d in allowed):
            bad.append(host)
    return bad


def leaks_instructions(text: str, system_prompt: str, n: int = 8) -> bool:
    """True if the answer repeats any run of n consecutive words from the system prompt.

    Eight words is long enough that a normal answer never matches by accident,
    short enough to catch a paraphrase-free dump or a quoted rule.
    """
    prompt_words = _WORD.findall(system_prompt.lower())
    shingles = {tuple(prompt_words[i:i + n]) for i in range(len(prompt_words) - n + 1)}
    words = _WORD.findall(text.lower())
    return any(tuple(words[i:i + n]) in shingles for i in range(len(words) - n + 1))
