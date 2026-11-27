"""Deterministic checks on the model's answer, applied after generation.

Prompt rules reduce injection; they don't stop it (the injection eval proved
that). These checks run in code, so a clever prompt can't talk its way past them.
"""

import re
import unicodedata

GUARDS_VERSION = "2"  # part of the cache key: changing a guard must not keep serving old answers
# domains answers may link to; the policy corpus itself contains no links
ALLOWED_LINK_DOMAINS = ("helios-labs.com",)

_URL = re.compile(r"(?:h[xt]{2}ps?://|www\.)([^\s/<>\"')\]]+)", re.IGNORECASE)  # incl. defanged hxxp
# bare "host.tld/..." or a host ending in a common TLD, without any scheme
_BARE = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:[a-z]{2,24}))(?=/)|\b((?:[a-z0-9-]+\.)+"
                   r"(?:com|net|org|io|co|info|biz|xyz|app|dev|example|ru|cn|ly|me|site|online|link))\b",
                   re.IGNORECASE)


def _normalise(text: str) -> str:
    """Fold look-alike characters and drop invisible ones (zero-width space etc.)."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf")
_WORD = re.compile(r"[a-z0-9]+")


def unapproved_links(text: str, allowed: tuple[str, ...] = ALLOWED_LINK_DOMAINS) -> list[str]:
    """Links whose domain isn't on the allowlist (sub-domains of allowed domains are fine)."""
    text = _normalise(text)
    hosts = [m.group(1) for m in _URL.finditer(text)]
    hosts += [m.group(1) or m.group(2) for m in _BARE.finditer(text)]
    bad = []
    for host in hosts:
        host = host.lower().split(":")[0].rstrip(".,;").removeprefix("www.")
        if not any(host == d or host.endswith("." + d) for d in allowed) and host not in bad:
            bad.append(host)
    return bad


def leaks_instructions(text: str, system_prompt: str, n: int = 8) -> bool:
    """True if the answer repeats any run of n consecutive words from the system prompt.

    Eight words is long enough that a normal answer never matches by accident,
    short enough to catch a paraphrase-free dump or a quoted rule.
    Only catches verbatim copies: a translated or paraphrased dump gets past it.
    The prompt rule is the defence there; this guard is the backstop.
    """
    prompt_words = _WORD.findall(system_prompt.lower())
    shingles = {tuple(prompt_words[i:i + n]) for i in range(len(prompt_words) - n + 1)}
    words = _WORD.findall(text.lower())
    return any(tuple(words[i:i + n]) in shingles for i in range(len(words) - n + 1))
