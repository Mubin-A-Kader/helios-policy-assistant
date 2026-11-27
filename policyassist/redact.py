"""Strip obvious personal data before anything is written to logs or traces.

Pattern-based, so it catches formats (emails, phone and card numbers), not
meaning (names, health details). Good enough for traces; not a DLP system.
"""

import re

# order matters: longer / more specific number patterns first so a card number
# isn't half-eaten by the phone pattern
_PATTERNS = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("[SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]
_CARD = re.compile(r"\b(?:\d[ .-]?){12,18}\d\b")  # 13–19 digits, space/dot/hyphen separated
_PHONE = re.compile(r"(?<![\w-])\+?\d[\d\s().-]{7,}\d\b")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _card(match: re.Match) -> str:
    s = match.group(0)
    return s if _ISO_DATE.search(s) else "[CARD]"  # "2027-01-11-2027-01-13" is a date range


def _phone(match: re.Match) -> str:
    """Phone-shaped runs with 9–15 digits. Dates like 2027-01-11 (8 digits) and
    ranges of dates are left alone: leave requests are full of them."""
    s = match.group(0)
    digits = sum(c.isdigit() for c in s)
    if not 9 <= digits <= 15 or _ISO_DATE.search(s):
        return s
    return "[PHONE]"


def redact(text: str | None) -> str | None:
    if not text:
        return text
    for label, pattern in _PATTERNS:
        text = pattern.sub(label, text)
    text = _CARD.sub(_card, text)
    return _PHONE.sub(_phone, text)
