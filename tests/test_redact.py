import pytest

from policyassist.redact import redact


def test_redacts_email_phone_card():
    text = "Mail jane.doe+hr@helios-labs.com or call +1 (415) 555-0134, card 4111 1111 1111 1111"
    out = redact(text)
    assert "jane.doe" not in out and "555-0134" not in out and "4111" not in out
    assert out.count("[EMAIL]") == 1 and out.count("[PHONE]") == 1 and out.count("[CARD]") == 1


def test_redacts_ssn():
    assert redact("my SSN is 123-45-6789") == "my SSN is [SSN]"


@pytest.mark.parametrize("text", [
    "Can I carry over 5 days until 31 March?",
    "Hotel limit is 200 USD, approval above 2,000 USD",
    "Leave from 2027-01-11 to 2027-01-13",
    "Leave 2027-01-11 - 2027-01-13",
])
def test_keeps_policy_numbers_and_dates(text):
    assert redact(text) == text


def test_handles_empty():
    assert redact("") == "" and redact(None) is None


@pytest.mark.parametrize("text", ["card 4111.1111.1111.1111", "card 4111111111111111111", "card 4111-1111-1111-1111"])
def test_redacts_card_variants(text):
    assert redact(text) == "card [CARD]"


def test_keeps_compact_date_range():
    assert redact("2027-01-11-2027-01-13") == "2027-01-11-2027-01-13"
