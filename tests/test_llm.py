import pytest

from policyassist.llm import FakeLLM, LLMResult


def test_fake_llm_returns_in_order():
    fake = FakeLLM(["first", LLMResult(text="second", cost_usd=0.01)])
    a = fake.complete([{"role": "user", "content": "hi"}], model="m")
    b = fake.complete([{"role": "user", "content": "again"}], model="m")
    assert a.text == "first"
    assert b.text == "second" and b.cost_usd == 0.01
    assert len(fake.calls) == 2


def test_fake_llm_raises_when_empty():
    with pytest.raises(AssertionError):
        FakeLLM([]).complete([], model="m")
