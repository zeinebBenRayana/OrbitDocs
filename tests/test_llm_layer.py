import json

import pytest

from orbitdocs.llm.base import LLMRequest, Message
from orbitdocs.llm.budget import BudgetedLLM, BudgetExceededError, UsageLedger
from orbitdocs.llm.cache import CachedLLM, request_key
from orbitdocs.llm.fake import FakeLLM
from orbitdocs.llm.pricing import ModelPrice, load_pricing
from orbitdocs.types import TokenUsage


def request(text: str = "hello") -> LLMRequest:
    return LLMRequest(messages=(Message("user", text),))


def test_price_arithmetic_with_cached_tokens():
    price = ModelPrice(input_per_m=2.0, output_per_m=8.0, cached_input_per_m=0.5)
    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=500_000, cached_tokens=400_000)
    assert price.cost(usage) == pytest.approx(0.6 * 2.0 + 0.4 * 0.5 + 0.5 * 8.0)


def test_pricing_file_is_optional_and_parsed(tmp_path):
    assert load_pricing(tmp_path / "none.toml") == {}
    path = tmp_path / "pricing.toml"
    path.write_text('[models."m"]\ninput_per_m = 1.5\noutput_per_m = 6\n', encoding="utf-8")
    assert load_pricing(path)["m"].output_per_m == 6.0


def test_shipped_pricing_file_is_valid():
    """The file may be the empty template or hold the user's own prices; either must parse."""
    from pathlib import Path

    prices = load_pricing(Path(__file__).parents[1] / "config" / "pricing.toml")
    for name, price in prices.items():
        assert price.input_per_m > 0 and price.output_per_m > 0, f"bad price for {name}"
        assert price.cached_input_per_m is None or price.cached_input_per_m >= 0


def test_ledger_accumulates_across_instances(tmp_path):
    path = tmp_path / "usage.jsonl"
    UsageLedger(path).record("m", 100, 20, 0, 0.01)
    UsageLedger(path).record("m", 50, 10, 0, None)
    totals = UsageLedger(path).totals()
    assert (totals.calls, totals.tokens) == (2, 180) and totals.usd == pytest.approx(0.01)


def test_token_cap_stops_calls_before_they_are_made(tmp_path):
    inner = FakeLLM()
    llm = BudgetedLLM(inner, UsageLedger(tmp_path / "u.jsonl"), 10.0, max_tokens=10, price=None)
    llm.complete(request("x" * 100))  # first call is allowed and records > 10 tokens
    with pytest.raises(BudgetExceededError, match="Token budget"):
        llm.complete(request("y"))
    assert inner.calls == 1


def test_dollar_cap_applies_only_with_a_known_price(tmp_path):
    price = ModelPrice(input_per_m=1_000_000.0, output_per_m=1_000_000.0)  # $1 per token
    ledger = UsageLedger(tmp_path / "u.jsonl")
    llm = BudgetedLLM(FakeLLM(), ledger, max_usd=0.5, max_tokens=10**9, price=price)
    llm.complete(request())
    with pytest.raises(BudgetExceededError, match="Spending cap"):
        llm.complete(request())
    unpriced = BudgetedLLM(FakeLLM(), ledger, max_usd=0.5, max_tokens=10**9, price=None)
    unpriced.complete(request())  # no price: only the token cap protects


def test_cache_returns_identical_requests_for_free(tmp_path):
    inner = FakeLLM(lambda r: "answer")
    llm = CachedLLM(inner, tmp_path / "cache")
    first = llm.complete(request())
    second = llm.complete(request())
    assert (first.cached, second.cached) == (False, True)
    assert inner.calls == 1 and second.text == "answer"
    assert (llm.hits, llm.misses) == (1, 1)


def test_cache_separates_different_requests_models_and_parameters():
    base = request("a")
    assert request_key("m", base) != request_key("m", request("b"))
    assert request_key("m", base) != request_key("n", base)
    assert request_key("m", base) != request_key("m", base, {"reasoning_effort": "low"})


def test_cache_hit_does_not_touch_the_budget(tmp_path):
    ledger = UsageLedger(tmp_path / "u.jsonl")
    budgeted = BudgetedLLM(FakeLLM(), ledger, 10.0, 10**9, None)
    llm = CachedLLM(budgeted, tmp_path / "cache")
    llm.complete(request())
    llm.complete(request())
    assert ledger.totals().calls == 1


def test_corrupt_cache_entry_is_refreshed(tmp_path):
    llm = CachedLLM(FakeLLM(lambda r: "fresh"), tmp_path / "cache")
    llm.complete(request())
    entry = next((tmp_path / "cache").rglob("*.json"))
    entry.write_text("{not json", encoding="utf-8")
    assert llm.complete(request()).text == "fresh"
    assert json.loads(entry.read_text(encoding="utf-8"))["text"] == "fresh"
