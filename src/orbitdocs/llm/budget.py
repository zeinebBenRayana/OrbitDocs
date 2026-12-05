"""A persistent spending guard rail.

Every real (non-cached) API call is appended to a ledger file. Before each call the cumulative
total across *all* past runs is compared with the configured caps, so a runaway loop or an
accidental full evaluation cannot silently burn through the API key's credit.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from orbitdocs.llm.base import LLMClient, LLMRequest, LLMResponse
from orbitdocs.llm.pricing import ModelPrice


class BudgetExceededError(RuntimeError):
    """Raised before a call that would start beyond the configured cap."""


@dataclass(frozen=True, slots=True)
class LedgerTotals:
    calls: int
    tokens: int
    usd: float


class UsageLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def totals(self) -> LedgerTotals:
        calls = tokens = 0
        usd = 0.0
        if self.path.exists():
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    calls += 1
                    tokens += int(row["prompt_tokens"]) + int(row["completion_tokens"])
                    usd += float(row.get("usd") or 0.0)
        return LedgerTotals(calls, tokens, usd)

    def record(
        self, model: str, prompt: int, completion: int, cached: int, usd: float | None
    ) -> None:
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": model,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "usd": usd,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")


class BudgetedLLM:
    """Wraps a client; refuses to call once the cumulative cap has been reached."""

    def __init__(
        self,
        inner: LLMClient,
        ledger: UsageLedger,
        max_usd: float,
        max_tokens: int,
        price: ModelPrice | None,
    ) -> None:
        self.inner = inner
        self.model = inner.model
        self.ledger = ledger
        self.max_usd = max_usd
        self.max_tokens = max_tokens
        self.price = price

    def complete(self, request: LLMRequest) -> LLMResponse:
        totals = self.ledger.totals()
        if totals.tokens >= self.max_tokens:
            raise BudgetExceededError(
                f"Token budget reached ({totals.tokens:,} >= {self.max_tokens:,}). "
                "Raise ORBITDOCS_BUDGET_MAX_TOKENS to continue."
            )
        if self.price is not None and totals.usd >= self.max_usd:
            raise BudgetExceededError(
                f"Spending cap reached (${totals.usd:.4f} >= ${self.max_usd:.2f}). "
                "Raise ORBITDOCS_BUDGET_MAX_USD to continue."
            )
        response = self.inner.complete(request)
        usd = self.price.cost(response.usage) if self.price is not None else None
        self.ledger.record(
            response.model,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response.usage.cached_tokens,
            usd,
        )
        return response
