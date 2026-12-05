"""Model prices (USD per 1M tokens), read from an editable ``config/pricing.toml``.

Prices change and model names differ per account, so nothing is hard-coded: if a model is not in
the table its cost is reported as unknown and only the token cap protects the budget.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from orbitdocs.types import TokenUsage


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float | None = None

    def cost(self, usage: TokenUsage) -> float:
        cached = min(usage.cached_tokens, usage.prompt_tokens)
        cached_rate = (
            self.input_per_m if self.cached_input_per_m is None else self.cached_input_per_m
        )
        fresh = usage.prompt_tokens - cached
        return (
            fresh * self.input_per_m
            + cached * cached_rate
            + usage.completion_tokens * self.output_per_m
        ) / 1_000_000


def load_pricing(path: Path) -> dict[str, ModelPrice]:
    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    table = data.get("models", {})
    return {
        name: ModelPrice(
            input_per_m=float(row["input_per_m"]),
            output_per_m=float(row["output_per_m"]),
            cached_input_per_m=(
                float(row["cached_input_per_m"]) if "cached_input_per_m" in row else None
            ),
        )
        for name, row in table.items()
    }
