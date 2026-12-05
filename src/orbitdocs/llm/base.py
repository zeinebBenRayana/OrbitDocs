"""The LLM interface used by generation and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from orbitdocs.types import TokenUsage


@dataclass(frozen=True, slots=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    usage: TokenUsage
    model: str
    cached: bool = False
    latency_s: float = 0.0


@dataclass(frozen=True, slots=True)
class LLMRequest:
    messages: tuple[Message, ...]
    max_output_tokens: int = 600
    temperature: float | None = None
    json_mode: bool = False


class LLMError(RuntimeError):
    """A provider call failed in a way the caller may want to report cleanly."""


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Run one chat completion."""
