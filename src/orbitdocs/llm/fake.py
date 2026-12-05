"""Deterministic LLM test double (no network, no cost)."""

from __future__ import annotations

import re
from collections.abc import Callable

from orbitdocs.llm.base import LLMRequest, LLMResponse
from orbitdocs.types import TokenUsage

Responder = Callable[[LLMRequest], str]

_PASSAGE_RE = re.compile(r"\[(C\d+)\][^\n]*\n(.*?)(?=\n\[C\d+\]|\nQuestion:|\Z)", re.S)


def extractive_responder(request: LLMRequest) -> str:
    """Answer with the first sentence of the first passage, cited. Mimics a well-behaved model."""
    user = request.messages[-1].content
    passages = _PASSAGE_RE.findall(user)
    if not passages:
        return "INSUFFICIENT_EVIDENCE"
    marker, text = passages[0]
    sentence = re.split(r"(?<=[.!?])\s+", text.strip())[0]
    return f"{sentence} [{marker}]"


class FakeLLM:
    """Returns whatever ``responder`` produces; counts calls and approximates token usage."""

    def __init__(
        self, responder: Responder = extractive_responder, model: str = "fake-llm"
    ) -> None:
        self.model = model
        self.responder = responder
        self.calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        text = self.responder(request)
        prompt_chars = sum(len(m.content) for m in request.messages)
        return LLMResponse(
            text=text,
            usage=TokenUsage(prompt_tokens=prompt_chars // 4, completion_tokens=len(text) // 4),
            model=self.model,
        )
