"""OpenAI chat-completions client."""

from __future__ import annotations

import time
from typing import Any

from orbitdocs.llm.base import LLMError, LLMRequest, LLMResponse
from orbitdocs.types import TokenUsage


class OpenAIClient:
    """Thin wrapper over ``openai.OpenAI().chat.completions``.

    ``extra_params`` passes provider-specific options straight through (for example
    ``{"reasoning_effort": "minimal"}`` for reasoning models), so new model families need a
    configuration change rather than a code change.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
        extra_params: dict[str, Any] | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        if not model:
            raise LLMError(
                "No LLM model configured. Set ORBITDOCS_LLM_MODEL "
                "(run `orbitdocs models` to see what your key can use)."
            )
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set. Put it in .env or your environment.")
        from openai import OpenAI

        self.model = model
        self._extra = dict(extra_params or {})
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=3)

    def complete(self, request: LLMRequest) -> LLMResponse:
        from openai import APIError

        params: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_completion_tokens": request.max_output_tokens,
            **self._extra,
        }
        if request.temperature is not None:
            params["temperature"] = request.temperature
        if request.json_mode:
            params["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**params)
        except APIError as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc
        latency = time.perf_counter() - t0
        choice = response.choices[0]
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return LLMResponse(
            text=(choice.message.content or "").strip(),
            usage=TokenUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cached_tokens=getattr(details, "cached_tokens", 0) or 0,
            ),
            model=response.model or self.model,
            latency_s=latency,
        )


def list_available_models(api_key: str, base_url: str | None = None) -> list[str]:
    """Model ids the API key can use (for the ``orbitdocs models`` helper)."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    return sorted(m.id for m in client.models.list())
