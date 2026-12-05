"""A content-addressed on-disk cache for LLM responses.

Identical requests (same model, messages and parameters) are answered from disk at zero cost, so
re-running an evaluation, iterating on the UI, or retrying after a crash never pays twice.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from orbitdocs.llm.base import LLMClient, LLMRequest, LLMResponse
from orbitdocs.types import TokenUsage


def request_key(model: str, request: LLMRequest, extra: dict[str, object] | None = None) -> str:
    payload = {
        "model": model,
        "messages": [[m.role, m.content] for m in request.messages],
        "max_output_tokens": request.max_output_tokens,
        "temperature": request.temperature,
        "json_mode": request.json_mode,
        "extra": extra or {},
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class CachedLLM:
    def __init__(
        self, inner: LLMClient, directory: Path, extra_key: dict[str, object] | None = None
    ) -> None:
        self.inner = inner
        self.model = inner.model
        self.directory = directory
        self._extra = extra_key or {}
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def complete(self, request: LLMRequest) -> LLMResponse:
        key = request_key(self.model, request, self._extra)
        path = self._path(key)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.hits += 1
                return LLMResponse(
                    text=data["text"],
                    usage=TokenUsage(**data["usage"]),
                    model=data["model"],
                    cached=True,
                    latency_s=float(data.get("latency_s", 0.0)),  # original live latency
                )
            except (json.JSONDecodeError, KeyError, TypeError):
                path.unlink(missing_ok=True)  # corrupt entry: fall through and refresh it
        self.misses += 1
        response = self.inner.complete(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "text": response.text,
                    "model": response.model,
                    "latency_s": response.latency_s,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "cached_tokens": response.usage.cached_tokens,
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(path)  # atomic: a crash never leaves a half-written entry
        return response
