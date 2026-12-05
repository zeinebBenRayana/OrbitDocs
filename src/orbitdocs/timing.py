"""Tiny stage timer used to attribute latency to pipeline stages."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


class StageTimer:
    """Accumulates wall-clock milliseconds per named stage."""

    def __init__(self) -> None:
        self._ms: dict[str, float] = {}
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._ms[name] = self._ms.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0

    def add(self, name: str, ms: float) -> None:
        self._ms[name] = self._ms.get(name, 0.0) + ms

    def merge(self, other: dict[str, float]) -> None:
        for name, ms in other.items():
            self.add(name, ms)

    def as_dict(self) -> dict[str, float]:
        """Per-stage milliseconds plus a ``total`` covering the timer's whole lifetime."""
        out = {name: round(ms, 2) for name, ms in self._ms.items()}
        out["total"] = round((time.perf_counter() - self._start) * 1000.0, 2)
        return out
