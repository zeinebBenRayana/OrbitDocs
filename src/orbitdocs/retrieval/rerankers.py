"""Rerankers: re-score a short candidate list with a more expensive, more accurate model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from orbitdocs.indexing.tokenize import tokenize


@runtime_checkable
class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance score for each passage (higher is better; scale is model-specific)."""


class CrossEncoderReranker:
    """A local cross-encoder (requires ``pip install orbitdocs[local]``).

    A cross-encoder reads the query and passage *together*, so it can judge relevance far more
    precisely than comparing independently computed embeddings, at a cost that grows linearly
    with the number of candidates. Scores are raw logits, not probabilities; the abstention
    threshold is therefore calibrated per model (see ``orbitdocs calibrate``).
    """

    def __init__(self, model_name: str, batch_size: int = 16, max_length: int = 512) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -e '.[local]'"
            ) from exc
        self.name = model_name
        self.batch_size = batch_size
        self._model = CrossEncoder(model_name, max_length=max_length)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


class LexicalReranker:
    """Deterministic offline stand-in: the fraction of query terms found in the passage."""

    name = "lexical"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        terms = set(tokenize(query))
        if not terms:
            return [0.0] * len(passages)
        return [len(terms & set(tokenize(p))) / len(terms) for p in passages]


def create_reranker(name: str, batch_size: int = 16, max_length: int = 512) -> Reranker | None:
    """Factory: ``none`` disables reranking, ``lexical`` is the offline stand-in."""
    if name in ("", "none"):
        return None
    if name == "lexical":
        return LexicalReranker()
    return CrossEncoderReranker(name, batch_size=batch_size, max_length=max_length)
