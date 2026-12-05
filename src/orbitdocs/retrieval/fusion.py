"""Rank fusion."""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse several best-first rankings of document indexes into one.

    Each document scores ``sum_i w_i / (k + rank_i)`` over the rankings that contain it
    (ranks are 1-based). Rank-based fusion is used instead of mixing raw scores because BM25
    scores and cosine similarities live on incomparable scales. ``k=60`` is the value from the
    original RRF paper and is rarely worth tuning.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    for r, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else weights[r]
        for position, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + weight / (k + position)
            first_seen.setdefault(doc, len(first_seen))
    # Ties are broken by first appearance so the output is deterministic.
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))
