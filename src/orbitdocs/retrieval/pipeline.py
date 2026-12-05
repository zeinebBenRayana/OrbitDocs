"""The retrieval pipeline: BM25 + dense candidates, RRF fusion, optional cross-encoder rerank."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from orbitdocs.indexing.embedders import Embedder
from orbitdocs.indexing.store import IndexBundle
from orbitdocs.indexing.tokenize import tokenize
from orbitdocs.retrieval.fusion import reciprocal_rank_fusion
from orbitdocs.retrieval.rerankers import Reranker
from orbitdocs.timing import StageTimer
from orbitdocs.types import Hit

_QUERY_CACHE_SIZE = 512

SearchMode = Literal["hybrid_rerank", "hybrid", "bm25", "dense"]
SEARCH_MODES: tuple[SearchMode, ...] = ("hybrid_rerank", "hybrid", "bm25", "dense")


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Everything that varies between pipeline variants (and so between ablation runs)."""

    use_bm25: bool = True
    use_dense: bool = True
    use_rerank: bool = True
    k_bm25: int = 40
    k_dense: int = 40
    rrf_k: int = 60
    rerank_depth: int = 25
    k_final: int = 5
    bm25_weight: float = 1.0
    dense_weight: float = 1.0

    def label(self) -> str:
        parts = []
        if self.use_bm25:
            parts.append("bm25")
        if self.use_dense:
            parts.append("dense")
        name = "+".join(parts) or "none"
        return f"{name}+rerank{self.rerank_depth}" if self.use_rerank else name


@dataclass(slots=True)
class RetrievalResult:
    hits: list[Hit]
    candidates: list[Hit]
    relevance: float | None
    signal: str
    timings_ms: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        bundle: IndexBundle,
        embedder: Embedder | None,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.bundle = bundle
        self.embedder = embedder
        self.reranker = reranker
        self.config = config or RetrievalConfig()
        self._query_vectors: OrderedDict[str, np.ndarray] = OrderedDict()
        if self.config.use_dense and (bundle.dense is None or embedder is None):
            raise ValueError("Dense retrieval needs both a dense index and an embedder.")

    # --- helpers -----------------------------------------------------------------------
    def _query_vector(self, query: str) -> np.ndarray:
        assert self.embedder is not None
        cached = self._query_vectors.get(query)
        if cached is not None:
            self._query_vectors.move_to_end(query)
            return cached
        vector = self.embedder.embed_query(query)
        self._query_vectors[query] = vector
        if len(self._query_vectors) > _QUERY_CACHE_SIZE:
            self._query_vectors.popitem(last=False)
        return vector

    def clear_query_cache(self) -> None:
        """Forget cached query vectors, so the next query pays for its own embedding."""
        self._query_vectors.clear()

    def _hits(self, ranked: list[tuple[int, float]], stage: str, limit: int) -> list[Hit]:
        chunks = self.bundle.chunks
        return [
            Hit(chunk=chunks[idx], score=score, rank=rank, stage=stage)
            for rank, (idx, score) in enumerate(ranked[:limit], start=1)
        ]

    # --- main entry point --------------------------------------------------------------
    def retrieve(self, query: str, config: RetrievalConfig | None = None) -> RetrievalResult:
        cfg = config or self.config
        if cfg.use_rerank and self.reranker is None:
            cfg = replace(cfg, use_rerank=False)
        timer = StageTimer()
        runs: list[list[tuple[int, float]]] = []  # one best-first (index, native score) list each
        weights: list[float] = []
        qvec: np.ndarray | None = None

        if cfg.use_bm25:
            with timer.stage("bm25"):
                bm25_hits = self.bundle.bm25.search(tokenize(query), cfg.k_bm25)
            runs.append(bm25_hits)
            weights.append(cfg.bm25_weight)

        if cfg.use_dense:
            assert self.bundle.dense is not None
            with timer.stage("embed_query"):
                qvec = self._query_vector(query)
            with timer.stage("dense"):
                dense_hits = self.bundle.dense.search(qvec, cfg.k_dense)
            runs.append(dense_hits)
            weights.append(cfg.dense_weight)

        if not runs:
            raise ValueError("At least one of use_bm25 / use_dense must be enabled.")

        with timer.stage("fusion"):
            # With a single retriever there is nothing to fuse: keep its native order and scores.
            fused = (
                reciprocal_rank_fusion([[i for i, _ in run] for run in runs], cfg.rrf_k, weights)
                if len(runs) > 1
                else runs[0]
            )
        candidates = self._hits(fused, "fused", max(cfg.rerank_depth, cfg.k_final))

        if cfg.use_rerank and self.reranker is not None and candidates:
            pool = candidates[: cfg.rerank_depth]
            with timer.stage("rerank"):
                scores = self.reranker.score(query, [h.chunk.context_text for h in pool])
            order = sorted(range(len(pool)), key=lambda i: -scores[i])
            final = [
                Hit(pool[i].chunk, scores[i], rank, "rerank")
                for rank, i in enumerate(order[: cfg.k_final], start=1)
            ]
            relevance: float | None = final[0].score if final else None
            signal = f"rerank:{self.reranker.name}"
        else:
            final = [Hit(h.chunk, h.score, h.rank, h.stage) for h in candidates[: cfg.k_final]]
            relevance, signal = None, "none"
            if qvec is not None and final and self.bundle.dense is not None:
                # No reranker: use the best cosine similarity among the returned chunks.
                index_of = {c.chunk_id: i for i, c in enumerate(self.bundle.chunks)}
                relevance = float(
                    max(self.bundle.dense.matrix[index_of[h.chunk.chunk_id]] @ qvec for h in final)
                )
                signal = f"dense-cosine:{self.bundle.dense.model_name}"

        return RetrievalResult(
            hits=final,
            candidates=candidates,
            relevance=relevance,
            signal=signal,
            timings_ms=timer.as_dict(),
        )


def mode_config(
    base: RetrievalConfig, mode: SearchMode, k: int, has_reranker: bool
) -> RetrievalConfig:
    """Translate a named search mode into a retrieval configuration (shared by the CLI and API)."""
    cfg = replace(base, k_final=k)
    if mode == "bm25":
        return replace(cfg, use_bm25=True, use_dense=False, use_rerank=False)
    if mode == "dense":
        return replace(cfg, use_bm25=False, use_dense=True, use_rerank=False)
    if mode == "hybrid":
        return replace(cfg, use_bm25=True, use_dense=True, use_rerank=False)
    return replace(cfg, use_bm25=True, use_dense=True, use_rerank=has_reranker)
