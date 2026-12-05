"""A compact, persistent Okapi BM25 index.

Implemented directly (rather than via a library) so the tokenizer is under our control and the
index can be saved and re-loaded without re-tokenising the corpus. Postings are stored in CSR
layout: for term ``t`` the documents are ``doc_ids[indptr[t]:indptr[t+1]]`` with matching term
frequencies in ``tfs``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np


class BM25Index:
    def __init__(
        self,
        vocab: dict[str, int],
        indptr: np.ndarray,
        doc_ids: np.ndarray,
        tfs: np.ndarray,
        doc_lengths: np.ndarray,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.vocab = vocab
        self.indptr = indptr
        self.doc_ids = doc_ids
        self.tfs = tfs
        self.doc_lengths = doc_lengths
        self.k1 = k1
        self.b = b
        self.n_docs = int(doc_lengths.shape[0])
        self.avg_len = float(doc_lengths.mean()) if self.n_docs else 0.0
        df = np.diff(indptr).astype(np.float64)
        # Robertson-Sparck Jones IDF with the +1 inside the log so it is never negative.
        self.idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
        # Precompute the length-normalisation term per document.
        self._norm = k1 * (1.0 - b + b * doc_lengths / max(self.avg_len, 1e-9))

    # --- construction -----------------------------------------------------------------
    @classmethod
    def build(
        cls, token_lists: Sequence[Sequence[str]], k1: float = 1.2, b: float = 0.75
    ) -> BM25Index:
        vocab: dict[str, int] = {}
        postings: dict[int, list[tuple[int, int]]] = {}
        lengths = np.zeros(len(token_lists), dtype=np.float32)
        for doc_id, tokens in enumerate(token_lists):
            lengths[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                term_id = vocab.setdefault(term, len(vocab))
                postings.setdefault(term_id, []).append((doc_id, tf))
        indptr = np.zeros(len(vocab) + 1, dtype=np.int64)
        for term_id in range(len(vocab)):
            indptr[term_id + 1] = indptr[term_id] + len(postings[term_id])
        doc_ids = np.empty(int(indptr[-1]), dtype=np.int32)
        tfs = np.empty(int(indptr[-1]), dtype=np.float32)
        for term_id, plist in postings.items():
            start = int(indptr[term_id])
            for offset, (doc_id, tf) in enumerate(plist):
                doc_ids[start + offset] = doc_id
                tfs[start + offset] = tf
        return cls(vocab, indptr, doc_ids, tfs, lengths, k1, b)

    # --- search -----------------------------------------------------------------------
    def score(self, query_tokens: Sequence[str]) -> np.ndarray:
        """BM25 score of every document for the (deduplicated) query tokens."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for term in set(query_tokens):
            term_id = self.vocab.get(term)
            if term_id is None:
                continue
            lo, hi = int(self.indptr[term_id]), int(self.indptr[term_id + 1])
            docs = self.doc_ids[lo:hi]
            tf = self.tfs[lo:hi].astype(np.float64)
            scores[docs] += self.idf[term_id] * tf * (self.k1 + 1.0) / (tf + self._norm[docs])
        return scores

    def search(self, query_tokens: Sequence[str], k: int) -> list[tuple[int, float]]:
        """Top-``k`` ``(doc_index, score)`` pairs with a positive score, best first."""
        scores = self.score(query_tokens)
        k = min(k, self.n_docs)
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    # --- persistence ------------------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "bm25.npz",
            indptr=self.indptr,
            doc_ids=self.doc_ids,
            tfs=self.tfs,
            doc_lengths=self.doc_lengths,
        )
        meta = {"k1": self.k1, "b": self.b, "vocab": self.vocab}
        (directory / "bm25_vocab.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        arrays = np.load(directory / "bm25.npz")
        meta = json.loads((directory / "bm25_vocab.json").read_text(encoding="utf-8"))
        return cls(
            vocab={k: int(v) for k, v in meta["vocab"].items()},
            indptr=arrays["indptr"],
            doc_ids=arrays["doc_ids"],
            tfs=arrays["tfs"],
            doc_lengths=arrays["doc_lengths"],
            k1=float(meta["k1"]),
            b=float(meta["b"]),
        )

    @staticmethod
    def reference_idf(n_docs: int, doc_freq: int) -> float:
        """The IDF formula used, exposed for tests."""
        return math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
