"""Exact dense retrieval over a normalised embedding matrix.

For a corpus of a few thousand chunks a single matrix-vector product is faster than the overhead
of an approximate-nearest-neighbour index and has perfect recall, so no vector database is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class DenseIndex:
    def __init__(self, matrix: np.ndarray, model_name: str) -> None:
        if matrix.ndim != 2:
            raise ValueError("embedding matrix must be 2-dimensional")
        self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self.model_name = model_name

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Top-``k`` ``(row, cosine)`` pairs, best first. Vectors must be L2-normalised."""
        k = min(k, self.size)
        if k <= 0:
            return []
        scores = self.matrix @ query_vector
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "dense.npy", self.matrix)
        meta = {"model": self.model_name, "rows": self.size, "dim": self.dim}
        (directory / "dense_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> DenseIndex:
        meta = json.loads((directory / "dense_meta.json").read_text(encoding="utf-8"))
        return cls(np.load(directory / "dense.npy"), meta["model"])
