"""Text embedders behind one small interface.

``SentenceTransformerEmbedder`` is the production implementation (a local model, no API cost).
``HashingEmbedder`` is a dependency-free, deterministic stand-in used by tests and by offline
smoke runs; it captures lexical overlap only and is *not* a semantic model.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from itertools import pairwise
from typing import Protocol, runtime_checkable

import numpy as np

from orbitdocs.indexing.tokenize import tokenize

# Query-side instruction prefixes recommended by the model authors (documents get none).
_QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-small-v2": "query: ",
    "intfloat/e5-base-v2": "query: ",
}
_DOCUMENT_PREFIXES = {
    "intfloat/e5-small-v2": "passage: ",
    "intfloat/e5-base-v2": "passage: ",
}


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array of L2-normalised vectors."""

    def embed_query(self, text: str) -> np.ndarray:
        """Return a ``(dim,)`` float32 L2-normalised vector."""


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.asarray(matrix / np.maximum(norms, 1e-12), dtype=np.float32)


class SentenceTransformerEmbedder:
    """A local sentence-transformers model (requires ``pip install orbitdocs[local]``)."""

    def __init__(self, model_name: str, batch_size: int = 32, max_seq_length: int = 512) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -e '.[local]'"
            ) from exc
        self.name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name)
        self._model.max_seq_length = max_seq_length
        # sentence-transformers renamed this method; support both so neither version warns.
        dimension = getattr(
            self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension
        )
        self.dim = int(dimension() or 0)
        self._query_prefix = _QUERY_PREFIXES.get(model_name, "")
        self._doc_prefix = _DOCUMENT_PREFIXES.get(model_name, "")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        prefixed = [self._doc_prefix + t for t in texts]
        vectors = self._model.encode(
            prefixed, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vector = self._model.encode(
            [self._query_prefix + text], normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vector[0], dtype=np.float32)


class HashingEmbedder:
    """Feature-hashing bag-of-words (unigrams + bigrams) embedder. Deterministic and offline."""

    def __init__(self, dim: int = 512) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vectorise(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        vec = np.zeros(self.dim, dtype=np.float32)
        grams = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
        for gram in grams:
            h = zlib.crc32(gram.encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[h % self.dim] += sign
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vectorise(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        vector: np.ndarray = _normalise(self._vectorise(text)[None, :])[0]
        return vector


def create_embedder(name: str, batch_size: int = 32) -> Embedder:
    """Factory: ``hashing`` (or ``hashing-N``) gives the offline stand-in, else a local model."""
    if name.startswith("hashing"):
        dim = int(name.split("-")[1]) if "-" in name else 512
        return HashingEmbedder(dim)
    return SentenceTransformerEmbedder(name, batch_size=batch_size)
