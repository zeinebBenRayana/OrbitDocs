"""Building, saving and loading the full index bundle (chunks + BM25 + dense vectors)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orbitdocs.indexing.bm25 import BM25Index
from orbitdocs.indexing.dense import DenseIndex
from orbitdocs.indexing.embedders import Embedder
from orbitdocs.indexing.tokenize import TOKENIZER_VERSION, tokenize
from orbitdocs.types import Chunk

META_FILE = "index_meta.json"


class IndexMismatchError(RuntimeError):
    """The saved index does not belong to the chunks currently on disk."""


@dataclass(slots=True)
class IndexBundle:
    chunks: list[Chunk]
    bm25: BM25Index
    dense: DenseIndex | None
    meta: dict[str, Any]

    def chunk_by_id(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks}


def chunks_fingerprint(chunks: list[Chunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.chunk_id.encode())
        digest.update(b"\0")
        digest.update(chunk.text.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def build_index(chunks: list[Chunk], embedder: Embedder | None, directory: Path) -> IndexBundle:
    """Build and persist both indexes. Pass ``embedder=None`` for a keyword-only index."""
    if not chunks:
        raise ValueError("Cannot build an index from zero chunks.")
    t0 = time.perf_counter()
    bm25 = BM25Index.build([tokenize(c.context_text) for c in chunks])
    t_bm25 = time.perf_counter() - t0

    dense: DenseIndex | None = None
    t_dense = 0.0
    if embedder is not None:
        t1 = time.perf_counter()
        dense = DenseIndex(
            embedder.embed_documents([c.context_text for c in chunks]), embedder.name
        )
        t_dense = time.perf_counter() - t1

    meta: dict[str, Any] = {
        "n_chunks": len(chunks),
        "tokenizer_version": TOKENIZER_VERSION,
        "chunks_sha256": chunks_fingerprint(chunks),
        "embedder": embedder.name if embedder else None,
        "build_seconds": {"bm25": round(t_bm25, 3), "dense": round(t_dense, 3)},
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    directory.mkdir(parents=True, exist_ok=True)
    bm25.save(directory)
    if dense is not None:
        dense.save(directory)
    elif (directory / "dense.npy").exists():
        (directory / "dense.npy").unlink()
        (directory / "dense_meta.json").unlink(missing_ok=True)
    (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return IndexBundle(chunks, bm25, dense, meta)


def load_index(directory: Path, chunks: list[Chunk]) -> IndexBundle:
    """Load a saved index and check it matches ``chunks``."""
    meta_path = directory / META_FILE
    if not meta_path.exists():
        raise FileNotFoundError(f"No index found in {directory}. Run `orbitdocs build` first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("tokenizer_version") != TOKENIZER_VERSION:
        raise IndexMismatchError(
            "The index was built with a different tokenizer. Run `orbitdocs build` again."
        )
    if meta["chunks_sha256"] != chunks_fingerprint(chunks):
        raise IndexMismatchError(
            "The index was built from different chunks than the ones on disk. "
            "Run `orbitdocs build` again."
        )
    dense = DenseIndex.load(directory) if (directory / "dense.npy").exists() else None
    return IndexBundle(chunks, BM25Index.load(directory), dense, meta)
