from __future__ import annotations

import os
from pathlib import Path

import pytest

from orbitdocs.config import Settings
from orbitdocs.generation.gate import EvidenceGate
from orbitdocs.generation.service import RAGService
from orbitdocs.indexing.embedders import HashingEmbedder
from orbitdocs.indexing.store import IndexBundle, build_index
from orbitdocs.llm.fake import FakeLLM
from orbitdocs.retrieval.pipeline import RetrievalConfig, Retriever
from orbitdocs.retrieval.rerankers import LexicalReranker
from tests.helpers import tiny_corpus


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never read a developer's .env, API key or model choices."""
    for name in list(os.environ):
        if name.startswith("ORBITDOCS_") or name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
            monkeypatch.delenv(name)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, root=tmp_path)  # type: ignore[call-arg]


@pytest.fixture
def bundle(tmp_path: Path) -> IndexBundle:
    return build_index(tiny_corpus(), HashingEmbedder(256), tmp_path / "index")


@pytest.fixture
def retriever(bundle: IndexBundle) -> Retriever:
    return Retriever(
        bundle,
        HashingEmbedder(256),
        LexicalReranker(),
        RetrievalConfig(rerank_depth=8, k_final=3),
    )


@pytest.fixture
def service(retriever: Retriever) -> RAGService:
    return RAGService(retriever, FakeLLM(), EvidenceGate())
