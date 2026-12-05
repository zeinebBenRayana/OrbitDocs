"""Wiring: build the objects the CLI, API and evaluation share from :class:`Settings`."""

from __future__ import annotations

from orbitdocs.config import Settings
from orbitdocs.corpus.ingest import load_chunks
from orbitdocs.generation.gate import load_gate
from orbitdocs.generation.service import RAGService
from orbitdocs.indexing.embedders import Embedder, create_embedder
from orbitdocs.indexing.store import IndexBundle, load_index
from orbitdocs.llm.base import LLMClient, LLMError
from orbitdocs.llm.budget import BudgetedLLM, UsageLedger
from orbitdocs.llm.cache import CachedLLM
from orbitdocs.llm.openai_client import OpenAIClient
from orbitdocs.llm.pricing import load_pricing
from orbitdocs.retrieval.pipeline import RetrievalConfig, Retriever
from orbitdocs.retrieval.rerankers import Reranker, create_reranker


def build_llm(settings: Settings, model: str | None = None) -> LLMClient:
    """OpenAI client wrapped in a spending cap and a disk cache (cache sits outside the cap)."""
    name = model or settings.llm_model
    key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
    inner = OpenAIClient(
        model=name,
        api_key=key,
        base_url=settings.openai_base_url,
        extra_params=settings.llm_extra_params,
    )
    prices = load_pricing(settings.pricing_path)
    budgeted = BudgetedLLM(
        inner,
        UsageLedger(settings.usage_ledger),
        max_usd=settings.budget_max_usd,
        max_tokens=settings.budget_max_tokens,
        price=prices.get(name),
    )
    return CachedLLM(budgeted, settings.llm_cache_dir, extra_key=dict(settings.llm_extra_params))


def build_retriever(
    settings: Settings,
    bundle: IndexBundle | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    config: RetrievalConfig | None = None,
    use_reranker: bool = True,
) -> Retriever:
    bundle = bundle or load_index(settings.index_dir, load_chunks(settings.chunks_path))
    if embedder is None and bundle.dense is not None:
        embedder = create_embedder(bundle.dense.model_name, settings.embedding_batch_size)
    if reranker is None and use_reranker:
        reranker = create_reranker(
            settings.reranker_model, settings.rerank_batch_size, settings.rerank_max_length
        )
    cfg = config or RetrievalConfig(
        use_dense=bundle.dense is not None,
        use_rerank=reranker is not None,
        k_bm25=settings.k_bm25,
        k_dense=settings.k_dense,
        rrf_k=settings.rrf_k,
        rerank_depth=settings.rerank_depth,
        k_final=settings.k_context,
    )
    return Retriever(bundle, embedder, reranker, cfg)


def build_service(
    settings: Settings,
    llm: LLMClient | None = None,
    retriever: Retriever | None = None,
    require_llm: bool = True,
) -> RAGService:
    """Assemble the full service. With ``require_llm=False`` a missing key or model is tolerated
    and the service can still search (the web page then offers passage search only)."""
    retriever = retriever or build_retriever(settings)
    if llm is None:
        try:
            llm = build_llm(settings)
        except LLMError:
            if require_llm:
                raise
    return RAGService(
        retriever=retriever,
        llm=llm,
        gate=load_gate(settings.gate_path),
        max_context_chars=settings.max_context_chars,
        max_output_tokens=settings.llm_max_output_tokens,
        temperature=settings.llm_temperature,
    )
