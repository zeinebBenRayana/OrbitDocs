"""The RAG service: retrieval -> evidence gate -> grounded generation -> citation validation."""

from __future__ import annotations

from orbitdocs.generation.citations import validate_answer
from orbitdocs.generation.gate import EvidenceGate
from orbitdocs.generation.prompts import (
    INSUFFICIENT,
    build_messages,
    marker_for,
    select_context,
)
from orbitdocs.llm.base import LLMClient, LLMRequest
from orbitdocs.retrieval.pipeline import RetrievalConfig, RetrievalResult, Retriever
from orbitdocs.timing import StageTimer
from orbitdocs.types import Answer, AnswerStatus, Chunk, Citation

NO_EVIDENCE_TEXT = (
    "I couldn't find this in the indexed documents, so I won't guess. "
    "Try rephrasing, or check the nearest passages listed below."
)
MODEL_ABSTAIN_TEXT = (
    "The retrieved passages don't contain enough information to answer this question."
)


class RAGService:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient | None,
        gate: EvidenceGate | None = None,
        max_context_chars: int = 9000,
        max_output_tokens: int = 600,
        temperature: float | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.gate = gate or EvidenceGate()
        self.max_context_chars = max_context_chars
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

    # --- retrieval only ----------------------------------------------------------------
    def search(self, query: str, config: RetrievalConfig | None = None) -> RetrievalResult:
        return self.retriever.retrieve(query, config)

    # --- full question answering -------------------------------------------------------
    def ask(self, question: str, config: RetrievalConfig | None = None) -> Answer:
        timer = StageTimer()
        retrieval = self.retriever.retrieve(question, config)
        timer.merge({k: v for k, v in retrieval.timings_ms.items() if k != "total"})

        if not self.gate.allows(retrieval.relevance, retrieval.signal):
            return Answer(
                status=AnswerStatus.ABSTAINED_NO_EVIDENCE,
                text=NO_EVIDENCE_TEXT,
                context=retrieval.hits,
                timings_ms=timer.as_dict(),
                question=question,
                relevance=retrieval.relevance,
            )

        if self.llm is None:
            raise RuntimeError("No LLM is configured; use search() for retrieval-only runs.")

        context = select_context(retrieval.hits, self.max_context_chars)
        messages = build_messages(question, context)
        with timer.stage("generate"):
            response = self.llm.complete(
                LLMRequest(
                    messages=tuple(messages),
                    max_output_tokens=self.max_output_tokens,
                    temperature=self.temperature,
                )
            )

        text = response.text.strip()
        if text.upper().startswith(INSUFFICIENT):
            return Answer(
                status=AnswerStatus.ABSTAINED_MODEL,
                text=MODEL_ABSTAIN_TEXT,
                context=context,
                timings_ms=timer.as_dict(),
                usage=response.usage,
                llm_cached=response.cached,
                question=question,
                relevance=retrieval.relevance,
            )

        by_marker = {marker_for(i): hit.chunk for i, hit in enumerate(context, start=1)}
        with timer.stage("validate"):
            validation = validate_answer(text, by_marker)
        citations = [_citation(m, by_marker[m]) for m in validation.cited_markers]
        return Answer(
            status=AnswerStatus.ANSWERED,
            text=text,
            citations=citations,
            context=context,
            warnings=validation.warnings(),
            timings_ms=timer.as_dict(),
            usage=response.usage,
            llm_cached=response.cached,
            question=question,
            relevance=retrieval.relevance,
        )


def _citation(marker: str, chunk: Chunk) -> Citation:
    return Citation(
        marker=marker,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        doc_title=chunk.doc_title,
        section=chunk.section,
        pdf_pages=chunk.pdf_pages,
        page_label=chunk.page_label,
    )
