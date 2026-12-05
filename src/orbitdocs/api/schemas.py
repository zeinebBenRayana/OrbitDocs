"""Request and response models of the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from orbitdocs.generation.citations import claims_by_marker
from orbitdocs.highlight import Box
from orbitdocs.retrieval.pipeline import SearchMode
from orbitdocs.types import Answer, Hit


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, description="A natural-language question.")


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    mode: SearchMode = "hybrid_rerank"


class PassageOut(BaseModel):
    marker: str | None = Field(None, description="Citation marker used in the answer, e.g. C1.")
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    page_label: str
    pdf_pages: list[int]
    kind: str
    text: str
    claims: list[str] = Field(
        default_factory=list,
        description="The answer's sentences that cite this passage, markers removed. "
        "Pass them to /highlights to emphasise the clause each one rests on.",
    )


class CitationOut(BaseModel):
    marker: str
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    page_label: str
    pdf_pages: list[int]


class UsageOut(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cached: bool = Field(description="True if the answer came from the local response cache.")


class AskResponse(BaseModel):
    question: str
    status: Literal["answered", "abstained_no_evidence", "abstained_model"]
    answer: str
    citations: list[CitationOut]
    passages: list[PassageOut]
    warnings: list[str]
    relevance: float | None
    timings_ms: dict[str, float]
    usage: UsageOut


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    passages: list[PassageOut]
    relevance: float | None
    timings_ms: dict[str, float]


class DocumentInfo(BaseModel):
    id: str
    title: str
    passages: int


class PageHighlightOut(BaseModel):
    page: int = Field(description="1-based PDF page number.")
    passage: list[Box] = Field(description="Line boxes covering the whole retrieved passage.")
    focus: list[Box] = Field(description="Line boxes of the clause the cited sentences rest on.")


class HighlightResponse(BaseModel):
    chunk_id: str
    doc_id: str
    coverage: float = Field(description="Share of the passage's words found on the page(s).")
    approximate: bool = Field(description="True when too little was found to trust the boxes.")
    pages: list[PageHighlightOut]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    chunks: int
    documents: list[DocumentInfo]
    embedding_model: str | None
    reranker: str | None
    generator_model: str | None
    gate_threshold: float | None


def passage_out(hit: Hit, marker: str | None = None, claims: list[str] | None = None) -> PassageOut:
    chunk = hit.chunk
    return PassageOut(
        marker=marker,
        rank=hit.rank,
        score=round(hit.score, 4),
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        doc_title=chunk.doc_title,
        section=chunk.section,
        page_label=chunk.page_label,
        pdf_pages=list(chunk.pdf_pages),
        kind=chunk.kind,
        text=chunk.text,
        claims=claims or [],
    )


def ask_response(answer: Answer) -> AskResponse:
    # Passages are numbered in the order the model saw them, so C1 is the first passage.
    claims = claims_by_marker(answer.text) if not answer.abstained else {}
    passages = [
        passage_out(hit, f"C{i}", claims.get(f"C{i}"))
        for i, hit in enumerate(answer.context, start=1)
    ]
    return AskResponse(
        question=answer.question,
        status=answer.status.value,
        answer=answer.text,
        citations=[
            CitationOut(
                marker=c.marker,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                doc_title=c.doc_title,
                section=c.section,
                page_label=c.page_label,
                pdf_pages=list(c.pdf_pages),
            )
            for c in answer.citations
        ],
        passages=passages,
        warnings=answer.warnings,
        relevance=None if answer.relevance is None else round(answer.relevance, 4),
        timings_ms=answer.timings_ms,
        usage=UsageOut(
            prompt_tokens=answer.usage.prompt_tokens,
            completion_tokens=answer.usage.completion_tokens,
            cached=answer.llm_cached,
        ),
    )
