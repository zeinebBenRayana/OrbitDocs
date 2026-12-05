"""Core value types shared by every stage of the pipeline.

These are plain frozen dataclasses: cheap, hashable where possible, and trivially serialisable.
The HTTP layer maps them onto pydantic schemas at the boundary (see ``orbitdocs.api.schemas``).
"""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ChunkKind = Literal["prose", "table", "sidebar"]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable passage together with everything needed to cite it.

    ``pdf_pages`` are 1-based indexes into the PDF file (what a PDF viewer shows).
    ``printed_pages`` are the page labels printed on the pages, aligned with ``pdf_pages``;
    an entry is ``""`` when no printed number could be determined. They differ in some source
    documents (for example, the State-of-the-Art report), so both are kept.
    """

    chunk_id: str
    doc_id: str
    doc_title: str
    text: str
    section_path: tuple[str, ...]
    pdf_pages: tuple[int, ...]
    printed_pages: tuple[str, ...]
    kind: ChunkKind = "prose"

    @property
    def section(self) -> str:
        return " > ".join(self.section_path)

    @property
    def context_text(self) -> str:
        """Text that is indexed and shown to the model: the passage prefixed by its location."""
        header = self.doc_title if not self.section_path else f"{self.doc_title} > {self.section}"
        return f"{header}\n{self.text}"

    @property
    def page_label(self) -> str:
        """Human-readable page reference, e.g. ``p. 100 (printed 80)`` or ``pp. 12-13``."""
        first, last = self.pdf_pages[0], self.pdf_pages[-1]
        pdf = f"p. {first}" if first == last else f"pp. {first}-{last}"
        printed = [p for p in self.printed_pages if p]
        if not printed or printed == [str(p) for p in self.pdf_pages]:
            return pdf
        shown = printed[0] if printed[0] == printed[-1] else f"{printed[0]}-{printed[-1]}"
        return f"{pdf} (printed {shown})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            doc_title=data["doc_title"],
            text=data["text"],
            section_path=tuple(data["section_path"]),
            pdf_pages=tuple(data["pdf_pages"]),
            printed_pages=tuple(data["printed_pages"]),
            kind=data.get("kind", "prose"),
        )


@dataclass(frozen=True, slots=True)
class Hit:
    """A chunk with the score and rank it received at a given retrieval stage."""

    chunk: Chunk
    score: float
    rank: int
    stage: str


@dataclass(frozen=True, slots=True)
class Citation:
    """A resolved reference from an answer back to a source passage."""

    marker: str
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    pdf_pages: tuple[int, ...]
    page_label: str


class AnswerStatus(enum.StrEnum):
    ANSWERED = "answered"
    ABSTAINED_NO_EVIDENCE = "abstained_no_evidence"  # retrieval gate: nothing relevant enough
    ABSTAINED_MODEL = "abstained_model"  # the model itself reported insufficient evidence


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.cached_tokens + other.cached_tokens,
        )

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(slots=True)
class Answer:
    """The final product of the pipeline for one question."""

    question: str
    status: AnswerStatus
    text: str
    citations: list[Citation] = field(default_factory=list)
    context: list[Hit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    relevance: float | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: TokenUsage = field(default_factory=TokenUsage)
    llm_cached: bool = False

    @property
    def abstained(self) -> bool:
        return self.status is not AnswerStatus.ANSWERED
