"""Structure-aware chunking.

Chunks follow the document's own structure rather than a fixed window:

* paragraphs (and CDS clauses) are never split unless one alone exceeds the size limit;
* neighbouring paragraphs are packed together up to ``max_chars``, and a new section starts a new
  chunk once the current one holds at least ``min_chars`` (smaller sections are merged forward);
* oversized paragraphs are split at sentence boundaries with a small overlap;
* tables are chunked by row groups, repeating the caption and header row in every chunk;
* sidebars become their own chunks so call-out text is never glued onto the main narrative.

Each chunk records the heading path it sits under and every PDF/printed page it touches.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from orbitdocs.corpus.pdf import Element, ParsedDocument, TableData
from orbitdocs.types import Chunk, ChunkKind

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[“\"])")
_SKIP_SECTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:references?|bibliography|acknowledge?ments?)\s*$", re.I
)
# Unnumbered headings that close a chapter. Their font matches chapter titles, but they belong
# under the chapter they end, so they must not reset the section path.
_SUBSECTION_TITLES = frozenset(
    {"summary", "glossary", "chapter glossary", "requirements", "acronyms", "conclusion"}
)
_MIN_BODY_CHARS = 40
_MAX_PATH_ELEMENT = 90


@dataclass(frozen=True, slots=True)
class ChunkingParams:
    max_chars: int = 1800
    min_chars: int = 450
    overlap_chars: int = 150

    def __post_init__(self) -> None:
        if self.min_chars >= self.max_chars:
            raise ValueError("min_chars must be smaller than max_chars")
        if self.overlap_chars >= self.max_chars // 2:
            raise ValueError("overlap_chars must be well below max_chars")


@dataclass(slots=True)
class _Unit:
    text: str
    pdf_page: int
    printed: str
    is_heading: bool
    path: tuple[str, ...]
    joins_previous: bool = False  # continues the previous unit's sentence (after a page break)


def split_sentences(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split one long paragraph into pieces of at most ``max_chars`` with sentence overlap."""
    sentences: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text):
        rest = raw
        while len(rest) > max_chars:  # pathological: one sentence longer than a chunk
            cut = rest.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            sentences.append(rest[:cut].strip())
            rest = rest[cut:].strip()
        if rest:
            sentences.append(rest)

    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in sentences:
        if current and size + len(sentence) + 1 > max_chars:
            pieces.append(" ".join(current))
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):  # carry trailing sentences as overlap
                if carried + len(prev) > overlap_chars:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            current, size = carry, carried
        current.append(sentence)
        size += len(sentence) + 1
    if current:
        pieces.append(" ".join(current))
    return pieces


def _render_row(cells: Sequence[str]) -> str:
    """Join cells with `` | ``. Rows that are mostly empty (merged cells, spacer columns) keep only
    their filled cells: the column positions of such rows are not reliable anyway, and a row like
    ``3U | 6.00`` reads better, to a person and to a model, than ``| 3U | | | 6.00 | |``."""
    filled = [c.strip() for c in cells if c.strip()]
    if len(filled) * 2 <= len(cells):
        return " | ".join(filled)
    return " | ".join(cells)


def _table_chunks(table: TableData, max_chars: int) -> list[str]:
    """Group table rows into texts that each repeat the caption and header row."""
    prefix = [table.caption, _render_row(table.header)]
    prefix_len = sum(len(line) + 1 for line in prefix)
    texts: list[str] = []
    rows: list[str] = []
    size = prefix_len
    for row in table.rows:
        line = _render_row(row)
        if rows and size + len(line) + 1 > max_chars:
            texts.append("\n".join([*prefix, *rows]))
            rows, size = [], prefix_len
        rows.append(line)
        size += len(line) + 1
    if rows or not texts:
        texts.append("\n".join([*prefix, *rows]))
    return texts


class _Builder:
    def __init__(self, parsed: ParsedDocument, params: ChunkingParams) -> None:
        self.parsed = parsed
        self.params = params
        self.chunks: list[Chunk] = []
        self._buffer: list[_Unit] = []
        self._size = 0
        self._stack: list[tuple[int, str]] = []
        self._base = ""
        self._skip_level: int | None = None  # inside a References/Acknowledgements section

    # --- path handling -------------------------------------------------------------------
    def _path(self) -> tuple[str, ...]:
        parts = [self._base] if self._base else []
        parts.extend(title for _, title in self._stack)
        return tuple(p[:_MAX_PATH_ELEMENT] for p in parts)

    def _push_heading(self, level: int, title: str) -> None:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, title))

    # --- emitting ------------------------------------------------------------------------
    def _emit(
        self,
        text: str,
        pages: list[tuple[int, str]],
        path: tuple[str, ...],
        kind: ChunkKind,
    ) -> None:
        unique: dict[int, str] = {}
        for pdf_page, printed in pages:
            unique.setdefault(pdf_page, printed)
        ordered = sorted(unique.items())
        self.chunks.append(
            Chunk(
                chunk_id="",  # assigned once the whole document is chunked
                doc_id=self.parsed.spec.id,
                doc_title=self.parsed.spec.short_title,
                text=text,
                section_path=path,
                pdf_pages=tuple(p for p, _ in ordered),
                printed_pages=tuple(label for _, label in ordered),
                kind=kind,
            )
        )

    def flush(self) -> None:
        if not self._buffer:
            return
        body = [u for u in self._buffer if not u.is_heading]
        text = self._buffer[0].text
        for unit in self._buffer[1:]:
            text += (" " if unit.joins_previous else "\n") + unit.text
        if sum(len(u.text) for u in body) >= _MIN_BODY_CHARS:
            self._emit(
                text,
                [(u.pdf_page, u.printed) for u in self._buffer],
                self._buffer[0].path,
                "prose",
            )
        self._buffer, self._size = [], 0

    def _add(self, unit: _Unit) -> None:
        self._buffer.append(unit)
        self._size += len(unit.text) + 1

    # --- element handlers ----------------------------------------------------------------
    def heading(self, element: Element, pdf_page: int, printed: str) -> None:
        if self._size >= self.params.min_chars:
            self.flush()
        level = element.level
        if element.text.strip().lower() in _SUBSECTION_TITLES and self._stack:
            level = max(level, self._stack[0][0] + 1)
        self._push_heading(level, element.text)
        self._add(_Unit(element.text, pdf_page, printed, True, self._path()))

    def _finish_open_sentence(self, text: str, pdf_page: int, printed: str) -> str:
        """Complete a sentence that a page break cut in two; return what is left to place.

        A paragraph that starts in lower case continues the previous page's last paragraph. Its
        first sentence therefore joins the chunk that holds the beginning of that sentence (the
        chunk then lists both pages), and the rest of the paragraph is chunked as usual, so no
        chunk starts in the middle of a sentence.
        """
        if not (text[:1].islower() and self._buffer and not self._buffer[-1].is_heading):
            return text
        head, *rest = _SENTENCE_SPLIT_RE.split(text, maxsplit=1)
        if len(head) > self.params.max_chars // 3:
            return text
        unit = _Unit(head, pdf_page, printed, False, self._path(), joins_previous=True)
        self._add(unit)
        return rest[0] if rest else ""

    def paragraph(self, element: Element, pdf_page: int, printed: str) -> None:
        p = self.params
        text = self._finish_open_sentence(element.text, pdf_page, printed)
        if not text:
            return
        if len(text) > p.max_chars:
            self.flush()
            for piece in split_sentences(text, p.max_chars, p.overlap_chars):
                self._emit(piece, [(pdf_page, printed)], self._path(), "prose")
            return
        if self._size + len(text) + 1 > p.max_chars:
            self.flush()
        self._add(_Unit(text, pdf_page, printed, False, self._path()))

    def sidebars(self, texts: list[str], pdf_page: int, printed: str) -> None:
        """Pack one page's sidebar paragraphs into sidebar chunks."""
        group: list[str] = []
        size = 0
        for text in texts:
            for piece in (
                split_sentences(text, self.params.max_chars, self.params.overlap_chars)
                if len(text) > self.params.max_chars
                else [text]
            ):
                if group and size + len(piece) + 1 > self.params.max_chars:
                    self._emit("\n".join(group), [(pdf_page, printed)], self._path(), "sidebar")
                    group, size = [], 0
                group.append(piece)
                size += len(piece) + 1
        if group and sum(len(g) for g in group) >= _MIN_BODY_CHARS:
            self._emit("\n".join(group), [(pdf_page, printed)], self._path(), "sidebar")

    def table(self, table: TableData, pdf_page: int, printed: str) -> None:
        for text in _table_chunks(table, self.params.max_chars):
            self._emit(text, [(pdf_page, printed)], self._path(), "table")

    # --- driver --------------------------------------------------------------------------
    def build(self) -> list[Chunk]:
        for page in self.parsed.pages:
            if page.running_header != self._base:
                self.flush()
                self._base = page.running_header
                self._stack.clear()
            sidebar_texts: list[str] = []
            for element in page.elements:
                if element.kind == "heading":
                    if self._skip_level is not None and element.level <= self._skip_level:
                        self._skip_level = None
                    if _SKIP_SECTION_RE.match(element.text) and self._skip_level is None:
                        self.flush()
                        self._skip_level = element.level
                if self._skip_level is not None:
                    continue  # reference lists are citations, not content worth retrieving
                if element.kind == "heading":
                    self.heading(element, page.pdf_page, page.printed)
                elif element.kind == "text":
                    self.paragraph(element, page.pdf_page, page.printed)
                elif element.kind == "sidebar":
                    sidebar_texts.append(element.text)
                elif element.kind == "table" and element.table is not None:
                    self.table(element.table, page.pdf_page, page.printed)
            if sidebar_texts:
                self.sidebars(sidebar_texts, page.pdf_page, page.printed)
        self.flush()
        doc_id = self.parsed.spec.id
        return [
            Chunk(
                chunk_id=f"{doc_id}-{n:04d}",
                doc_id=c.doc_id,
                doc_title=c.doc_title,
                text=c.text,
                section_path=c.section_path,
                pdf_pages=c.pdf_pages,
                printed_pages=c.printed_pages,
                kind=c.kind,
            )
            for n, c in enumerate(self.chunks, start=1)
        ]


def chunk_document(parsed: ParsedDocument, params: ChunkingParams | None = None) -> list[Chunk]:
    """Chunk a parsed document. Chunk ids are ``<doc_id>-<ordinal>`` in reading order."""
    return _Builder(parsed, params or ChunkingParams()).build()
