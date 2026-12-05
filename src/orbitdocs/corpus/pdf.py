"""PDF extraction: turn a technical PDF into structured, page-attributed elements.

The pipeline recovers what a plain text dump loses:

* running headers/footers are detected by repetition and removed, and the *printed* page number
  is read from them (it often differs from the PDF page index);
* headings are found from font size/weight and numbering, giving every paragraph a section path;
* tables become structured rows (kept apart from prose so they can be chunked by row);
* pull-out sidebars are separated from the main column so the two never interleave.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Literal

import pymupdf

from orbitdocs.corpus.manifest import DocumentSpec

ElementKind = Literal["heading", "text", "table", "sidebar"]

MARGIN_FRAC = 0.12  # outer fraction of the page height searched for headers/footers
_ROMAN_RE = re.compile(
    r"^(?=[ivxlcdm]+$)m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$", re.I
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")
_LEADING_NUM_RE = re.compile(r"^(\d{1,4})\s+\S")
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,4})\.?\s+\S")
_DOTTED_TITLE_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,4}\.?\s+[A-Z]")
_BARE_NUMBER_RE = re.compile(r"^\d+(?:\.\d+){0,4}\.?$")
_CAPTION_RE = re.compile(r"^\s*(table|figure|fig\.)\s*[\w.-]*\s*[:.\-–]", re.I)
_TABLE_CAPTION_RE = re.compile(r"^\s*table\s*[\w.-]*\s*[:.\-–]?", re.I)
_CLAUSE_START_RE = re.compile(r"^\d+(?:\.\d+)+\.?\s+\S")
_BULLET_RE = re.compile(r"^[•▪●◦‣■□–-]\s+\S")
_BARE_BULLET_RE = re.compile(r"^[•▪●◦‣■□]$")  # a bullet glyph set as a line of its own
_UNICODE_HYPHEN_RE = re.compile(r"-?[\u2010\u2011]+")
_DOT_LEADER_RE = re.compile(r"(?:\.\s?){5,}|…{2,}")
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st"})


@dataclass(slots=True)
class Line:
    text: str
    size: float
    bold: bool
    x0: float
    y0: float
    x1: float
    y1: float
    block: int
    font: str = ""  # font of the line's longest span; "" when unknown

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(slots=True)
class TableData:
    caption: str
    header: list[str]
    rows: list[list[str]]


@dataclass(slots=True)
class Element:
    kind: ElementKind
    text: str = ""
    level: int = 0
    table: TableData | None = None


@dataclass(slots=True)
class ParsedPage:
    pdf_page: int
    printed: str
    running_header: str
    elements: list[Element] = field(default_factory=list)


@dataclass(slots=True)
class ParsedDocument:
    spec: DocumentSpec
    pages: list[ParsedPage]


def clean_text(text: str) -> str:
    """Normalise ligatures, hyphens and exotic whitespace; collapse runs of spaces."""
    text = text.translate(_LIGATURES).replace("\u00ad", "")
    text = _UNICODE_HYPHEN_RE.sub(
        "-", text
    )  # "multi\u2011payload" must match a query for "multi-payload"
    text = _CONTROL_RE.sub("", text)  # symbol fonts map bullets to control codes such as BEL
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000\t]+", " ", text)
    return re.sub(r" {2,}", " ", text).strip()


def join_lines(lines: list[str]) -> str:
    """Join wrapped lines into one paragraph, keeping a trailing hyphen attached."""
    out = ""
    for raw in lines:
        line = clean_text(raw)
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-"):
            out += line
        else:
            out += " " + line
    return out


def is_roman(token: str) -> bool:
    return bool(_ROMAN_RE.match(token))


def _is_bold(font: str, flags: int) -> bool:
    name = font.lower()
    return bool(flags & 16) or any(tag in name for tag in ("bold", "black", "heavy", "semibold"))


def extract_lines(page: pymupdf.Page) -> list[Line]:
    """All text lines on a page, in reading order of the underlying blocks."""
    lines: list[Line] = []
    data = page.get_text("dict", sort=True)
    for block_no, block in enumerate(data["blocks"]):
        if block["type"] != 0:
            continue
        for raw in block["lines"]:
            spans = [s for s in raw["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = clean_text("".join(s["text"] for s in raw["spans"]))
            if not text:
                continue
            weight = sum(len(s["text"]) for s in spans)
            bold_weight = sum(len(s["text"]) for s in spans if _is_bold(s["font"], s["flags"]))
            font = max(spans, key=lambda s: len(s["text"]))["font"]
            x0, y0, x1, y1 = raw["bbox"]
            lines.append(
                Line(
                    text=text,
                    size=max(s["size"] for s in spans),
                    bold=bold_weight * 2 >= weight,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    block=block_no,
                    font=font,
                )
            )
    return merge_number_lines(merge_drop_caps(lines))


def _margin_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()


def _in_margin(line: Line, page_height: float) -> bool:
    return (
        line.y_center < MARGIN_FRAC * page_height or line.y_center > (1 - MARGIN_FRAC) * page_height
    )


def _is_pure_number(line: Line) -> bool:
    text = line.text.strip()
    return bool(_PAGE_NUM_RE.match(text)) or (is_roman(text) and len(text) <= 6)


def _printed_page_from_margin(lines: list[Line], page_height: float) -> str:
    """Read the printed page number from header/footer lines (empty string if none).

    The number is the lowest bare number in the bottom margin (or the highest in the top
    margin), which keeps table cells that happen to sit in the margin zone from being mistaken
    for it.
    """
    bottom = [ln for ln in lines if ln.y_center > page_height / 2 and _is_pure_number(ln)]
    if bottom:
        return max(bottom, key=lambda ln: ln.y_center).text.strip()
    top = [ln for ln in lines if ln.y_center <= page_height / 2 and _is_pure_number(ln)]
    if top:
        return min(top, key=lambda ln: ln.y_center).text.strip()
    for line in lines:
        match = _LEADING_NUM_RE.match(line.text.strip())
        if match:
            return match.group(1)
    return ""


def repair_printed_pages(pdf_pages: list[int], labels: list[str], window: int = 4) -> list[str]:
    """Replace isolated wrong printed page numbers using the offset of neighbouring pages."""
    offsets = [
        pdf - int(lab) if lab.isdigit() else None
        for pdf, lab in zip(pdf_pages, labels, strict=True)
    ]
    repaired = list(labels)
    for i, label in enumerate(labels):
        if not label.isdigit():
            continue
        lo, hi = max(0, i - window), min(len(labels), i + window + 1)
        neighbours = [o for j in range(lo, hi) if j != i and (o := offsets[j]) is not None]
        if len(neighbours) < 3:
            continue
        median = sorted(neighbours)[len(neighbours) // 2]
        agreeing = sum(1 for o in neighbours if o == median)
        if agreeing >= 0.6 * len(neighbours) and offsets[i] != median:
            repaired[i] = str(pdf_pages[i] - int(median))
    return repaired


def _detect_repeated_margin_keys(all_lines: list[list[Line]], heights: list[float]) -> set[str]:
    counts: Counter[str] = Counter()
    for lines, height in zip(all_lines, heights, strict=True):
        keys = {_margin_key(ln.text) for ln in lines if _in_margin(ln, height)}
        counts.update(keys)
    threshold = max(3, int(0.04 * len(all_lines)))
    return {key for key, n in counts.items() if n >= threshold and key}


def _body_font_size(all_lines: list[list[Line]]) -> float:
    """The character-weighted modal font size: the size of ordinary body text."""
    weights: Counter[float] = Counter()
    for lines in all_lines:
        for ln in lines:
            weights[round(ln.size, 1)] += len(ln.text)
    return weights.most_common(1)[0][0] if weights else 11.0


def _body_font(all_lines: list[list[Line]]) -> str:
    """The character-weighted modal font name: the typeface of ordinary body text."""
    weights: Counter[str] = Counter()
    for lines in all_lines:
        for ln in lines:
            if ln.font:
                weights[ln.font] += len(ln.text)
    return weights.most_common(1)[0][0] if weights else ""


def _heading_sizes(all_lines: list[list[Line]], body: float) -> list[float]:
    """Distinct bold font sizes noticeably larger than body text, largest first."""
    sizes: Counter[float] = Counter()
    for lines in all_lines:
        for ln in lines:
            if ln.bold and ln.size >= body + 1.0 and len(ln.text) <= 140:
                sizes[round(ln.size, 1)] += 1
    # Ignore sizes that occur only once or twice: those are display text, not section headings.
    return sorted((s for s, n in sizes.items() if n >= 3), reverse=True)


def _numbered_depth(number: str) -> int:
    """Depth of a section number: ``1.0`` and ``3`` are 1, ``2.2`` is 2, ``2.2.1`` is 3."""
    parts = number.split(".")
    while len(parts) > 1 and parts[-1] == "0":
        parts.pop()
    return min(len(parts), 4)


def _size_levels(all_lines: list[list[Line]], body: float) -> dict[float, int]:
    """Map a font size to the section depth it usually carries, learned from numbered headings.

    Unnumbered headings (chapter titles, "Chapter Glossary") then get a level consistent with
    the numbered ones that share their font size.
    """
    votes: dict[float, Counter[int]] = {}
    for lines in all_lines:
        for ln in lines:
            match = _NUMBERED_HEADING_RE.match(ln.text)
            if match and ln.bold and ln.size >= body - 0.5 and len(ln.text) <= 100:
                votes.setdefault(round(ln.size, 1), Counter())[_numbered_depth(match.group(1))] += 1
    return {size: c.most_common(1)[0][0] for size, c in votes.items() if sum(c.values()) >= 3}


def merge_drop_caps(lines: list[Line]) -> list[Line]:
    """Re-attach a decorative initial (the large "H" of "How") to the line it begins.

    PDFs place such a letter as a separate, much larger line directly left of the paragraph's
    first line, so without this the paragraph would start with "ow do you...".
    """
    merged: dict[int, Line] = {}
    dropped: set[int] = set()
    for i, cap in enumerate(lines):
        if len(cap.text) != 1 or not cap.text.isupper():
            continue
        starts = [
            j
            for j, ln in enumerate(lines)
            if j != i
            and cap.size >= 1.8 * ln.size
            and cap.x1 - 3 <= ln.x0 <= cap.x1 + 6
            and cap.y0 <= ln.y_center <= cap.y1
            and ln.text[:1].islower()
        ]
        if not starts:
            continue
        j = min(starts, key=lambda k: lines[k].y0)
        ln = lines[j]
        merged[j] = Line(
            text=cap.text + ln.text,
            size=ln.size,
            bold=ln.bold,
            x0=cap.x0,
            y0=ln.y0,  # keep the text line's own vertical extent so paragraph gaps stay right
            x1=ln.x1,
            y1=ln.y1,
            block=ln.block,
            font=ln.font,
        )
        dropped.add(i)
    return [merged.get(k, ln) for k, ln in enumerate(lines) if k not in dropped]


def merge_number_lines(lines: list[Line]) -> list[Line]:
    """Re-join a bare section number ("2.1") with the title printed on the same baseline."""
    used: set[int] = set()
    merged: list[Line] = []
    for i, ln in enumerate(lines):
        if i in used:
            continue
        if _BARE_NUMBER_RE.match(ln.text):
            for j, other in enumerate(lines):
                if (
                    j != i
                    and j not in used
                    and abs(other.y0 - ln.y0) <= 3.0
                    and 0 <= other.x0 - ln.x1 <= 80
                    and not _BARE_NUMBER_RE.match(other.text)
                ):
                    used.add(j)
                    merged.append(
                        Line(
                            text=f"{ln.text} {other.text}",
                            size=max(ln.size, other.size),
                            bold=ln.bold or other.bold,
                            x0=ln.x0,
                            y0=min(ln.y0, other.y0),
                            x1=other.x1,
                            y1=max(ln.y1, other.y1),
                            block=ln.block,
                            font=other.font,
                        )
                    )
                    break
            else:
                merged.append(ln)
        else:
            merged.append(ln)
    return merged


def heading_level(
    line: Line,
    body: float,
    sizes: list[float],
    size_levels: dict[float, int] | None = None,
    body_font: str = "",
) -> int:
    """Return the heading level (1 = top) of a line, or 0 if it is ordinary text.

    A heading is large bold text, or a short numbered line that is bold or set in a different
    typeface from the body ("3.1 Historical Deficiencies", in a light face, in Word documents
    whose headings are neither bigger nor bolder than the text)."""
    text = line.text.strip()
    if not 3 <= len(text) <= 140 or _CAPTION_RE.match(text) or _DOT_LEADER_RE.search(text):
        return 0
    numbered = _NUMBERED_HEADING_RE.match(text)
    large_bold = line.bold and line.size >= body + 1.0 and round(line.size, 1) in sizes
    numbered_bold = bool(numbered) and line.bold and line.size >= body - 0.5 and len(text) <= 100
    numbered_odd_font = (
        bool(_DOTTED_TITLE_RE.match(text))
        and bool(body_font)
        and bool(line.font)
        and line.font != body_font
        and line.size >= body - 0.5
        and len(text) <= 100
    )
    if not (large_bold or numbered_bold or numbered_odd_font):
        return 0
    if text.endswith((",", ";")) or (text.endswith(".") and not numbered):
        return 0
    if not numbered and (text.isupper() or text.endswith("!")):
        return 0  # call-out labels such as "WARNING!" or "IN THIS CHAPTER" are not sections
    if numbered:
        return _numbered_depth(numbered.group(1))
    if large_bold:
        size = round(line.size, 1)
        if size_levels and size in size_levels:
            return size_levels[size]
        return min(sizes.index(size) + 1, 4)
    return 0


def _clip_text(page: pymupdf.Page, bbox: tuple[float, float, float, float]) -> str:
    words = page.get_text("words", clip=pymupdf.Rect(bbox))
    words.sort(key=lambda w: (w[5], w[6], w[7]))  # block, line, word
    return clean_text(" ".join(w[4] for w in words))


def _empty_ratio(row: list[str]) -> float:
    return sum(1 for cell in row if not cell) / max(len(row), 1)


def _split_header(grid: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """Merge a multi-row header into one row and forward-fill merged first-column cells.

    Leading rows belong to the header while they contain no digits and either are themselves
    gappy or follow a gappy row (labels split across rows leave empty cells).
    """
    count = 1
    while count < min(3, len(grid) - 1):
        row, previous = grid[count], grid[count - 1]
        digit_free = not any(re.search(r"\d", cell) for cell in row)
        if digit_free and (_empty_ratio(row) >= 0.2 or _empty_ratio(previous) >= 0.5):
            count += 1
        else:
            break
    header = [
        " ".join(filter(None, (grid[r][c] for r in range(count)))) for c in range(len(grid[0]))
    ]
    rows = [list(r) for r in grid[count:]]
    for prev_row, row in pairwise(rows):
        # A merged cell (e.g. a company with several products) is only filled in its first row.
        if prev_row[0] and not row[0] and _empty_ratio(row) <= 0.5:
            row[0] = prev_row[0]
    return header, rows


def _extract_tables(
    page: pymupdf.Page, lines: list[Line]
) -> list[tuple[tuple[float, float, float, float], TableData, list[Line]]]:
    """Find captioned tables on the page; return (bbox, data, caption lines to remove)."""
    if not any(_TABLE_CAPTION_RE.match(ln.text) for ln in lines):
        return []
    try:
        found = page.find_tables().tables
    except Exception:  # pragma: no cover - PyMuPDF raises assorted errors on odd pages
        return []
    results = []
    for table in found:
        if table.row_count < 2 or table.col_count < 2:
            continue
        grid: list[list[str]] = []
        for row in table.rows:
            grid.append([_clip_text(page, c) if c else "" for c in row.cells])
        grid = [r for r in grid if any(r)]
        if len(grid) < 2:
            continue
        caption = ""
        removed: list[Line] = []
        first = grid[0]
        if first[0] and not any(first[1:]) and _TABLE_CAPTION_RE.match(first[0]):
            caption = grid.pop(0)[0]  # caption merged into the first row
        else:
            above = [
                ln
                for ln in lines
                if _TABLE_CAPTION_RE.match(ln.text) and 0 <= table.bbox[1] - ln.y1 <= 50
            ]
            if above:
                nearest = max(above, key=lambda ln: ln.y1)
                caption = nearest.text
                removed = [nearest]
        if not caption:
            continue  # without a caption we cannot tell a table from a layout grid
        header, rows = _split_header(grid)
        results.append((tuple(table.bbox), TableData(caption, header, rows), removed))
    return results


def _inside(line: Line, bbox: tuple[float, float, float, float], pad: float = 3.0) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 - pad <= (line.x0 + line.x1) / 2 <= x1 + pad and y0 - pad <= line.y_center <= y1 + pad


def _flow_elements(
    lines: list[Line],
    body: float,
    sizes: list[float],
    size_levels: dict[float, int],
    page_width: float,
    sidebar_min_x_frac: float | None,
    body_font: str = "",
) -> list[Element]:
    """Group lines into headings and paragraphs; sidebar paragraphs come after the main column."""
    main: list[Line] = []
    side: list[Line] = []
    for ln in lines:
        is_side = (
            sidebar_min_x_frac is not None
            and ln.x0 >= sidebar_min_x_frac * page_width
            and (ln.x1 - ln.x0) <= 0.36 * page_width
        )
        (side if is_side else main).append(ln)

    elements: list[Element] = []
    groups: tuple[tuple[list[Line], ElementKind], ...] = ((main, "text"), (side, "sidebar"))
    for group, kind in groups:
        paragraph: list[Line] = []

        def flush(kind: ElementKind = kind, paragraph: list[Line] = paragraph) -> None:
            if paragraph:
                text = join_lines([p.text for p in paragraph])
                if text:
                    elements.append(Element(kind=kind, text=text))
                paragraph.clear()

        previous: Line | None = None
        last_heading: tuple[Line, Element] | None = None
        for ln in group:
            level = heading_level(ln, body, sizes, size_levels, body_font) if kind == "text" else 0
            starts_new = (
                previous is None
                or ln.block != previous.block
                or bool(_CLAUSE_START_RE.match(ln.text))
                or bool(_BULLET_RE.match(ln.text))
                or bool(_BARE_BULLET_RE.match(ln.text.strip()))
                or ln.y0 - previous.y1 > 1.2 * ln.size
            )
            if (
                previous is not None
                and _BARE_BULLET_RE.match(previous.text.strip())
                and abs(ln.y_center - previous.y_center) <= 0.6 * ln.size
            ):
                starts_new = False  # the text that belongs to the bullet glyph just before it
            if level:
                flush()
                if (
                    last_heading is not None
                    and abs(ln.size - last_heading[0].size) < 0.1
                    and 0 <= ln.y0 - last_heading[0].y1 <= 0.8 * ln.size
                    and not _NUMBERED_HEADING_RE.match(ln.text)
                ):
                    last_heading[1].text += " " + ln.text.strip()  # wrapped heading
                    last_heading = (ln, last_heading[1])
                else:
                    element = Element(kind="heading", text=ln.text.strip(), level=level)
                    elements.append(element)
                    last_heading = (ln, element)
                previous = None
                continue
            last_heading = None
            if starts_new:
                flush()
            paragraph.append(ln)
            previous = ln
        flush()
    return elements


def _is_contents_page(lines: list[Line]) -> bool:
    if len(lines) < 5:
        return False
    leaders = sum(1 for ln in lines if _DOT_LEADER_RE.search(ln.text))
    return leaders / len(lines) >= 0.3


def _is_noise_paragraph(element: Element) -> bool:
    """Drop fragments of figure labels, chapter-outline sidebars and stray tokens."""
    text = element.text
    if element.kind == "sidebar" and (
        text.upper().startswith("IN THIS CHAPTER")
        or (_NUMBERED_HEADING_RE.match(text) and len(text) < 70 and not text.endswith("."))
    ):
        return True
    words = re.findall(r"[A-Za-z]{2,}", text)
    return len(words) < 3 and not _CLAUSE_START_RE.match(text)


def parse_document(spec: DocumentSpec, pdf_path: Path) -> ParsedDocument:
    """Extract every non-skipped page of ``pdf_path`` into structured elements."""
    doc = pymupdf.open(pdf_path)
    try:
        wanted = [i for i in range(len(doc)) if (i + 1) not in spec.skip_pages]
        page_lines = [extract_lines(doc[i]) for i in wanted]
        heights = [doc[i].rect.height for i in wanted]
        repeated = _detect_repeated_margin_keys(page_lines, heights)
        header_re = re.compile(spec.running_header_pattern) if spec.running_header_pattern else None

        # Strip margins, remembering printed page numbers and running headers.
        bodies: list[list[Line]] = []
        printed: list[str] = []
        headers: list[str] = []
        for i, lines, height in zip(wanted, page_lines, heights, strict=True):
            margin = [ln for ln in lines if _in_margin(ln, height)]
            label = doc[i].get_label() or _printed_page_from_margin(margin, height)
            printed.append(label)
            header = ""
            if header_re:
                for ln in margin:
                    match = header_re.search(ln.text)
                    if match:
                        groups = [g for g in match.groups() if g]
                        header = (
                            f"Chapter {groups[0]}: {groups[1]}"
                            if len(groups) >= 2
                            else clean_text(groups[0] if groups else match.group(0))
                        )
                        break
            headers.append(header)
            bodies.append(
                [
                    ln
                    for ln in lines
                    if not (
                        _in_margin(ln, height)
                        and (
                            _margin_key(ln.text) in repeated
                            or (ln in margin and _is_pure_number(ln))
                        )
                    )
                ]
            )

        printed = repair_printed_pages([i + 1 for i in wanted], printed)

        body = _body_font_size(bodies)
        sizes = _heading_sizes(bodies, body)
        size_levels = _size_levels(bodies, body)
        body_font = _body_font(bodies)

        pages: list[ParsedPage] = []
        for idx, i in enumerate(wanted):
            page = doc[i]
            lines = bodies[idx]
            if _is_contents_page(lines):
                continue
            elements: list[Element] = []
            table_elements: list[tuple[float, Element]] = []
            tables = _extract_tables(page, lines)
            consumed: set[int] = set()
            for bbox, data, removed in tables:
                for n, ln in enumerate(lines):
                    if _inside(ln, bbox) or ln in removed:
                        consumed.add(n)
                table_elements.append((bbox[1], Element(kind="table", table=data)))
            remaining = [ln for n, ln in enumerate(lines) if n not in consumed]
            elements = _flow_elements(
                remaining,
                body,
                sizes,
                size_levels,
                page.rect.width,
                spec.sidebar_min_x_frac,
                body_font,
            )
            elements = [e for e in elements if e.kind == "heading" or not _is_noise_paragraph(e)]
            # Tables are appended after the page's prose; chunking keeps them as separate chunks.
            elements.extend(el for _, el in sorted(table_elements, key=lambda t: t[0]))
            if elements:
                pages.append(
                    ParsedPage(
                        pdf_page=i + 1,
                        printed=printed[idx],
                        running_header=headers[idx],
                        elements=elements,
                    )
                )
        return ParsedDocument(spec=spec, pages=pages)
    finally:
        doc.close()
