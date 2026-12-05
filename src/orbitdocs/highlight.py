"""Find a stored passage on its PDF page(s) so the web page can highlight it.

A passage is cleaned text (headers removed, hyphenated line breaks joined, tables flattened), so
it cannot be searched for verbatim. Instead its words are aligned, in order, with the words that
PyMuPDF reports for the page, and the matching words are merged into one box per line of text.

* ``passage`` boxes cover everything that was matched: the whole retrieved passage.
* ``focus`` boxes cover the stretch of the passage that carries the cited sentence(s) of the
  answer: the densest run of words that share a term with the sentence.

Boxes are fractions of the page width and height measured from the top-left corner, so they stay
correct at any zoom and for any rendering of the page (rotation is taken into account).
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import pymupdf

from orbitdocs.indexing.tokenize import tokenize

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the page, top-left origin
_Rect = tuple[float, float, float, float]  # the same, in PDF points

_WORD_RE = re.compile(r"[^\W_]+")
MIN_BLOCK = 2  # a run of fewer matching words is treated as chance, not as the passage
APPROXIMATE_BELOW = 0.7  # share of the passage's words found on the page below which we warn
MIN_COVERAGE = 0.3  # below this the few matching words are coincidence, so nothing is boxed
_PAD = 0.8  # points added around every box so the glyphs are not clipped
_FOCUS_MARGIN = 1  # printed words of context kept on each side of a focus run
_MAX_SPOTS = 2  # clauses of one passage a single sentence may point at


@dataclass(frozen=True, slots=True)
class PageWord:
    page: int
    token: str  # lower-case letters and digits only
    rect: _Rect  # PDF points on the page as displayed (rotation applied)
    text: str  # the word as printed


@dataclass(frozen=True, slots=True)
class PageHighlight:
    page: int
    passage: tuple[Box, ...]
    focus: tuple[Box, ...]


@dataclass(frozen=True, slots=True)
class Highlights:
    pages: tuple[PageHighlight, ...]
    coverage: float  # share of the passage's words that were found on the page(s)

    @property
    def approximate(self) -> bool:
        return self.coverage < APPROXIMATE_BELOW


def read_page_words(page: pymupdf.Page, number: int) -> tuple[list[PageWord], tuple[float, float]]:
    """The words of one page and the page size in points, both as the page is displayed."""
    shown = page.rect
    matrix = page.rotation_matrix  # text is reported on the unrotated page
    words: list[PageWord] = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        box = pymupdf.Rect(x0, y0, x1, y1) * matrix
        box.normalize()
        rect = (box.x0 - shown.x0, box.y0 - shown.y0, box.x1 - shown.x0, box.y1 - shown.y0)
        words.extend(
            PageWord(number, token, rect, text) for token in _WORD_RE.findall(text.lower())
        )
    return words, (shown.width, shown.height)


def align(passage_tokens: Sequence[str], words: Sequence[PageWord]) -> list[PageWord]:
    """The page words that continue to match the passage, in reading order."""
    matcher = difflib.SequenceMatcher(
        None, [w.token for w in words], list(passage_tokens), autojunk=False
    )
    matched: list[PageWord] = []
    for block in matcher.get_matching_blocks():
        if block.size >= MIN_BLOCK:
            matched.extend(words[block.a : block.a + block.size])
    return matched


def _printed_words(matched: Sequence[PageWord]) -> tuple[list[frozenset[str]], list[int]]:
    """Index terms of each matched token, and the printed word it belongs to. A word that split
    into several tokens ("6.00" is "6" and "00") counts once; its later tokens carry no terms."""
    terms: list[frozenset[str]] = []
    ids: list[int] = []
    current = -1
    for i, word in enumerate(matched):
        same = i > 0 and matched[i - 1].rect == word.rect and matched[i - 1].text == word.text
        if not same:
            current += 1
        terms.append(frozenset() if same else frozenset(tokenize(word.text)))
        ids.append(current)
    return terms, ids


_CLAUSE_NUMBER_RE = re.compile(r"\d+(?:\.\d+)+\.?$")  # "2.4.5": the label of the next clause


def _with_margin(matched: Sequence[PageWord], word_ids: Sequence[int], lo: int, hi: int) -> range:
    """Token indexes from ``lo`` to ``hi`` plus one printed word of context on each side. The
    label of a neighbouring numbered clause is not context, so it is never pulled in."""
    start, end = lo, hi
    # A run that opens with a clause label ("2.4.4") already starts at the clause: no context.
    while (
        start > 0
        and not _CLAUSE_NUMBER_RE.match(matched[lo].text)
        and word_ids[start - 1] >= word_ids[lo] - _FOCUS_MARGIN
    ):
        start -= 1
    while end + 1 < len(matched) and word_ids[end + 1] <= word_ids[hi] + _FOCUS_MARGIN:
        if _CLAUSE_NUMBER_RE.match(matched[end + 1].text):
            break
        end += 1
    return range(start, end + 1)


def _best_window(
    word_terms: Sequence[frozenset[str]], weight: dict[str, float], size: int
) -> tuple[int, int] | None:
    """The first and last word of the window of ``size`` words covering the most weight, trimmed
    to its first and last weighted word. A term counts once however often it repeats."""
    inside: Counter[str] = Counter()
    score, best_score, best = 0.0, 0.0, None
    for hi, here in enumerate(word_terms):
        for t in here & weight.keys():
            inside[t] += 1
            score += weight[t] if inside[t] == 1 else 0.0
        if hi >= size:
            for t in word_terms[hi - size] & weight.keys():
                inside[t] -= 1
                score -= weight[t] if inside[t] == 0 else 0.0
        if score > best_score + 1e-9:
            best_score, best = score, (max(0, hi - size + 1), hi)
    if best is None:
        return None
    lo, hi = best
    while lo < hi and not word_terms[lo] & weight.keys():
        lo += 1
    while hi > lo and not word_terms[hi] & weight.keys():
        hi -= 1
    return lo, hi


def focus_words(matched: Sequence[PageWord], claims: Sequence[str]) -> list[PageWord]:
    """The stretches of the passage that carry each claim, joined over all claims.

    Slides a window about as long as the claim over the matched words and keeps the one that
    covers the most claim terms. A term counts once however often it repeats, counts more when
    it contains a digit (6.00, 2.2.5, 3U), and less when the passage is full of it (CubeSat). If
    the sentence draws on two clauses, the terms the first window missed are searched for again
    (at most ``_MAX_SPOTS`` times). A sentence that shares almost nothing with the passage
    points at nothing.
    """
    chosen: set[int] = set()
    word_terms, word_ids = _printed_words(matched)
    frequency = Counter(t for terms in word_terms for t in terms)
    for claim in claims:
        terms = frozenset(tokenize(claim))
        weight = {
            t: (2.0 if any(ch.isdigit() for ch in t) else 1.0) / math.sqrt(frequency[t])
            for t in terms
            if frequency[t]
        }
        size = min(max(round(1.6 * len(claim.split())) + 4, 8), 60)
        needed = min(len(terms), max(2, math.ceil(0.35 * len(terms))))
        for spot in range(_MAX_SPOTS):
            window = _best_window(word_terms, weight, size) if weight else None
            if window is None:
                break
            lo, hi = window
            found = set().union(*word_terms[lo : hi + 1]) & weight.keys()
            if len(found) < (needed if spot == 0 else 2):
                break  # too little of the sentence is here to point at anything
            chosen.update(_with_margin(matched, word_ids, lo, hi))
            weight = {t: w for t, w in weight.items() if t not in found}
    return [matched[i] for i in sorted(chosen)]


def line_boxes(rects: Sequence[_Rect], page_size: tuple[float, float]) -> tuple[Box, ...]:
    """Merge word rectangles into one box per line (or per table cell) as page fractions."""
    width, height = page_size
    rows: list[list[_Rect]] = []
    for rect in sorted(rects, key=lambda r: (r[1] + r[3]) / 2):
        for row in rows:
            top, bottom = min(r[1] for r in row), max(r[3] for r in row)
            overlap = min(bottom, rect[3]) - max(top, rect[1])
            if overlap >= 0.5 * min(bottom - top, rect[3] - rect[1]):
                row.append(rect)
                break
        else:
            rows.append([rect])
    merged: list[list[float]] = []
    for row in rows:
        row.sort(key=lambda r: r[0])
        row_height = max(r[3] for r in row) - min(r[1] for r in row)
        current = list(row[0])
        for rect in row[1:]:
            if rect[0] - current[2] <= 1.2 * row_height:
                current = [
                    min(current[0], rect[0]),
                    min(current[1], rect[1]),
                    max(current[2], rect[2]),
                    max(current[3], rect[3]),
                ]
            else:
                merged.append(current)
                current = list(rect)
        merged.append(current)
    merged.sort(key=lambda b: (round(b[1]), b[0]))
    return tuple(
        (
            round(max(0.0, (x0 - _PAD) / width), 4),
            round(max(0.0, (y0 - _PAD) / height), 4),
            round(min(1.0, (x1 + _PAD) / width), 4),
            round(min(1.0, (y1 + _PAD) / height), 4),
        )
        for x0, y0, x1, y1 in merged
    )


def locate(
    doc: pymupdf.Document,
    text: str,
    pages: Sequence[int],
    claims: Sequence[str] = (),
) -> Highlights:
    """Boxes for ``text`` on the 1-based ``pages`` of ``doc``, with the ``claims`` emphasised."""
    passage_tokens = _WORD_RE.findall(text.lower())
    stream: list[PageWord] = []
    sizes: dict[int, tuple[float, float]] = {}
    for number in pages:
        if 1 <= number <= len(doc):
            words, sizes[number] = read_page_words(doc[number - 1], number)
            stream.extend(words)
    matched = align(passage_tokens, stream) if passage_tokens else []
    coverage = len(matched) / len(passage_tokens) if passage_tokens else 0.0
    if coverage < MIN_COVERAGE:
        matched = []
    focus = focus_words(matched, claims) if claims else []
    result = []
    for number, size in sizes.items():
        result.append(
            PageHighlight(
                page=number,
                passage=line_boxes([w.rect for w in matched if w.page == number], size),
                focus=line_boxes([w.rect for w in focus if w.page == number], size),
            )
        )
    return Highlights(pages=tuple(result), coverage=round(coverage, 3))
