"""Highlight boxes: found where the text is, in page fractions, for any page rotation."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from orbitdocs.highlight import APPROXIMATE_BELOW, align, line_boxes, locate, read_page_words
from tests.pdfs import make_pdf

RAILS = (
    "Rails shall have a minimum width of 8.5 mm measured from the edge of the rail to the first "
    "protrusion on each face."
)
MASS = "The mass of a 3U CubeSat shall not exceed 6.00 kg and the center of gravity shall be near."
OPS = "The RBF pin shall be removed after integration into the dispenser."


@pytest.fixture
def doc(tmp_path: Path):
    path = make_pdf(
        tmp_path / "t.pdf",
        [[("h", "2 Mechanical"), ("p", RAILS), ("p", MASS)], [("h", "3 Operations"), ("p", OPS)]],
    )
    with pymupdf.open(path) as d:
        yield d


def ink(page: pymupdf.Page, box: tuple[float, float, float, float]) -> float:
    """Share of dark pixels inside a box given in page fractions."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csGRAY)
    x0, y0, x1, y1 = (
        int(box[0] * pix.width),
        int(box[1] * pix.height),
        int(box[2] * pix.width),
        int(box[3] * pix.height),
    )
    samples = pix.samples
    dark = sum(
        1
        for y in range(y0, max(y1, y0 + 1))
        for x in range(x0, max(x1, x0 + 1))
        if samples[y * pix.stride + x] < 140
    )
    return dark / max(1, (x1 - x0) * (y1 - y0))


def test_a_cleaned_passage_is_found_on_its_page(doc):
    cleaned = f"{RAILS} {MASS}".replace("8.5 mm", "8.5mm")  # whitespace differs from the PDF
    found = locate(doc, cleaned, [1])
    assert found.coverage >= 0.9 and not found.approximate
    boxes = found.pages[0].passage
    assert len(boxes) >= 4  # several lines, not one blob
    assert all(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 for x0, y0, x1, y1 in boxes)
    assert min(b[1] for b in boxes) > 0.1  # below the running header and the heading


def test_text_that_is_not_on_the_page_gets_no_boxes(doc):
    found = locate(doc, "The warp drive shall be calibrated before every launch.", [1])
    assert found.coverage < APPROXIMATE_BELOW and found.approximate
    assert found.pages[0].passage == ()


def test_pages_outside_the_document_are_skipped(doc):
    found = locate(doc, OPS, [2, 99])
    assert [p.page for p in found.pages] == [2] and found.coverage >= 0.9


def test_a_passage_spanning_two_pages_is_boxed_on_both(doc):
    found = locate(doc, f"{MASS} {OPS}", [1, 2])
    assert [p.page for p in found.pages] == [1, 2]
    assert all(p.passage for p in found.pages) and found.coverage >= 0.9


def test_the_focus_sits_on_the_clause_the_sentence_rests_on(doc):
    found = locate(doc, f"{RAILS} {MASS}", [1], ["A 3U CubeSat must not exceed 6.00 kg of mass."])
    page = found.pages[0]
    assert page.focus
    assert min(b[1] for b in page.focus) > min(b[1] for b in page.passage)  # not the first lines
    assert all(
        any(p[1] - 0.01 <= f[1] and f[3] <= p[3] + 0.01 for p in page.passage) for f in page.focus
    )


def test_a_sentence_drawing_on_two_clauses_points_at_both(doc):
    claim = "Rails need a minimum width of 8.5 mm, and a 3U CubeSat shall not exceed 6.00 kg."
    page = locate(doc, f"{RAILS} {MASS}", [1], [claim]).pages[0]
    first, last = min(b[1] for b in page.passage), max(b[3] for b in page.passage)
    assert min(b[1] for b in page.focus) == pytest.approx(first, abs=0.01)
    assert max(b[3] for b in page.focus) == pytest.approx(last, abs=0.01)


def test_a_sentence_that_shares_nothing_focuses_nothing(doc):
    found = locate(doc, f"{RAILS} {MASS}", [1], ["Thermal vacuum cycling follows qualification."])
    assert found.pages[0].passage and found.pages[0].focus == ()


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_boxes_land_on_the_ink_whatever_the_page_rotation(doc, rotation):
    page = doc[0]
    page.set_rotation(rotation)
    found = locate(doc, f"{RAILS} {MASS}", [1])
    boxes = found.pages[0].passage
    assert boxes
    assert all(ink(page, b) > 0.04 for b in boxes), "a box does not sit on printed text"


def test_words_far_apart_on_a_row_stay_separate_boxes():
    # Two table cells on one row, 200 points apart, versus words in one line, 3 points apart.
    far = [(10.0, 10.0, 40.0, 20.0), (240.0, 10.0, 270.0, 20.0)]
    near = [(10.0, 10.0, 40.0, 20.0), (43.0, 10.0, 70.0, 20.0)]
    assert len(line_boxes(far, (300.0, 400.0))) == 2
    assert len(line_boxes(near, (300.0, 400.0))) == 1


def test_a_single_chance_word_is_not_treated_as_the_passage(doc):
    words, _ = read_page_words(doc[0], 1)
    # "mass" and "of" each occur on the page, but never next to each other and in this order.
    assert align(["of", "warp", "mass", "drive"], words) == []
