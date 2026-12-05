from pathlib import Path

import pytest

from orbitdocs.corpus.chunking import ChunkingParams, chunk_document, split_sentences
from orbitdocs.corpus.manifest import DocumentSpec, ManifestError, load_manifest, parse_page_ranges
from orbitdocs.corpus.pdf import (
    Element,
    Line,
    ParsedDocument,
    ParsedPage,
    clean_text,
    join_lines,
    merge_drop_caps,
    parse_document,
    repair_printed_pages,
)
from tests.pdfs import make_pdf

RAILS = (
    "Deployables shall be constrained by the CubeSat, not the dispenser. This requirement "
    "comes from most launch providers. Rails shall have a minimum width of 8.5 mm measured "
    "from the edge of the rail to the first protrusion on each face. "
)
PAGES = [
    [("p", "COVER PAGE")],
    [("h", "1 Introduction"), ("p", RAILS * 2), ("p", "A second paragraph about scope. " * 12)],
    [
        ("h", "2 Mechanical"),
        ("p", RAILS * 2),
        ("h", "2.1 Mass"),
        ("dropcap", "Hello world, this paragraph begins with a decorative initial letter. " * 4),
    ],
    [("p", "The mass of a 3U CubeSat shall not exceed 6.00 kg. " * 8)],
]


@pytest.fixture
def parsed(tmp_path: Path):
    pdf = make_pdf(tmp_path / "t.pdf", PAGES)
    spec = DocumentSpec(
        id="t", title="Test Handbook", short_title="Test", file="t.pdf", skip_pages=frozenset({1})
    )
    return parse_document(spec, pdf)


def test_skipped_pages_are_not_parsed(parsed):
    assert [p.pdf_page for p in parsed.pages] == [2, 3, 4]


def test_printed_page_numbers_come_from_the_footer(parsed):
    assert [p.printed for p in parsed.pages] == ["1", "2", "3"]


def test_headings_are_detected_with_levels(parsed):
    headings = [(e.level, e.text) for p in parsed.pages for e in p.elements if e.kind == "heading"]
    assert headings == [(1, "1 Introduction"), (1, "2 Mechanical"), (2, "2.1 Mass")]


def test_running_headers_and_page_numbers_are_not_content(parsed):
    text = " ".join(e.text for p in parsed.pages for e in p.elements)
    assert "Test Handbook" not in text


def test_drop_cap_is_rejoined_to_its_paragraph(parsed):
    text = " ".join(e.text for p in parsed.pages for e in p.elements)
    assert "Hello world, this paragraph" in text


def test_chunks_carry_section_path_and_pages(parsed):
    chunks = chunk_document(parsed)
    mass = next(c for c in chunks if "6.00 kg" in c.text)
    assert mass.section_path == ("2 Mechanical", "2.1 Mass")
    assert mass.printed_pages[-1] == "3" and mass.pdf_pages[-1] == 4
    assert mass.page_label.startswith("pp. 3-4") or "p. 4" in mass.page_label


def test_chunk_ids_are_sequential_and_unique(parsed):
    ids = [c.chunk_id for c in chunk_document(parsed)]
    assert ids == [f"t-{n:04d}" for n in range(1, len(ids) + 1)]


def test_chunks_respect_the_size_limit(parsed):
    params = ChunkingParams(max_chars=600, min_chars=100, overlap_chars=50)
    for chunk in chunk_document(parsed, params):
        assert len(chunk.text) <= 600 * 4 / 3 + 80  # a page-break sentence may overshoot by a third


def test_every_paragraph_survives_chunking(parsed):
    words = set()
    for chunk in chunk_document(parsed):
        words.update(chunk.text.split())
    for page in parsed.pages:
        for element in page.elements:
            if element.kind == "text":
                assert set(element.text.split()) <= words


def test_repair_replaces_an_isolated_wrong_page_number():
    pdf_pages = list(range(10, 21))
    labels = [str(p - 8) for p in pdf_pages]
    labels[5] = "99"  # a stray number in the footer
    assert repair_printed_pages(pdf_pages, labels)[5] == str(pdf_pages[5] - 8)


def test_repair_leaves_consistent_labels_alone():
    pdf_pages = list(range(1, 12))
    labels = [str(p) for p in pdf_pages]
    assert repair_printed_pages(pdf_pages, labels) == labels


def test_clean_text_normalises_ligatures_hyphens_and_spaces():
    assert clean_text("ﬁnal  test­") == "final test"


def test_clean_text_turns_unicode_hyphens_into_plain_ones():
    assert clean_text("multi\u2011payload and man-\u2010made") == "multi-payload and man-made"


def test_clean_text_drops_control_codes_from_symbol_fonts():
    assert clean_text("2.10 \x07Ground Station") == "2.10 Ground Station"


def test_join_lines_keeps_a_line_end_hyphen_attached():
    # Removing it would also break real compounds such as "high-performance"; the tokenizer
    # makes search tolerant of the split instead (see test_tokenize).
    assert join_lines(["The deploy-", "ment system", "works."]) == "The deploy-ment system works."


def test_drop_cap_merge_ignores_ordinary_single_letters():
    lines = [
        Line("A", 10.5, False, 72, 100, 80, 112, 0),
        Line("small remark follows", 10.5, False, 82, 100, 200, 112, 1),
    ]
    assert [ln.text for ln in merge_drop_caps(lines)] == ["A", "small remark follows"]


def test_split_sentences_overlaps_and_bounds_size():
    text = " ".join(f"Sentence number {i} says something useful." for i in range(40))
    pieces = split_sentences(text, max_chars=300, overlap_chars=60)
    assert all(len(p) <= 300 for p in pieces) and len(pieces) > 3
    assert pieces[1].split(".")[0] in pieces[0]  # the next piece starts inside the previous one


def test_oversized_single_sentence_is_hard_cut():
    pieces = split_sentences("word " * 500, max_chars=200, overlap_chars=0)
    assert all(len(p) <= 200 for p in pieces)


def test_page_ranges():
    assert parse_page_ranges(["1-3", "7"]) == frozenset({1, 2, 3, 7})
    with pytest.raises(ManifestError):
        parse_page_ranges(["3-1"])


def test_manifest_validation(tmp_path):
    path = tmp_path / "corpus.toml"
    path.write_text('[[documents]]\nid = "Bad Id"\ntitle = "t"\nshort_title = "t"\nfile = "f"\n')
    with pytest.raises(ManifestError, match="must match"):
        load_manifest(path)
    path.write_text('[[documents]]\nid = "ok"\ntitle = "t"\nshort_title = "t"\n')
    with pytest.raises(ManifestError, match="missing required key"):
        load_manifest(path)
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "nope.toml")


def test_shipped_manifest_is_valid():
    specs = load_manifest(Path(__file__).parents[1] / "config" / "corpus.toml")
    assert {s.id for s in specs} >= {"cubesat101", "cds", "soa2026"}


def test_a_sentence_cut_by_a_page_break_stays_in_one_chunk():
    spec = DocumentSpec(id="t", title="T", short_title="T", file="t.pdf")
    first = "A" * 20 + " " + "word " * 30 + "and the"
    second = "tail of the sentence. A new sentence starts here and runs on for a while."
    parsed = ParsedDocument(
        spec=spec,
        pages=[
            ParsedPage(1, "1", "", [Element(kind="text", text=first)]),
            ParsedPage(2, "2", "", [Element(kind="text", text=second)]),
        ],
    )
    chunks = chunk_document(parsed, ChunkingParams(max_chars=200, min_chars=50, overlap_chars=20))
    assert chunks[0].text.endswith("and the tail of the sentence.")
    assert chunks[0].pdf_pages == (1, 2)
    assert chunks[1].text.startswith("A new sentence starts here")
