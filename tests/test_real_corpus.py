"""Checks on the real PDFs and the chunks built from them.

Skipped when the PDFs have not been downloaded or `orbitdocs ingest` has not been run. Run them
with ``pytest -m corpus`` after changing the parser or the chunking parameters.
"""

import re
from collections import Counter
from pathlib import Path

import pytest

from orbitdocs.corpus.chunking import chunk_document
from orbitdocs.corpus.ingest import load_chunks
from orbitdocs.corpus.manifest import load_manifest
from orbitdocs.corpus.pdf import parse_document

ROOT = Path(__file__).parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
CDS_PDF = ROOT / "data" / "raw" / "cubesatdesignspecificationrev14_12022-02-09.pdf"

pytestmark = pytest.mark.corpus


@pytest.fixture(scope="module")
def chunks():
    if not CHUNKS.exists():
        pytest.skip("run `orbitdocs ingest` first")
    return load_chunks(CHUNKS)


@pytest.fixture(scope="module")
def cds_chunks():
    if not CDS_PDF.exists():
        pytest.skip("CDS PDF not downloaded")
    spec = next(s for s in load_manifest(ROOT / "config" / "corpus.toml") if s.id == "cds")
    return chunk_document(parse_document(spec, CDS_PDF))


def test_cds_mass_table_is_extracted_as_clean_rows(cds_chunks):
    table = next(c for c in cds_chunks if c.kind == "table" and "Mass Specifications" in c.text)
    assert "3U | 6.00" in table.text and "12U | 24.00" in table.text
    assert table.pdf_pages == (12,)
    assert "|  |" not in table.text  # no empty cells from spacer columns


def test_cds_requirement_text_keeps_its_clause_number_and_page(cds_chunks):
    rail = next(c for c in cds_chunks if "minimum width of 8.5" in c.text)
    assert "2.2.5" in rail.text and 12 in rail.pdf_pages
    assert rail.section_path[0].startswith("2. CubeSat Specification")


def test_every_chunk_is_citable(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c.pdf_pages and len(c.printed_pages) == len(c.pdf_pages)
        assert c.text.strip() and c.doc_title


def test_documents_present_and_ordered(chunks):
    counts = Counter(c.doc_id for c in chunks)
    assert {"cubesat101", "cds", "soa2026"} <= set(counts)
    assert counts["soa2026"] > counts["cubesat101"] > counts["cds"]


def test_every_manifest_document_produced_passages(chunks):
    expected = {s.id for s in load_manifest(ROOT / "config" / "corpus.toml")}
    assert expected <= {c.doc_id for c in chunks}, (
        "run `orbitdocs ingest` after editing the manifest"
    )


def test_chunk_sizes_are_bounded(chunks):
    sizes = [len(c.text) for c in chunks]
    assert max(sizes) <= 2400
    assert sum(s < 200 for s in sizes) / len(sizes) < 0.05


def test_no_leftover_page_furniture_or_control_characters(chunks):
    for c in chunks:
        assert not re.search(r"(\.\s?){6,}", c.text), f"dot leaders in {c.chunk_id}"
        assert not re.search(r"[\x00-\x08\x0b-\x1f]", c.text), f"control char in {c.chunk_id}"


def test_few_prose_chunks_start_mid_sentence(chunks):
    prose = [c for c in chunks if c.kind == "prose"]
    lower = [c for c in prose if c.text[:1].islower()]
    assert len(lower) / len(prose) < 0.03


def test_soa_printed_pages_differ_from_pdf_pages(chunks):
    soa = [c for c in chunks if c.doc_id == "soa2026" and c.printed_pages[0]]
    assert sum(c.printed_pages[0] != str(c.pdf_pages[0]) for c in soa) / len(soa) > 0.9
    battery = next(c for c in soa if "Battery-vs-Supercapacitor" in c.text)
    assert battery.page_label == "p. 64 (printed 48)"


def test_cubesat101_chapters_come_from_the_running_header(chunks):
    sections = {c.section_path[0] for c in chunks if c.doc_id == "cubesat101" and c.section_path}
    assert "Chapter 1: Introduction" in sections and len(sections) >= 6


def test_lsp_requirements_keep_clause_numbers_and_skip_the_contents_page(chunks):
    lsp = [c for c in chunks if c.doc_id == "lspreq317"]
    if not lsp:
        pytest.skip("LSP-REQ-317.01 not in the corpus")
    size = next(c for c in lsp if "no larger than a 6U" in c.text)
    assert "6.2.3" in size.text and 8 in size.pdf_pages
    assert not any(c.kind == "table" and "Introduction" in c.text and "…" in c.text for c in lsp)


def test_proposers_guide_headings_are_found_by_typeface(chunks):
    guide = [c for c in chunks if c.doc_id == "proposers"]
    if not guide:
        pytest.skip("Proposer's Guide not in the corpus")
    paths = {" > ".join(c.section_path) for c in guide}
    assert any("3.1.1 Merit Review" in p for p in paths)
    assert any("2.3 CubeSat Developed" in p for p in paths)


def test_sentences_cut_by_a_page_break_stay_together(chunks):
    handbook = [c for c in chunks if c.doc_id == "gsfc8007" and c.kind == "prose"]
    if not handbook:
        pytest.skip("Mission Success Handbook not in the corpus")
    lower = [c for c in handbook if c.text[:1].islower()]
    assert len(lower) / len(handbook) < 0.1


def test_unicode_hyphens_are_plain_in_every_chunk(chunks):
    assert not any("\u2010" in c.text or "\u2011" in c.text for c in chunks)
