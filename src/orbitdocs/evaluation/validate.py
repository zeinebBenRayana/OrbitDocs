"""Validation of the golden set against the source PDFs.

A benchmark is only as good as its labels. This check proves, mechanically, that

* every gold ``quote`` really occurs on its gold page of the PDF, and
* every ``absent`` phrase of an "unanswerable" question occurs nowhere in the corpus,

so neither a typo in a page number nor a corpus that quietly *does* answer an "unanswerable"
question can corrupt the results. It reads the PDFs directly (not our chunks), so it is
independent of the code under test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from orbitdocs.corpus.manifest import DocumentSpec
from orbitdocs.evaluation.dataset import Question
from orbitdocs.evaluation.metrics import squash


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    question_id: str
    message: str


def _page_texts(spec: DocumentSpec, raw_dir: Path) -> list[str]:
    with pymupdf.open(spec.pdf_path(raw_dir)) as doc:
        return [squash(page.get_text()) for page in doc]


def validate_golden(
    questions: list[Question], specs: list[DocumentSpec], raw_dir: Path
) -> list[ValidationIssue]:
    by_id = {s.id: s for s in specs}
    needed = {g.doc for q in questions for entry in q.gold for g in entry.locations}
    needs_corpus = any(q.absent for q in questions)
    pages: dict[str, list[str]] = {}
    for spec in specs:
        if (spec.id in needed or needs_corpus) and spec.pdf_path(raw_dir).exists():
            pages[spec.id] = _page_texts(spec, raw_dir)

    issues: list[ValidationIssue] = []
    for q in questions:
        for g in (loc for entry in q.gold for loc in entry.locations):
            if g.doc not in by_id:
                issues.append(ValidationIssue(q.id, f"unknown document {g.doc!r}"))
                continue
            if g.doc not in pages:
                issues.append(ValidationIssue(q.id, f"PDF for {g.doc!r} not found in {raw_dir}"))
                continue
            texts = pages[g.doc]
            if not 1 <= g.page <= len(texts):
                issues.append(ValidationIssue(q.id, f"{g.doc} has no page {g.page}"))
            elif g.quote and squash(g.quote) not in texts[g.page - 1]:
                issues.append(
                    ValidationIssue(
                        q.id, f"quote not found on {g.doc} p.{g.page}: {g.quote[:60]!r}"
                    )
                )
            elif not g.quote:
                issues.append(
                    ValidationIssue(q.id, f"gold passage {g.doc} p.{g.page} has no quote")
                )
        for phrase in q.absent:
            needle = squash(phrase)
            for doc_id, texts in pages.items():
                for number, text in enumerate(texts, start=1):
                    if needle and needle in text:
                        issues.append(
                            ValidationIssue(
                                q.id,
                                f"'unanswerable' phrase {phrase!r} occurs in {doc_id} p.{number}",
                            )
                        )
        if not q.answerable and not q.absent:
            issues.append(ValidationIssue(q.id, "unanswerable question lists no 'absent' phrases"))
    return issues
