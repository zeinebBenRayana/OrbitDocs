"""The golden question set.

One JSON object per line in ``eval/golden.jsonl``::

    {"id": "cds-007", "split": "dev", "type": "numeric",
     "question": "What is the maximum mass of a 3U CubeSat?",
     "answerable": true,
     "gold": [{"doc": "cds", "page": 12, "quote": "3U 6.00"}],
     "key_facts": ["6 kg"],
     "reference": "A 3U CubeSat may have a mass of up to 6.00 kg (CDS Table 1)."}

* ``gold`` lists the PDF pages (1-based) that contain the evidence, each with a short verbatim
  ``quote``. Gold is page-level so the metrics stay valid when chunking parameters change.
  A fact that the corpus states on several pages lists the extra pages as ``alt`` entries of the
  same gold passage (``{"doc": ..., "page": ..., "quote": ..., "alt": [{...}, ...]}``): finding
  or citing any of them satisfies the passage, so correct evidence is never marked wrong.
* ``key_facts`` are short strings an acceptable answer must contain (matched after
  normalisation, see :func:`orbitdocs.evaluation.metrics.contains_fact`).
* Unanswerable questions have no ``gold`` and list ``absent`` phrases that must *not* occur in
  the corpus, which ``orbitdocs eval validate`` checks, so "unanswerable" is verified, not assumed.
* ``split`` is ``dev`` (used to tune and to calibrate the abstention gate) or ``test`` (reported
  once, untouched by tuning).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

QUESTION_TYPES = (
    "factual",
    "numeric",
    "definition",
    "procedure",
    "acronym",
    "table_lookup",
    "multi_hop",
    "unanswerable",
)


class DatasetError(ValueError):
    """The golden set is malformed."""


@dataclass(frozen=True, slots=True)
class GoldPassage:
    doc: str
    page: int
    quote: str = ""
    alternatives: tuple[GoldPassage, ...] = ()

    @property
    def locations(self) -> tuple[GoldPassage, ...]:
        """This page followed by every alternative page that states the same fact."""
        return (self, *self.alternatives)


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    question: str
    qtype: str
    answerable: bool
    split: str = "dev"
    gold: tuple[GoldPassage, ...] = ()
    key_facts: tuple[str, ...] = ()
    reference: str = ""
    absent: tuple[str, ...] = ()


def load_golden(path: Path, split: str = "all") -> list[Question]:
    """Load and validate the golden set (optionally only one split)."""
    if not path.exists():
        raise DatasetError(f"Golden set not found: {path}")
    questions: list[Question] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
            question = _parse(row)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise DatasetError(f"{path}:{line_no}: {exc}") from exc
        if question.id in seen:
            raise DatasetError(f"{path}:{line_no}: duplicate id {question.id!r}")
        seen.add(question.id)
        questions.append(question)
    if split != "all":
        questions = [q for q in questions if q.split == split]
    return questions


def _parse_gold(entry: dict) -> GoldPassage:  # type: ignore[type-arg]
    return GoldPassage(
        doc=entry["doc"],
        page=int(entry["page"]),
        quote=entry.get("quote", ""),
        alternatives=tuple(_parse_gold(alt) for alt in entry.get("alt", [])),
    )


def _parse(row: dict) -> Question:  # type: ignore[type-arg]
    qtype = row["type"]
    if qtype not in QUESTION_TYPES:
        raise ValueError(f"unknown type {qtype!r}; expected one of {QUESTION_TYPES}")
    answerable = bool(row["answerable"])
    gold = tuple(_parse_gold(g) for g in row.get("gold", []))
    if answerable and not gold:
        raise ValueError(f"{row['id']}: answerable questions need at least one gold passage")
    if not answerable and gold:
        raise ValueError(f"{row['id']}: unanswerable questions must not have gold passages")
    if answerable != (qtype != "unanswerable"):
        raise ValueError(f"{row['id']}: type {qtype!r} contradicts answerable={answerable}")
    split = row.get("split", "dev")
    if split not in ("dev", "test"):
        raise ValueError(f"{row['id']}: split must be 'dev' or 'test'")
    return Question(
        id=row["id"],
        question=row["question"],
        qtype=qtype,
        answerable=answerable,
        split=split,
        gold=gold,
        key_facts=tuple(row.get("key_facts", [])),
        reference=row.get("reference", ""),
        absent=tuple(row.get("absent", [])),
    )
