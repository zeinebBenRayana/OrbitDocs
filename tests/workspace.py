"""A complete tiny project on disk (manifest, PDF, golden set) for CLI, API and eval tests."""

from __future__ import annotations

import json
from pathlib import Path

from tests.pdfs import make_pdf

RAILS = (
    "Deployables shall be constrained by the CubeSat, not the dispenser. Rails shall have a "
    "minimum width of 8.5 mm measured from the edge of the rail to the first protrusion. "
)
MASS = "The mass of a 3U CubeSat shall not exceed 6.00 kg. " * 6
RBF = (
    "The CubeSat shall include a Remove Before Flight pin. The RBF pin shall be removed "
    "after integration into the dispenser. "
) * 3

PAGES = [
    [("p", "COVER PAGE")],
    [
        ("h", "1 Introduction"),
        ("p", RAILS * 2),
        ("p", "This handbook explains CubeSat basics. " * 10),
    ],
    [("h", "2 Mechanical"), ("p", RAILS * 2), ("h", "2.1 Mass"), ("p", MASS)],
    [("h", "3 Operations"), ("p", RBF)],
]

GOLDEN = [
    {
        "id": "t-001",
        "split": "dev",
        "type": "numeric",
        "question": "What is the maximum mass of a 3U CubeSat?",
        "answerable": True,
        "gold": [{"doc": "t", "page": 3, "quote": "shall not exceed 6.00 kg"}],
        "key_facts": ["6.00 kg"],
        "reference": "A 3U CubeSat shall not exceed 6.00 kg.",
    },
    {
        "id": "t-002",
        "split": "test",
        "type": "factual",
        "question": "When is the RBF pin removed?",
        "answerable": True,
        "gold": [{"doc": "t", "page": 4, "quote": "removed after integration into the dispenser"}],
        "key_facts": ["after integration"],
        "reference": "After integration into the dispenser.",
    },
    {
        "id": "t-003",
        "split": "dev",
        "type": "unanswerable",
        "question": "What warp drive does the satellite use?",
        "answerable": False,
        "absent": ["warp drive"],
    },
]


def make_workspace(root: Path, golden: list[dict] | None = None) -> Path:  # type: ignore[type-arg]
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (root / "eval").mkdir(parents=True, exist_ok=True)
    make_pdf(root / "data" / "raw" / "t.pdf", PAGES)
    (root / "config" / "corpus.toml").write_text(
        '[[documents]]\nid = "t"\ntitle = "Test Handbook"\nshort_title = "Test"\n'
        'file = "t.pdf"\nskip_pages = ["1"]\n',
        encoding="utf-8",
    )
    rows = GOLDEN if golden is None else golden
    (root / "eval" / "golden.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return root
