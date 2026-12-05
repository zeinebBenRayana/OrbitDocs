"""The corpus manifest (``config/corpus.toml``): which documents exist and how to read them."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class ManifestError(ValueError):
    """Raised when the manifest is malformed."""


@dataclass(frozen=True, slots=True)
class DocumentSpec:
    id: str
    title: str
    short_title: str
    file: str
    publisher: str = ""
    published: str = ""
    source_url: str = ""
    license: str = ""
    skip_pages: frozenset[int] = frozenset()
    sidebar_min_x_frac: float | None = None
    running_header_pattern: str | None = None

    def pdf_path(self, raw_dir: Path) -> Path:
        return raw_dir / self.file


def parse_page_ranges(ranges: list[str]) -> frozenset[int]:
    """Expand ``["1-3", "7"]`` into ``{1, 2, 3, 7}`` (1-based page numbers)."""
    pages: set[int] = set()
    for item in ranges:
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", str(item))
        if not match:
            raise ManifestError(f"Invalid page range {item!r}; expected 'N' or 'N-M'.")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start:
            raise ManifestError(f"Invalid page range {item!r}.")
        pages.update(range(start, end + 1))
    return frozenset(pages)


def load_manifest(path: Path) -> list[DocumentSpec]:
    """Load and validate the manifest. Raises :class:`ManifestError` on problems."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(f"Corpus manifest not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError(f"Corpus manifest is not valid TOML: {exc}") from exc

    specs: list[DocumentSpec] = []
    seen: set[str] = set()
    for entry in data.get("documents", []):
        for required in ("id", "title", "short_title", "file"):
            if required not in entry:
                raise ManifestError(f"Document entry is missing required key {required!r}: {entry}")
        doc_id = entry["id"]
        if not _ID_RE.match(doc_id):
            raise ManifestError(f"Document id {doc_id!r} must match {_ID_RE.pattern}.")
        if doc_id in seen:
            raise ManifestError(f"Duplicate document id {doc_id!r}.")
        seen.add(doc_id)
        pattern = entry.get("running_header_pattern")
        if pattern:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ManifestError(f"Bad running_header_pattern for {doc_id!r}: {exc}") from exc
        specs.append(
            DocumentSpec(
                id=doc_id,
                title=entry["title"],
                short_title=entry["short_title"],
                file=entry["file"],
                publisher=entry.get("publisher", ""),
                published=entry.get("published", ""),
                source_url=entry.get("source_url", ""),
                license=entry.get("license", ""),
                skip_pages=parse_page_ranges(entry.get("skip_pages", [])),
                sidebar_min_x_frac=entry.get("sidebar_min_x_frac"),
                running_header_pattern=pattern,
            )
        )
    if not specs:
        raise ManifestError(f"No [[documents]] entries found in {path}.")
    return specs
