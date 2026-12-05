"""Ingestion driver: manifest -> parsed PDFs -> chunks on disk."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from orbitdocs.config import Settings
from orbitdocs.corpus.chunking import ChunkingParams, chunk_document
from orbitdocs.corpus.manifest import DocumentSpec, load_manifest
from orbitdocs.corpus.pdf import parse_document
from orbitdocs.types import Chunk

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentReport:
    doc_id: str
    pages_parsed: int
    chunks: int
    characters: int
    by_kind: dict[str, int]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_corpus(settings: Settings, only: list[str] | None = None) -> list[DocumentReport]:
    """Parse and chunk every document in the manifest and write ``chunks.jsonl``.

    Missing PDFs are reported and skipped, so a partial corpus still builds. With ``only``, just
    those documents are re-parsed and the others keep their existing passages.
    """
    specs = load_manifest(settings.corpus_manifest)
    params = ChunkingParams(
        settings.chunk_max_chars, settings.chunk_min_chars, settings.chunk_overlap_chars
    )
    reports: list[DocumentReport] = []
    all_chunks: list[Chunk] = []
    sources: dict[str, str] = {}
    previous = _previous_run(settings) if only else None
    for spec in specs:
        if only and spec.id not in only:
            if previous is not None:
                carried = [c for c in previous[0] if c.doc_id == spec.id]
                all_chunks.extend(carried)
                if carried and spec.id in previous[1].get("sources", {}):
                    sources[spec.id] = previous[1]["sources"][spec.id]
            continue
        pdf = spec.pdf_path(settings.raw_dir)
        if not pdf.exists():
            log.warning("Skipping %s: %s not found", spec.id, pdf)
            continue
        parsed = parse_document(spec, pdf)
        chunks = chunk_document(parsed, params)
        all_chunks.extend(chunks)
        sources[spec.id] = file_sha256(pdf)
        by_kind: dict[str, int] = {}
        for chunk in chunks:
            by_kind[chunk.kind] = by_kind.get(chunk.kind, 0) + 1
        reports.append(
            DocumentReport(
                doc_id=spec.id,
                pages_parsed=len(parsed.pages),
                chunks=len(chunks),
                characters=sum(len(c.text) for c in chunks),
                by_kind=by_kind,
            )
        )
    if not all_chunks:
        raise FileNotFoundError(
            f"No documents could be ingested. Put the PDFs listed in {settings.corpus_manifest} "
            f"into {settings.raw_dir}."
        )
    write_chunks(settings.chunks_path, all_chunks)
    reparsed = {r.doc_id for r in reports}
    carried_reports = [
        d
        for d in (previous[1].get("documents", []) if previous else [])
        if d["doc_id"] not in reparsed
    ]
    meta = {
        "sources": sources,
        "params": {
            "max_chars": params.max_chars,
            "min_chars": params.min_chars,
            "overlap_chars": params.overlap_chars,
        },
        "documents": [*carried_reports, *(asdict(r) for r in reports)],
    }
    (settings.processed_dir / "ingest_report.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return reports


def _previous_run(settings: Settings) -> tuple[list[Chunk], dict[str, Any]] | None:
    report_path = settings.processed_dir / "ingest_report.json"
    if not settings.chunks_path.exists():
        return None
    meta = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    return load_chunks(settings.chunks_path), meta


def write_chunks(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `orbitdocs ingest` first.")
    with path.open(encoding="utf-8") as handle:
        return [Chunk.from_dict(json.loads(line)) for line in handle if line.strip()]


def documents_by_id(specs: list[DocumentSpec]) -> dict[str, DocumentSpec]:
    return {s.id: s for s in specs}
