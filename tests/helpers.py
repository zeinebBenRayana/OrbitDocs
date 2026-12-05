"""Shared test data: a tiny corpus with known answers."""

from __future__ import annotations

from orbitdocs.types import Chunk, ChunkKind


def make_chunk(
    n: int,
    text: str,
    doc: str = "cds",
    title: str = "CDS",
    section: tuple[str, ...] = ("2. Specification",),
    pages: tuple[int, ...] = (1,),
    printed: tuple[str, ...] | None = None,
    kind: ChunkKind = "prose",
) -> Chunk:
    return Chunk(
        chunk_id=f"{doc}-{n:04d}",
        doc_id=doc,
        doc_title=title,
        text=text,
        section_path=section,
        pdf_pages=pages,
        printed_pages=printed if printed is not None else tuple(str(p) for p in pages),
        kind=kind,
    )


def tiny_corpus() -> list[Chunk]:
    """Eight passages whose right answers are obvious, so ranking tests are meaningful."""
    return [
        make_chunk(
            1,
            "Table 1: CubeSat Mass Specifications\nU Configuration | Mass [kg]\n1U | 2.00\n"
            "3U | 6.00\n6U | 12.00",
            pages=(12,),
            kind="table",
        ),
        make_chunk(
            2,
            "2.2.5 Rails shall have a minimum width of 8.5mm measured from the edge of the rail "
            "to the first protrusion on each face.",
            pages=(13,),
        ),
        make_chunk(
            3,
            "3.1.2 The CubeSat shall include a Remove Before Flight (RBF) pin. The RBF pin shall "
            "be removed from the CubeSat after integration into the dispenser.",
            section=("3. General Requirements",),
            pages=(18,),
        ),
        make_chunk(
            4,
            "The Poly-Picosatellite Orbital Deployer (P-POD) was developed by Cal Poly and holds "
            "up to three Us of CubeSat.",
            doc="cubesat101",
            title="CubeSat 101",
            section=("Chapter 1", "1.2 Dispensers"),
            pages=(12,),
            printed=("4",),
        ),
        make_chunk(
            5,
            "Mission coordination with the launch provider typically begins about twelve months "
            "before the planned launch date.",
            doc="cubesat101",
            title="CubeSat 101",
            section=("Chapter 5", "Launch"),
            pages=(40, 41),
            printed=("32", "33"),
        ),
        make_chunk(
            6,
            "Lithium-ion batteries offer high specific energy and are the most common energy "
            "storage choice for small spacecraft power systems.",
            doc="soa",
            title="SoA 2026",
            section=("3.0 Power", "3.3 Batteries"),
            pages=(70,),
            printed=("52",),
        ),
        make_chunk(
            7,
            "Reaction wheels provide three-axis attitude control by exchanging angular momentum "
            "with the spacecraft body.",
            doc="soa",
            title="SoA 2026",
            section=("7.0 Guidance", "7.2 Actuators"),
            pages=(210,),
            printed=("190",),
        ),
        make_chunk(
            8,
            "Star trackers determine attitude by matching observed star patterns against an "
            "onboard catalogue.",
            doc="soa",
            title="SoA 2026",
            section=("7.0 Guidance", "7.3 Sensors"),
            pages=(215,),
            printed=("195",),
        ),
    ]
