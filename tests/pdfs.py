"""Build small synthetic PDFs so the parser can be tested without the real documents."""

from __future__ import annotations

from pathlib import Path

import pymupdf

PAGE_W, PAGE_H = 595, 842
BODY = 10.5
HEADING = 17


def make_pdf(
    path: Path,
    pages: list[list[tuple[str, str]]],
    header: str = "Test Handbook",
    printed_offset: int = 1,
) -> Path:
    """Write a PDF. Each page is a list of ``(kind, text)`` items, kind being ``h`` (heading),
    ``p`` (paragraph) or ``dropcap`` (a large initial followed by the rest of a first line).

    Every page gets a running header and a printed page number ``pdf_page - printed_offset``
    in the footer (pages numbered below 1 get no number, like a cover).
    """
    doc = pymupdf.open()
    for number, items in enumerate(pages, start=1):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_text((72, 40), header, fontsize=9, fontname="helv")
        y = 90.0
        for kind, text in items:
            if kind == "h":
                page.insert_text((72, y + HEADING), text, fontsize=HEADING, fontname="hebo")
                y += HEADING + 22
            elif kind == "dropcap":
                initial, rest = text[0], text[1:]
                page.insert_text((72, y + 34), initial, fontsize=34, fontname="helv")
                page.insert_text((72 + 24, y + 12), rest, fontsize=BODY, fontname="helv")
                y += 60
            else:
                rect = pymupdf.Rect(72, y, PAGE_W - 72, y + 200)
                spare = page.insert_textbox(rect, text, fontsize=BODY, fontname="helv")
                lines = max(1, round((200 - spare) / (BODY * 1.2)))
                y += lines * BODY * 1.2 + 14
        label = number - printed_offset
        if label >= 1:
            page.insert_text((PAGE_W / 2 - 4, PAGE_H - 40), str(label), fontsize=9, fontname="helv")
    doc.save(path)
    doc.close()
    return path
