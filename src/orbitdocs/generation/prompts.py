"""Prompt construction. The static instructions come first so providers can cache that prefix."""

from __future__ import annotations

from orbitdocs.llm.base import Message
from orbitdocs.types import Hit

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = f"""You are OrbitDocs, an assistant for CubeSat and small-spacecraft engineering.
Answer using ONLY the numbered context passages supplied in the user message.

Rules:
1. Use only facts stated in the passages. Never add outside knowledge, even if you are sure of it.
2. After each sentence, cite the passages it relies on with their ids in square brackets, for
   example "... 12 kg [C2]." or "... [C1][C3]." Cite only passages that directly support it.
3. If the passages do not contain what is needed to answer, reply with exactly: {INSUFFICIENT}
4. If they answer only part of the question, answer that part and say plainly what is not covered.
5. Copy numbers, units and requirement identifiers exactly as written in the passages.
6. If passages disagree, report both views and cite each.
7. Be concise: short prose or a short list. No preamble, and do not restate the question."""


def select_context(hits: list[Hit], max_chars: int) -> list[Hit]:
    """Keep hits, in rank order, while they fit the character budget (always keep the first)."""
    chosen: list[Hit] = []
    used = 0
    for hit in hits:
        size = len(hit.chunk.text)
        if chosen and used + size > max_chars:
            break
        chosen.append(hit)
        used += size
    return chosen


def marker_for(position: int) -> str:
    return f"C{position}"


def build_messages(question: str, context: list[Hit]) -> list[Message]:
    blocks = []
    for position, hit in enumerate(context, start=1):
        chunk = hit.chunk
        where = f"{chunk.doc_title}"
        if chunk.section:
            where += f" > {chunk.section}"
        blocks.append(f"[{marker_for(position)}] {where} ({chunk.page_label})\n{chunk.text}")
    user = "Context passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question.strip()}"
    return [Message("system", SYSTEM_PROMPT), Message("user", user)]
