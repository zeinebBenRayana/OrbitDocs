"""Optional LLM judge for answer correctness and faithfulness.

The free metrics (key-fact recall, citation checks, abstention) are the primary, deterministic
evaluation. The judge adds a second opinion on nuance those metrics cannot see, and is run on a
sample because every call costs tokens. Any object with a ``judge`` method can replace it, for
example the faithfulness judge built in CS496 Project 1.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from orbitdocs.llm.base import LLMClient, LLMRequest, Message
from orbitdocs.types import Hit

JUDGE_SYSTEM = """You are a strict grader of answers produced by a retrieval-augmented system.
You are given a question, a reference answer, the context passages the system was given, and the
system's answer. Reply with ONE JSON object and nothing else:
{"correctness": 0|1|2, "faithfulness": 0|1|2, "reason": "<one short sentence>"}

correctness: 2 = fully matches the reference; 1 = partially correct or incomplete; 0 = wrong,
missing, or refuses although the reference answers it.
faithfulness: 2 = every claim is supported by the context passages; 1 = mostly supported but
contains minor unsupported detail; 0 = contains claims that the passages do not support.
Judge faithfulness against the context passages only, never against your own knowledge."""


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    correctness: int
    faithfulness: int
    reason: str = ""


class Judge(Protocol):
    def judge(self, question: str, reference: str, answer: str, context: list[Hit]) -> JudgeVerdict:
        """Grade one answer."""


class LLMJudge:
    def __init__(self, llm: LLMClient, max_output_tokens: int = 200) -> None:
        self.llm = llm
        self.max_output_tokens = max_output_tokens

    def judge(self, question: str, reference: str, answer: str, context: list[Hit]) -> JudgeVerdict:
        passages = "\n\n".join(
            f"[C{i}] {h.chunk.doc_title} ({h.chunk.page_label})\n{h.chunk.text}"
            for i, h in enumerate(context, start=1)
        )
        user = (
            f"Question: {question}\n\nReference answer: {reference}\n\n"
            f"Context passages:\n{passages}\n\nSystem answer: {answer}"
        )
        response = self.llm.complete(
            LLMRequest(
                messages=(Message("system", JUDGE_SYSTEM), Message("user", user)),
                max_output_tokens=self.max_output_tokens,
                json_mode=True,
            )
        )
        return parse_verdict(response.text)


def parse_verdict(text: str) -> JudgeVerdict:
    """Parse the judge's JSON reply, tolerating code fences; unparsable replies score 0."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
        return JudgeVerdict(
            correctness=max(0, min(2, int(data["correctness"]))),
            faithfulness=max(0, min(2, int(data["faithfulness"]))),
            reason=str(data.get("reason", ""))[:300],
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return JudgeVerdict(0, 0, "unparsable judge output")
