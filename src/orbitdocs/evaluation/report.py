"""Rendering evaluation results as JSON and Markdown."""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

from orbitdocs.evaluation.dataset import Question
from orbitdocs.evaluation.runner import AnswerSummary, RetrievalSummary


def _clean(value: Any) -> Any:
    """Make dataclasses JSON-safe: NaN becomes null, dataclasses become dicts."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _clean(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "value") and not isinstance(value, (str, int, float, bool)):
        return value.value  # enums
    return value


def _pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.1f}%"


def _num(x: float, digits: int = 3) -> str:
    return "n/a" if math.isnan(x) else f"{x:.{digits}f}"


def _ms(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{x:.0f}"


def retrieval_table(summaries: list[RetrievalSummary]) -> str:
    ks = sorted(next(iter(summaries)).hit_at) if summaries else []
    header = [
        "Variant",
        *[f"Hit@{k}" for k in ks],
        "Recall@5",
        "MRR",
        "nDCG@10",
        "p50 ms",
        "p95 ms",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for s in summaries:
        total = s.latency_ms.get("total", {})
        cells = [
            s.label,
            *[_pct(s.hit_at[k]) for k in ks],
            _pct(s.recall_at.get(5, math.nan)),
            _num(s.mrr),
            _num(s.ndcg_at_10),
            _ms(total.get("p50", math.nan)),
            _ms(total.get("p95", math.nan)),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def stage_latency_table(summary: RetrievalSummary) -> str:
    lines = ["| Stage | p50 ms | p95 ms |", "|---|---|---|"]
    for stage, values in sorted(summary.latency_ms.items()):
        lines.append(f"| {stage} | {_ms(values['p50'])} | {_ms(values['p95'])} |")
    return "\n".join(lines)


def by_type_table(summary: RetrievalSummary) -> str:
    lines = ["| Question type | n | Hit@5 | MRR |", "|---|---|---|---|"]
    for qtype, values in summary.by_type.items():
        lines.append(
            f"| {qtype} | {int(values['n'])} | {_pct(values['hit@5'])} | {_num(values['mrr'])} |"
        )
    return "\n".join(lines)


def _cell(text: str, limit: int) -> str:
    flat = " ".join(text.split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def failures_table(summary: AnswerSummary, questions: list[Question]) -> str:
    """Every question the system got wrong, for error analysis."""
    text_of = {q.id: q.question for q in questions}
    lines = ["| Id | Type | What went wrong | Question | System answer |", "|---|---|---|---|---|"]
    for r in summary.rows:
        if r.answerable and r.correct:
            continue
        if not r.answerable and r.abstained:
            continue
        if r.answerable and r.abstained:
            problem = f"refused ({r.status})"
        elif r.answerable:
            problem = f"missing key facts ({_pct(r.key_fact_recall)} recalled)"
        else:
            problem = "answered an unanswerable question"
        lines.append(
            f"| {r.qid} | {r.qtype} | {problem} | {_cell(text_of.get(r.qid, ''), 90)} "
            f"| {_cell(r.text, 140)} |"
        )
    if len(lines) == 2:
        return "No failures."
    return "\n".join(lines)


def answer_report(summary: AnswerSummary) -> str:
    cost = (
        "n/a (no price configured)"
        if summary.total_cost_usd is None
        else f"${summary.total_cost_usd:.4f}"
    )
    rows = [
        ("Questions", str(summary.n)),
        ("Answer correctness (all key facts present)", _pct(summary.answer_correctness)),
        ("Mean key-fact recall", _pct(summary.key_fact_recall)),
        ("False abstention rate (answerable but refused)", _pct(summary.false_abstention_rate)),
        (
            "Abstention precision / recall / F1",
            " / ".join(
                _pct(x)
                for x in (
                    summary.abstention_precision,
                    summary.abstention_recall,
                    summary.abstention_f1,
                )
            ),
        ),
        ("Citation precision (cited pages are gold pages)", _pct(summary.citation_precision)),
        ("Citation recall (gold pages are cited)", _pct(summary.citation_recall)),
        ("Answers with a clean citation check", _pct(summary.clean_citation_rate)),
        ("Questions stopped by the evidence gate (no LLM call)", str(summary.gate_stops)),
        (
            "Latency p50 / p95 (ms)",
            f"{_ms(summary.latency_ms_p50)} / {_ms(summary.latency_ms_p95)}",
        ),
        (
            "Mean tokens per question (prompt / completion)",
            f"{summary.mean_prompt_tokens:.0f} / {summary.mean_completion_tokens:.0f}",
        ),
        ("Total LLM cost of this run", cost),
        (
            "Judge correctness / faithfulness (sampled)",
            f"{_pct(summary.judge_correctness)} / {_pct(summary.judge_faithfulness)}",
        ),
    ]
    lines = ["| Metric | Value |", "|---|---|", *[f"| {k} | {v} |" for k, v in rows]]
    lines += ["", "| Question type | n | Result |", "|---|---|---|"]
    for qtype, values in summary.by_type.items():
        if qtype == "unanswerable":
            result = f"abstained {_pct(values['abstained'])}"
        else:
            result = (
                f"correct {_pct(values['correct'])}, "
                f"key-fact recall {_pct(values['key_fact_recall'])}"
            )
        lines.append(f"| {qtype} | {int(values['n'])} | {result} |")
    return "\n".join(lines)


def write_results(directory: Path, name: str, payload: Any, markdown: str) -> tuple[Path, Path]:
    """Write ``<name>.json`` and ``<name>.md`` into ``directory`` (created if needed)."""
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{name}.json"
    md_path = directory / f"{name}.md"
    json_path.write_text(
        json.dumps(_clean(payload), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    stamp = time.strftime("%Y-%m-%d %H:%M")
    md_path.write_text(f"<!-- generated {stamp} -->\n\n{markdown}\n", encoding="utf-8")
    return json_path, md_path
