"""Running the evaluation: retrieval quality, end-to-end answers, ablations and calibration."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, replace

from orbitdocs.evaluation import metrics as m
from orbitdocs.evaluation.dataset import Question
from orbitdocs.evaluation.judge import Judge, JudgeVerdict
from orbitdocs.generation.citations import strip_markers
from orbitdocs.generation.gate import Calibration, calibrate_threshold
from orbitdocs.generation.service import RAGService
from orbitdocs.llm.pricing import ModelPrice
from orbitdocs.retrieval.pipeline import RetrievalConfig, Retriever
from orbitdocs.types import AnswerStatus

DEFAULT_KS = (1, 3, 5, 10)


# =========================================================================================
# Retrieval evaluation (no LLM, no cost)
# =========================================================================================


@dataclass(slots=True)
class RetrievalRow:
    qid: str
    qtype: str
    answerable: bool
    split: str
    ranked: list[str]  # chunk ids, best first
    hit: dict[int, float]
    recall: dict[int, float]
    rr: float
    ndcg10: float
    relevance: float | None
    timings_ms: dict[str, float]


@dataclass(slots=True)
class RetrievalSummary:
    label: str
    config: RetrievalConfig
    n_answerable: int
    n_unanswerable: int
    hit_at: dict[int, float]
    recall_at: dict[int, float]
    mrr: float
    ndcg_at_10: float
    latency_ms: dict[str, dict[str, float]]  # stage -> {"p50":..., "p95":...}
    by_type: dict[str, dict[str, float]]
    rows: list[RetrievalRow] = field(default_factory=list)


def evaluate_retrieval(
    retriever: Retriever,
    questions: list[Question],
    config: RetrievalConfig,
    label: str | None = None,
    ks: tuple[int, ...] = DEFAULT_KS,
    warmup: bool = True,
) -> RetrievalSummary:
    """Score one retrieval configuration on every question (gold is page-level)."""
    cfg = replace(config, k_final=max(*ks, config.k_final))
    if warmup and questions:
        retriever.retrieve(questions[0].question, cfg)  # load models / warm caches, untimed

    rows: list[RetrievalRow] = []
    for q in questions:
        # A cached query vector would make hybrid look as fast as BM25 alone, because the dense
        # variant evaluated just before it had already embedded the same question.
        retriever.clear_query_cache()
        result = retriever.retrieve(q.question, cfg)
        ranked = [h.chunk for h in result.hits]
        gold = list(q.gold)
        rows.append(
            RetrievalRow(
                qid=q.id,
                qtype=q.qtype,
                answerable=q.answerable,
                split=q.split,
                ranked=[c.chunk_id for c in ranked],
                hit={k: m.hit_at_k(ranked, gold, k) for k in ks} if q.answerable else {},
                recall={k: m.recall_at_k(ranked, gold, k) for k in ks} if q.answerable else {},
                rr=m.reciprocal_rank(ranked, gold) if q.answerable else math.nan,
                ndcg10=m.ndcg_at_k(ranked, gold, 10) if q.answerable else math.nan,
                relevance=result.relevance,
                timings_ms=result.timings_ms,
            )
        )

    answerable = [r for r in rows if r.answerable]
    stages: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for stage, ms in r.timings_ms.items():
            stages[stage].append(ms)
    by_type: dict[str, dict[str, float]] = {}
    for qtype in sorted({r.qtype for r in answerable}):
        subset = [r for r in answerable if r.qtype == qtype]
        by_type[qtype] = {
            "n": float(len(subset)),
            "hit@5": m.mean(r.hit.get(5, math.nan) for r in subset),
            "mrr": m.mean(r.rr for r in subset),
        }
    return RetrievalSummary(
        label=label or config.label(),
        config=cfg,
        n_answerable=len(answerable),
        n_unanswerable=len(rows) - len(answerable),
        hit_at={k: m.mean(r.hit.get(k, math.nan) for r in answerable) for k in ks},
        recall_at={k: m.mean(r.recall.get(k, math.nan) for r in answerable) for k in ks},
        mrr=m.mean(r.rr for r in answerable),
        ndcg_at_10=m.mean(r.ndcg10 for r in answerable),
        latency_ms={
            stage: {"p50": m.percentile(v, 50), "p95": m.percentile(v, 95)}
            for stage, v in stages.items()
        },
        by_type=by_type,
        rows=rows,
    )


def standard_variants(
    base: RetrievalConfig, has_dense: bool, has_reranker: bool
) -> list[tuple[str, RetrievalConfig]]:
    """The ablation ladder: each variant adds one component to the previous one."""
    variants: list[tuple[str, RetrievalConfig]] = [
        ("bm25", replace(base, use_bm25=True, use_dense=False, use_rerank=False)),
    ]
    if has_dense:
        variants.append(("dense", replace(base, use_bm25=False, use_dense=True, use_rerank=False)))
        variants.append(
            ("hybrid (RRF)", replace(base, use_bm25=True, use_dense=True, use_rerank=False))
        )
    if has_reranker:
        variants.append(
            (
                "hybrid + rerank" if has_dense else "bm25 + rerank",
                replace(base, use_bm25=True, use_dense=has_dense, use_rerank=True),
            )
        )
    return variants


def rerank_depth_sweep(
    base: RetrievalConfig, depths: tuple[int, ...] = (10, 20, 30, 50)
) -> list[tuple[str, RetrievalConfig]]:
    return [(f"rerank depth {d}", replace(base, use_rerank=True, rerank_depth=d)) for d in depths]


def calibrate_gate_from_rows(rows: list[RetrievalRow], min_recall: float = 0.95) -> Calibration:
    """Pick the abstention threshold from top relevance scores of the two question groups."""
    pos = [r.relevance for r in rows if r.answerable and r.relevance is not None]
    neg = [r.relevance for r in rows if not r.answerable and r.relevance is not None]
    return calibrate_threshold(pos, neg, min_recall=min_recall)


# =========================================================================================
# End-to-end answer evaluation (calls the LLM; cached and budget-capped)
# =========================================================================================


@dataclass(slots=True)
class AnswerRow:
    qid: str
    qtype: str
    answerable: bool
    split: str
    status: str
    text: str
    cited_chunk_ids: list[str]
    warnings: list[str]
    relevance: float | None
    key_fact_recall: float
    correct: bool | None
    citation_precision: float
    citation_recall: float
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    llm_cached: bool
    judge: JudgeVerdict | None = None

    @property
    def abstained(self) -> bool:
        return self.status != AnswerStatus.ANSWERED.value


@dataclass(slots=True)
class AnswerSummary:
    n: int
    answer_correctness: float  # strict: every key fact present, and the system did answer
    key_fact_recall: float
    false_abstention_rate: float  # answerable questions the system refused
    abstention_precision: float
    abstention_recall: float
    abstention_f1: float
    citation_precision: float
    citation_recall: float
    clean_citation_rate: float  # answered questions whose validator reported no warnings
    gate_stops: int  # questions stopped before any LLM call
    latency_ms_p50: float
    latency_ms_p95: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    total_cost_usd: float | None
    judge_correctness: float
    judge_faithfulness: float
    by_type: dict[str, dict[str, float]]
    rows: list[AnswerRow] = field(default_factory=list)


def evaluate_answers(
    service: RAGService,
    questions: list[Question],
    config: RetrievalConfig | None = None,
    price: ModelPrice | None = None,
    judge: Judge | None = None,
    judge_limit: int | None = None,
) -> AnswerSummary:
    rows: list[AnswerRow] = []
    judged = 0
    for q in questions:
        answer = service.ask(q.question, config)
        cited = [
            h.chunk
            for h in answer.context
            if h.chunk.chunk_id in {c.chunk_id for c in answer.citations}
        ]
        gold = list(q.gold)
        # Citation markers ("[C1]") are not part of the answer; stripped so "C1" can't match a fact.
        facts = (
            m.key_fact_recall(strip_markers(answer.text), q.key_facts) if q.answerable else math.nan
        )
        correct: bool | None = None
        if q.answerable:
            correct = (not answer.abstained) and (facts == 1.0 if not math.isnan(facts) else False)
        timings = answer.timings_ms
        gen_ms = timings.get("generate", 0.0)
        if answer.llm_cached and not gen_ms:
            gen_ms = 0.0
        usd = (
            price.cost(answer.usage)
            if price is not None and answer.usage.total
            else (0.0 if price is not None else None)
        )
        row = AnswerRow(
            qid=q.id,
            qtype=q.qtype,
            answerable=q.answerable,
            split=q.split,
            status=answer.status.value,
            text=answer.text,
            cited_chunk_ids=[c.chunk_id for c in answer.citations],
            warnings=answer.warnings,
            relevance=answer.relevance,
            key_fact_recall=facts,
            correct=correct,
            citation_precision=m.citation_precision(cited, gold) if q.answerable else math.nan,
            citation_recall=m.citation_recall(cited, gold)
            if q.answerable and not answer.abstained
            else math.nan,
            latency_ms=timings.get("total", 0.0),
            prompt_tokens=answer.usage.prompt_tokens,
            completion_tokens=answer.usage.completion_tokens,
            cost_usd=usd,
            llm_cached=answer.llm_cached,
        )
        if (
            judge is not None
            and q.answerable
            and not answer.abstained
            and (judge_limit is None or judged < judge_limit)
        ):
            row.judge = judge.judge(q.question, q.reference, answer.text, answer.context)
            judged += 1
        rows.append(row)
    return summarise_answers(rows)


def summarise_answers(rows: list[AnswerRow]) -> AnswerSummary:
    answerable = [r for r in rows if r.answerable]
    unanswerable = [r for r in rows if not r.answerable]
    answered = [r for r in answerable if not r.abstained]
    tp = sum(r.abstained for r in unanswerable)
    fp = sum(r.abstained for r in answerable)
    fn = sum(not r.abstained for r in unanswerable)
    precision, recall, f1 = m.precision_recall_f1(tp, fp, fn)
    judged = [r.judge for r in rows if r.judge is not None]
    costs = [r.cost_usd for r in rows if r.cost_usd is not None]
    by_type: dict[str, dict[str, float]] = {}
    for qtype in sorted({r.qtype for r in rows}):
        subset = [r for r in rows if r.qtype == qtype]
        if qtype == "unanswerable":
            by_type[qtype] = {
                "n": float(len(subset)),
                "abstained": m.mean(float(r.abstained) for r in subset),
            }
        else:
            by_type[qtype] = {
                "n": float(len(subset)),
                "correct": m.mean(float(bool(r.correct)) for r in subset),
                "key_fact_recall": m.mean(r.key_fact_recall for r in subset),
            }
    return AnswerSummary(
        n=len(rows),
        answer_correctness=m.mean(float(bool(r.correct)) for r in answerable),
        key_fact_recall=m.mean(r.key_fact_recall for r in answerable),
        false_abstention_rate=m.mean(float(r.abstained) for r in answerable),
        abstention_precision=precision,
        abstention_recall=recall,
        abstention_f1=f1,
        citation_precision=m.mean(r.citation_precision for r in answered),
        citation_recall=m.mean(r.citation_recall for r in answered),
        clean_citation_rate=m.mean(float(not r.warnings) for r in rows if not r.abstained),
        gate_stops=sum(r.status == AnswerStatus.ABSTAINED_NO_EVIDENCE.value for r in rows),
        latency_ms_p50=m.percentile([r.latency_ms for r in rows], 50),
        latency_ms_p95=m.percentile([r.latency_ms for r in rows], 95),
        mean_prompt_tokens=m.mean(float(r.prompt_tokens) for r in rows),
        mean_completion_tokens=m.mean(float(r.completion_tokens) for r in rows),
        total_cost_usd=sum(costs) if costs else None,
        judge_correctness=m.mean(j.correctness / 2 for j in judged) if judged else math.nan,
        judge_faithfulness=m.mean(j.faithfulness / 2 for j in judged) if judged else math.nan,
        by_type=by_type,
        rows=rows,
    )
