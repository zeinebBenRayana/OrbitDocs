import json
import math

import pytest

from orbitdocs.corpus.manifest import load_manifest
from orbitdocs.evaluation import report as rpt
from orbitdocs.evaluation.dataset import DatasetError, GoldPassage, Question, load_golden
from orbitdocs.evaluation.judge import parse_verdict
from orbitdocs.evaluation.runner import (
    calibrate_gate_from_rows,
    evaluate_answers,
    evaluate_retrieval,
    rerank_depth_sweep,
    standard_variants,
)
from orbitdocs.evaluation.validate import validate_golden
from orbitdocs.generation.gate import EvidenceGate
from orbitdocs.generation.service import RAGService
from orbitdocs.llm.fake import FakeLLM
from tests.workspace import GOLDEN, make_workspace


def write(path, rows):
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n")
    return path


# --- the golden set file ------------------------------------------------------------------
def test_golden_loading_and_split_filter(tmp_path):
    path = write(tmp_path / "g.jsonl", ["# a comment", "", *GOLDEN])
    assert [q.id for q in load_golden(path)] == ["t-001", "t-002", "t-003"]
    assert [q.id for q in load_golden(path, "test")] == ["t-002"]


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"type": "essay"}, "unknown type"),
        ({"gold": []}, "need at least one gold"),
        ({"split": "val"}, "split must be"),
        ({"answerable": False}, "contradicts|must not have gold"),
    ],
)
def test_golden_rejects_inconsistent_rows(tmp_path, patch, message):
    row = {**GOLDEN[0], **patch}
    with pytest.raises(DatasetError, match=message):
        load_golden(write(tmp_path / "g.jsonl", [row]))


def test_golden_rejects_duplicates_and_bad_json(tmp_path):
    with pytest.raises(DatasetError, match="duplicate"):
        load_golden(write(tmp_path / "g.jsonl", [GOLDEN[0], GOLDEN[0]]))
    with pytest.raises(DatasetError, match=":1:"):
        load_golden(write(tmp_path / "g.jsonl", ["{broken"]))
    with pytest.raises(DatasetError, match="not found"):
        load_golden(tmp_path / "missing.jsonl")


def test_unanswerable_question_must_not_have_gold(tmp_path):
    row = {**GOLDEN[2], "gold": [{"doc": "t", "page": 1, "quote": "x"}]}
    with pytest.raises(DatasetError, match="must not have gold"):
        load_golden(write(tmp_path / "g.jsonl", [row]))


# --- validating gold against the PDFs ----------------------------------------------------
def validate(tmp_path, rows):
    make_workspace(tmp_path, rows)
    questions = load_golden(tmp_path / "eval" / "golden.jsonl")
    specs = load_manifest(tmp_path / "config" / "corpus.toml")
    return validate_golden(questions, specs, tmp_path / "data" / "raw")


def test_a_correct_golden_set_validates(tmp_path):
    assert validate(tmp_path, GOLDEN) == []


def test_quote_on_the_wrong_page_is_caught(tmp_path):
    wrong = [{**GOLDEN[0], "gold": [{"doc": "t", "page": 2, "quote": "shall not exceed 6.00 kg"}]}]
    issues = validate(tmp_path, wrong)
    assert len(issues) == 1 and "quote not found" in issues[0].message


def test_page_beyond_the_document_and_unknown_document_are_caught(tmp_path):
    rows = [
        {**GOLDEN[0], "id": "a", "gold": [{"doc": "t", "page": 40, "quote": "x"}]},
        {**GOLDEN[0], "id": "b", "gold": [{"doc": "nope", "page": 1, "quote": "x"}]},
    ]
    messages = {i.question_id: i.message for i in validate(tmp_path, rows)}
    assert "no page 40" in messages["a"] and "unknown document" in messages["b"]


def test_an_unanswerable_question_whose_phrase_exists_is_caught(tmp_path):
    rows = [{**GOLDEN[2], "absent": ["Remove Before Flight"]}]
    issues = validate(tmp_path, rows)
    assert issues and "occurs in" in issues[0].message


def test_unanswerable_without_absent_phrases_is_caught(tmp_path):
    rows = [{**GOLDEN[2], "absent": []}]
    assert "no 'absent' phrases" in validate(tmp_path, rows)[0].message


# --- retrieval evaluation ----------------------------------------------------------------
def questions_for_tiny_corpus():
    return [
        Question(
            "q1", "maximum mass of a 3U CubeSat", "numeric", True, "dev", (GoldPassage("cds", 12),)
        ),
        Question(
            "q2", "Remove Before Flight RBF pin", "factual", True, "dev", (GoldPassage("cds", 18),)
        ),
        Question(
            "q3",
            "star trackers attitude catalogue",
            "factual",
            True,
            "test",
            (GoldPassage("soa", 215),),
        ),
        Question("q4", "warp drive propulsion", "unanswerable", False, "dev"),
    ]


def test_every_evaluated_query_pays_for_its_own_embedding(retriever, monkeypatch):
    questions = questions_for_tiny_corpus()
    calls: list[str] = []
    embed = retriever.embedder.embed_query
    monkeypatch.setattr(
        retriever.embedder, "embed_query", lambda text: calls.append(text) or embed(text)
    )
    config = retriever.config
    evaluate_retrieval(retriever, questions, config, warmup=False)
    evaluate_retrieval(
        retriever, questions, config, warmup=False
    )  # a second variant, same questions
    assert len(calls) == 2 * len(questions)


def test_retrieval_summary_scores_only_answerable_questions(retriever):
    summary = evaluate_retrieval(retriever, questions_for_tiny_corpus(), retriever.config)
    assert (summary.n_answerable, summary.n_unanswerable) == (3, 1)
    assert summary.hit_at[5] == 1.0 and summary.mrr > 0.8
    assert summary.latency_ms["total"]["p95"] >= summary.latency_ms["total"]["p50"]
    unanswerable = next(r for r in summary.rows if r.qid == "q4")
    assert math.isnan(unanswerable.rr) and unanswerable.relevance is not None


def test_ablation_ladder_adds_one_component_at_a_time(retriever):
    labels = [label for label, _ in standard_variants(retriever.config, True, True)]
    assert labels == ["bm25", "dense", "hybrid (RRF)", "hybrid + rerank"]
    assert [name for name, _ in standard_variants(retriever.config, False, False)] == ["bm25"]
    assert [c.rerank_depth for _, c in rerank_depth_sweep(retriever.config, (5, 9))] == [5, 9]


def test_calibration_from_rows_separates_answerable_from_unanswerable(retriever):
    summary = evaluate_retrieval(retriever, questions_for_tiny_corpus(), retriever.config)
    cal = calibrate_gate_from_rows(summary.rows, min_recall=1.0)
    assert cal.recall_answerable == 1.0 and cal.auc > 0.9


# --- answer evaluation ------------------------------------------------------------------
def scripted(answers):
    def respond(request):
        user = request.messages[-1].content
        for question, text in answers.items():
            if user.rstrip().endswith(f"Question: {question}"):
                return text
        return "INSUFFICIENT_EVIDENCE"

    return respond


def test_end_to_end_scoring(retriever):
    answers = {
        "maximum mass of a 3U CubeSat": "A 3U CubeSat is limited to 6.00 kg [C1].",
        "Remove Before Flight RBF pin": "It is a flight pin [C1].",
    }
    service = RAGService(retriever, FakeLLM(scripted(answers)), EvidenceGate())
    questions = [
        Question(
            "q1",
            "maximum mass of a 3U CubeSat",
            "numeric",
            True,
            "dev",
            (GoldPassage("cds", 12),),
            ("6 kg",),
        ),
        Question(
            "q2",
            "Remove Before Flight RBF pin",
            "factual",
            True,
            "dev",
            (GoldPassage("cds", 18),),
            ("pin removed after integration",),
        ),
        Question(
            "q3",
            "star trackers attitude catalogue",
            "factual",
            True,
            "dev",
            (GoldPassage("soa", 215),),
            ("star patterns",),
        ),
        Question("q4", "warp drive propulsion", "unanswerable", False, "dev"),
    ]
    summary = evaluate_answers(service, questions)
    rows = {r.qid: r for r in summary.rows}
    assert rows["q1"].correct is True and rows["q1"].citation_precision == 1.0
    assert rows["q2"].correct is False  # answered, but without the key fact
    assert rows["q3"].abstained and rows["q3"].correct is False  # refused an answerable question
    assert rows["q4"].abstained and rows["q4"].correct is None
    assert summary.answer_correctness == pytest.approx(1 / 3)
    assert summary.false_abstention_rate == pytest.approx(1 / 3)
    assert summary.abstention_recall == 1.0 and summary.abstention_precision == 0.5
    assert summary.by_type["unanswerable"]["abstained"] == 1.0


def test_gate_stops_are_counted_and_cost_nothing(retriever):
    signal = retriever.retrieve("warp drive").signal
    llm = FakeLLM()
    service = RAGService(retriever, llm, EvidenceGate(0.99, signal))
    summary = evaluate_answers(service, [Question("q", "warp drive", "unanswerable", False)])
    assert summary.gate_stops == 1 and llm.calls == 0 and summary.abstention_recall == 1.0


def test_judge_verdict_parsing_is_forgiving():
    verdict = parse_verdict(
        'Sure! ```json\n{"correctness": 2, "faithfulness": 1, "reason": "ok"}\n```'
    )
    assert (verdict.correctness, verdict.faithfulness) == (2, 1)
    assert parse_verdict('{"correctness": 9, "faithfulness": -3}').correctness == 2
    assert parse_verdict("no json at all").correctness == 0


# --- reports ----------------------------------------------------------------------------
def test_reports_render_and_serialise_nan_as_null(retriever, tmp_path):
    summary = evaluate_retrieval(
        retriever, questions_for_tiny_corpus(), retriever.config, label="x"
    )
    table = rpt.retrieval_table([summary])
    assert table.startswith("| Variant | Hit@1") and "| x |" in table
    assert "| numeric |" in rpt.by_type_table(summary) and "| total |" in rpt.stage_latency_table(
        summary
    )

    service = RAGService(retriever, FakeLLM(), EvidenceGate())
    questions = questions_for_tiny_corpus()
    answers = evaluate_answers(service, questions)
    assert "Answer correctness" in rpt.answer_report(answers)
    failures = rpt.failures_table(answers, questions)
    assert failures == "No failures." or failures.startswith("| Id |")

    json_path, md_path = rpt.write_results(tmp_path / "out", "r", answers, "# Title")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["n"] == 4 and data["judge_correctness"] is None
    assert "# Title" in md_path.read_text(encoding="utf-8")
