import json

import pytest
from typer.testing import CliRunner

from orbitdocs import cli
from orbitdocs.config import Settings
from orbitdocs.factory import build_retriever
from orbitdocs.generation.gate import EvidenceGate
from orbitdocs.generation.service import RAGService
from orbitdocs.llm.fake import FakeLLM
from tests.workspace import GOLDEN, make_workspace

runner = CliRunner()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A tiny project on disk, offline models, current directory set to it."""
    make_workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ORBITDOCS_EMBEDDING_MODEL", "hashing-256")
    monkeypatch.setenv("ORBITDOCS_RERANKER_MODEL", "lexical")
    return tmp_path


@pytest.fixture
def built(project):
    result = runner.invoke(cli.app, ["build"])
    assert result.exit_code == 0, result.output
    return project


def invoke(*args):
    return runner.invoke(cli.app, list(args))


def fake_service(monkeypatch, responder=None):
    """Make `ask` and `eval answers` use a scripted model instead of OpenAI."""

    def build(settings, *args, **kwargs):
        retriever = build_retriever(settings)
        llm = FakeLLM(responder) if responder else FakeLLM()
        return RAGService(retriever, llm, EvidenceGate())

    monkeypatch.setattr(cli, "build_service", build)


def test_help_lists_the_commands():
    result = invoke("--help")
    assert result.exit_code == 0
    for name in ("ingest", "index", "build", "search", "ask", "serve", "doctor", "eval"):
        assert name in result.output


def test_build_writes_chunks_and_indexes(built):
    assert (built / "data" / "processed" / "chunks.jsonl").exists()
    assert (built / "data" / "index" / "index_meta.json").exists()
    report = json.loads((built / "data" / "processed" / "ingest_report.json").read_text())
    assert report["documents"][0]["doc_id"] == "t"


def test_ingest_without_pdfs_explains_what_to_do(project):
    (project / "data" / "raw" / "t.pdf").unlink()
    result = invoke("ingest")
    assert result.exit_code == 1 and "No documents could be ingested" in result.output


def test_search_shows_source_page_and_section(built):
    result = invoke("search", "maximum mass of a 3U CubeSat", "-k", "2")
    assert result.exit_code == 0
    assert "Test" in result.output and "p. 3" in result.output and "2 Mechanical" in result.output


def test_search_rejects_an_unknown_mode(built):
    result = invoke("search", "mass", "--mode", "magic")
    assert result.exit_code == 1 and "Unknown mode" in result.output


def test_search_before_build_points_to_the_fix(project):
    result = invoke("search", "mass")
    assert result.exit_code == 1 and "orbitdocs ingest" in result.output


def test_chunks_command_filters_by_page(built):
    result = invoke("chunks", "--doc", "t", "--page", "4")
    assert result.exit_code == 0 and "Remove Before Flight" in result.output
    assert "passages" in result.output


def test_ask_without_a_configured_model_gives_a_clear_error(built):
    result = invoke("ask", "What is the maximum mass of a 3U CubeSat?")
    assert result.exit_code == 1 and "ORBITDOCS_LLM_MODEL" in result.output


def test_ask_prints_answer_sources_and_budget(built, monkeypatch):
    fake_service(monkeypatch)
    result = invoke("ask", "What is the maximum mass of a 3U CubeSat?")
    assert result.exit_code == 0, result.output
    assert "[C1]" in result.output and "Sources" in result.output
    assert "Budget used so far" in result.output


def test_doctor_reports_each_check_and_exits_zero_when_nothing_fails(built):
    result = invoke("doctor")
    assert result.exit_code == 0, result.output
    for text in ("PDFs", "Passages", "Index", "Abstention threshold", "Golden questions"):
        assert text in result.output


def test_doctor_fails_loudly_when_the_index_is_missing(project):
    result = invoke("doctor")
    assert result.exit_code == 1 and "FAIL" in result.output


def test_usage_and_models_without_a_key(built):
    assert "API calls so far: 0" in invoke("usage").output
    assert "OPENAI_API_KEY is not set" in invoke("models").output


def test_eval_validate_passes_and_fails(built):
    ok = invoke("eval", "validate")
    assert ok.exit_code == 0 and "Every gold quote" in ok.output
    bad = [{**GOLDEN[0], "gold": [{"doc": "t", "page": 1, "quote": "not in the pdf"}]}]
    (built / "eval" / "golden.jsonl").write_text(json.dumps(bad[0]) + "\n", encoding="utf-8")
    failed = invoke("eval", "validate")
    assert failed.exit_code == 1 and "quote not found" in failed.output


def test_eval_retrieval_writes_json_and_markdown(built):
    result = invoke("eval", "retrieval", "--sweep", "--depths", "3,6")
    assert result.exit_code == 0, result.output
    out = built / "eval" / "results"
    assert (out / "retrieval-all.md").exists()
    data = json.loads((out / "retrieval-all.json").read_text(encoding="utf-8"))
    assert [v["label"] for v in data][:2] == ["bm25", "dense"]
    assert "rerank depth 3" in (out / "retrieval-all.md").read_text(encoding="utf-8")


def test_eval_calibrate_saves_a_gate_that_ask_then_uses(built):
    result = invoke("eval", "calibrate", "--split", "all", "--min-recall", "1.0")
    assert result.exit_code == 0, result.output
    gate = json.loads((built / "data" / "index" / "gate.json").read_text(encoding="utf-8"))
    assert gate["signal"] == "rerank:lexical" and gate["threshold"] is not None
    assert "Abstention threshold" in invoke("doctor").output


def test_eval_answers_asks_for_confirmation_then_writes_the_report(built, monkeypatch):
    fake_service(monkeypatch)
    declined = runner.invoke(cli.app, ["eval", "answers", "--split", "all"], input="n\n")
    assert declined.exit_code == 0 and "Worst case" in declined.output
    assert not (built / "eval" / "results").exists()

    result = invoke("eval", "answers", "--split", "all", "--yes")
    assert result.exit_code == 0, result.output
    report = (built / "eval" / "results" / "answers-all.md").read_text(encoding="utf-8")
    assert "Answer correctness" in report and "## Failures" in report


def test_settings_resolve_relative_paths_against_the_root(tmp_path):
    settings = Settings(_env_file=None, root=tmp_path)
    assert settings.chunks_path == tmp_path / "data" / "processed" / "chunks.jsonl"
    assert settings.gate_path == tmp_path / "data" / "index" / "gate.json"
