import pytest

from orbitdocs.generation.gate import EvidenceGate
from orbitdocs.generation.service import MODEL_ABSTAIN_TEXT, NO_EVIDENCE_TEXT, RAGService
from orbitdocs.llm.fake import FakeLLM
from orbitdocs.types import AnswerStatus


def test_grounded_answer_is_cited_and_clean(service):
    answer = service.ask("Remove Before Flight RBF pin")
    assert answer.status is AnswerStatus.ANSWERED
    assert answer.citations and answer.citations[0].marker == "C1"
    assert answer.citations[0].page_label == "p. 18"
    assert answer.warnings == []
    assert answer.usage.total > 0 and not answer.llm_cached
    assert {"generate", "validate", "total"} <= set(answer.timings_ms)


def test_model_can_abstain(retriever):
    llm = FakeLLM(lambda request: "INSUFFICIENT_EVIDENCE")
    answer = RAGService(retriever, llm).ask("anything at all")
    assert answer.status is AnswerStatus.ABSTAINED_MODEL
    assert answer.text == MODEL_ABSTAIN_TEXT and answer.citations == []
    assert answer.usage.total > 0  # the call was made, and is accounted for


def test_gate_stops_weak_evidence_before_any_llm_call(retriever):
    signal = retriever.retrieve("zebra crossing").signal
    llm = FakeLLM()
    gate = EvidenceGate(threshold=0.99, signal=signal)
    answer = RAGService(retriever, llm, gate).ask("zebra crossing")
    assert answer.status is AnswerStatus.ABSTAINED_NO_EVIDENCE
    assert answer.text == NO_EVIDENCE_TEXT
    assert llm.calls == 0 and answer.usage.total == 0
    assert answer.context  # the nearest passages are still offered to the user


def test_strong_evidence_passes_the_gate(retriever):
    signal = retriever.retrieve("star trackers attitude").signal
    llm = FakeLLM()
    answer = RAGService(retriever, llm, EvidenceGate(0.0, signal)).ask("star trackers attitude")
    assert answer.status is AnswerStatus.ANSWERED and llm.calls == 1


def test_unsupported_claims_become_warnings_not_silent_answers(retriever):
    llm = FakeLLM(lambda request: "A 3U CubeSat weighs 9.5 kg [C1]. It also needs a heater [C9].")
    answer = RAGService(retriever, llm).ask("maximum mass of a 3U CubeSat")
    assert answer.status is AnswerStatus.ANSWERED
    assert any("9.5" in w for w in answer.warnings)
    assert any("C9" in w for w in answer.warnings)


def test_prompt_contains_numbered_passages_with_pages(retriever):
    seen = []

    def spy(request):
        seen.append(request.messages[-1].content)
        return "INSUFFICIENT_EVIDENCE"

    RAGService(retriever, FakeLLM(spy)).ask("maximum mass of a 3U CubeSat")
    assert "[C1] CDS > 2. Specification (p. 12)" in seen[0]


def test_context_respects_the_character_budget(retriever):
    service = RAGService(retriever, FakeLLM(), max_context_chars=10)
    assert len(service.ask("reaction wheels").context) == 1


def test_search_only_service_works_without_an_llm(retriever):
    service = RAGService(retriever, None)
    assert service.search("star trackers").hits
    with pytest.raises(RuntimeError, match="No LLM"):
        service.ask("star trackers")
