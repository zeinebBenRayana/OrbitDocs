import pytest
from fastapi.testclient import TestClient

from orbitdocs.api.app import create_app
from orbitdocs.config import Settings
from orbitdocs.generation.gate import EvidenceGate
from orbitdocs.generation.service import RAGService
from orbitdocs.indexing.embedders import HashingEmbedder
from orbitdocs.indexing.store import build_index
from orbitdocs.llm.base import LLMError
from orbitdocs.llm.budget import BudgetExceededError
from orbitdocs.llm.fake import FakeLLM
from orbitdocs.retrieval.pipeline import RetrievalConfig, Retriever
from orbitdocs.retrieval.rerankers import LexicalReranker
from tests.helpers import make_chunk
from tests.workspace import MASS, make_workspace


@pytest.fixture
def client(service, tmp_path):
    make_workspace(tmp_path)
    settings = Settings(_env_file=None, root=tmp_path)
    with TestClient(create_app(service, settings)) as c:
        yield c


def test_health_describes_the_deployment(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] == 8
    assert {d["id"]: d["passages"] for d in body["documents"]} == {
        "cds": 3,
        "cubesat101": 2,
        "soa": 3,
    }
    assert body["embedding_model"].startswith("hashing") and body["generator_model"] == "fake-llm"


def test_ask_returns_answer_citations_and_numbered_passages(client):
    body = client.post("/ask", json={"question": "maximum mass of a 3U CubeSat"}).json()
    assert body["status"] == "answered"
    assert "[C1]" in body["answer"]
    assert body["citations"][0]["page_label"] == "p. 12"
    assert [p["marker"] for p in body["passages"]] == ["C1", "C2", "C3"]
    assert body["usage"]["prompt_tokens"] > 0 and "total" in body["timings_ms"]


def test_search_modes(client):
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        response = client.post("/search", json={"query": "star trackers", "k": 2, "mode": mode})
        body = response.json()
        assert response.status_code == 200 and len(body["passages"]) <= 2
        assert all(p["marker"] is None for p in body["passages"])


def test_request_validation(client):
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/search", json={"query": "ok", "k": 99}).status_code == 422
    assert client.post("/search", json={"query": "ok", "mode": "magic"}).status_code == 422


@pytest.mark.parametrize(
    ("error", "status"),
    [(BudgetExceededError("cap reached"), 429), (LLMError("provider down"), 502)],
)
def test_llm_failures_map_to_clear_status_codes(retriever, tmp_path, error, status):
    def fail(request):
        raise error

    app = create_app(RAGService(retriever, FakeLLM(fail)), Settings(_env_file=None, root=tmp_path))
    with TestClient(app) as c:
        response = c.post("/ask", json={"question": "star trackers"})
    assert response.status_code == status and error.args[0] in response.json()["detail"]


def test_without_a_language_model_ask_is_unavailable_but_search_works(retriever, tmp_path):
    app = create_app(RAGService(retriever, None), Settings(_env_file=None, root=tmp_path))
    with TestClient(app) as c:
        assert c.get("/health").json()["generator_model"] is None
        assert c.post("/ask", json={"question": "star trackers"}).status_code == 503
        assert c.post("/search", json={"query": "star trackers"}).status_code == 200


def test_page_preview_renders_a_png_and_rejects_bad_requests(client):
    response = client.get("/pages/t/2.png")
    assert response.status_code == 200 and response.content.startswith(b"\x89PNG")
    assert client.get("/pages/t/99.png").status_code == 404
    assert client.get("/pages/unknown/1.png").status_code == 404


def test_web_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200 and "OrbitDocs" in response.text


@pytest.fixture
def pdf_client(tmp_path):
    """A service whose only passage really is on page 3 of the workspace PDF."""
    make_workspace(tmp_path)
    chunk = make_chunk(1, MASS, doc="t", title="Test Handbook", pages=(3,))
    embedder = HashingEmbedder(256)
    bundle = build_index([chunk], embedder, tmp_path / "index")
    retriever = Retriever(bundle, embedder, LexicalReranker(), RetrievalConfig(k_final=1))
    answer = "A 3U CubeSat shall not exceed 6.00 kg. [C1]"
    service = RAGService(retriever, FakeLLM(lambda _request: answer), EvidenceGate())
    with TestClient(create_app(service, Settings(_env_file=None, root=tmp_path))) as c:
        yield c, tmp_path


def test_ask_attaches_the_sentences_that_cite_each_passage(pdf_client):
    client, _ = pdf_client
    body = client.post("/ask", json={"question": "maximum mass of a 3U CubeSat"}).json()
    assert body["passages"][0]["claims"] == ["A 3U CubeSat shall not exceed 6.00 kg."]
    only = client.post("/search", json={"query": "maximum mass", "k": 1}).json()
    assert only["passages"][0]["claims"] == []


def test_highlights_locate_the_passage_and_the_cited_clause(pdf_client):
    client, _ = pdf_client
    response = client.get(
        "/highlights/t-0001", params={"claim": "A 3U CubeSat shall not exceed 6.00 kg."}
    )
    body = response.json()
    assert response.status_code == 200 and body["approximate"] is False
    page = body["pages"][0]
    assert page["page"] == 3 and len(page["passage"]) >= 3 and page["focus"]
    assert all(len(box) == 4 and min(box) >= 0 and max(box) <= 1 for box in page["passage"])
    plain = client.get("/highlights/t-0001").json()
    assert plain["pages"][0]["passage"] and plain["pages"][0]["focus"] == []


def test_highlights_reject_unknown_passages_and_missing_pdfs(pdf_client):
    client, root = pdf_client
    assert client.get("/highlights/nope").status_code == 404
    (root / "data" / "raw" / "t.pdf").unlink()
    assert client.get("/highlights/t-0001").status_code == 404
