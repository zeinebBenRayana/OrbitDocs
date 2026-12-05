import json
from dataclasses import replace

import pytest

from orbitdocs.indexing.embedders import HashingEmbedder, create_embedder
from orbitdocs.indexing.store import IndexMismatchError, build_index, load_index
from orbitdocs.retrieval.pipeline import RetrievalConfig, Retriever, mode_config
from orbitdocs.retrieval.rerankers import LexicalReranker, create_reranker
from tests.helpers import tiny_corpus


def top_doc_page(result):
    chunk = result.hits[0].chunk
    return chunk.doc_id, chunk.pdf_pages[0]


def test_bm25_finds_an_exact_numeric_question(retriever):
    cfg = mode_config(retriever.config, "bm25", 3, False)
    result = retriever.retrieve("maximum mass of a 3U CubeSat", cfg)
    assert top_doc_page(result) == ("cds", 12)


def test_rare_acronym_is_found_by_keyword_search(retriever):
    cfg = mode_config(retriever.config, "bm25", 3, False)
    assert top_doc_page(retriever.retrieve("RBF pin", cfg)) == ("cds", 18)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_every_mode_returns_ranked_hits_with_timings(retriever, mode):
    result = retriever.retrieve(
        "reaction wheels attitude control", mode_config(retriever.config, mode, 3, True)
    )
    assert 1 <= len(result.hits) <= 3
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert "total" in result.timings_ms
    assert result.hits[0].chunk.doc_id == "soa"


def test_reranker_reports_relevance_and_signal(retriever):
    result = retriever.retrieve("lithium-ion batteries energy")
    assert result.signal == "rerank:lexical"
    assert result.relevance == result.hits[0].score


def test_without_reranker_relevance_is_dense_cosine(bundle):
    plain = Retriever(bundle, HashingEmbedder(256), None, RetrievalConfig(use_rerank=False))
    result = plain.retrieve("star trackers")
    assert result.signal.startswith("dense-cosine:")
    assert result.relevance is not None and -1.0 <= result.relevance <= 1.0


def test_keyword_only_index_has_no_relevance_signal(tmp_path):
    bundle = build_index(tiny_corpus(), None, tmp_path)
    retriever = Retriever(bundle, None, None, RetrievalConfig(use_dense=False, use_rerank=False))
    result = retriever.retrieve("star trackers")
    assert result.relevance is None and result.signal == "none"


def test_dense_retrieval_needs_an_embedder(bundle):
    with pytest.raises(ValueError, match="embedder"):
        Retriever(bundle, None, None, RetrievalConfig(use_dense=True))


def test_at_least_one_retriever_must_be_enabled(retriever):
    with pytest.raises(ValueError, match="use_bm25"):
        retriever.retrieve("x", RetrievalConfig(use_bm25=False, use_dense=False))


def test_query_vectors_are_cached(retriever):
    retriever.retrieve("star trackers")
    retriever.retrieve("star trackers")
    assert len(retriever._query_vectors) == 1


def test_query_cache_can_be_cleared(retriever):
    retriever.retrieve("star trackers")
    retriever.clear_query_cache()
    assert len(retriever._query_vectors) == 0


def test_index_round_trip_and_fingerprint_check(tmp_path):
    chunks = tiny_corpus()
    build_index(chunks, HashingEmbedder(64), tmp_path)
    loaded = load_index(tmp_path, chunks)
    assert loaded.dense is not None and loaded.dense.size == len(chunks)
    edited = replace(chunks[-1], text="different")
    with pytest.raises(IndexMismatchError, match="different chunks"):
        load_index(tmp_path, [*chunks[:-1], edited])


def test_index_from_another_tokenizer_version_is_rejected(tmp_path):
    chunks = tiny_corpus()
    build_index(chunks, None, tmp_path)
    meta_path = tmp_path / "index_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["tokenizer_version"] = 0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="tokenizer"):
        load_index(tmp_path, chunks)


def test_missing_index_has_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="orbitdocs build"):
        load_index(tmp_path / "none", tiny_corpus())


def test_cannot_index_nothing(tmp_path):
    with pytest.raises(ValueError, match="zero chunks"):
        build_index([], None, tmp_path)


def test_factories():
    assert isinstance(create_embedder("hashing-128"), HashingEmbedder)
    assert create_embedder("hashing-128").embed_query("x").shape == (128,)
    assert create_reranker("none") is None
    assert isinstance(create_reranker("lexical"), LexicalReranker)


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(128)
    a, b = emb.embed_query("mass of a 3U CubeSat"), emb.embed_query("mass of a 3U CubeSat")
    assert (a == b).all()
    assert abs(float((a * a).sum()) - 1.0) < 1e-5
