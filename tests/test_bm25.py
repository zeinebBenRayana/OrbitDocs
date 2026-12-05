import math

import numpy as np

from orbitdocs.indexing.bm25 import BM25Index


def build(docs: list[list[str]], **kwargs: float) -> BM25Index:
    return BM25Index.build(docs, **kwargs)


def test_score_matches_the_okapi_formula_by_hand():
    docs = [["a", "b", "b"], ["a", "c"], ["c", "c", "c", "d"]]
    index = build(docs, k1=1.2, b=0.75)
    n, df, avg = 3, 2, (3 + 2 + 4) / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    tf, length = 1, 2
    expected = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * length / avg))
    assert math.isclose(index.score(["a"])[1], expected, rel_tol=1e-6)


def test_rarer_terms_score_higher():
    index = build([["common", "rare"], ["common"], ["common"], ["common"]])
    scores = index.score(["common", "rare"])
    assert scores[0] > scores[1]


def test_term_frequency_saturates_and_length_normalises():
    index = build([["x"] * 5 + ["pad"] * 5, ["x"], ["x", "pad", "pad", "pad", "pad", "pad"]])
    scores = index.score(["x"])
    assert scores[1] > scores[2]  # same tf, shorter document wins


def test_unknown_terms_and_empty_queries_score_zero():
    index = build([["a"], ["b"]])
    assert not index.score(["zzz"]).any()
    assert index.search([], 5) == []


def test_search_returns_only_positive_scores_best_first():
    index = build([["a", "b"], ["b"], ["c"]])
    hits = index.search(["b"], 10)
    assert [doc for doc, _ in hits] == [1, 0]
    assert all(score > 0 for _, score in hits)


def test_duplicate_query_terms_do_not_double_count():
    index = build([["a", "b"], ["b"]])
    assert np.allclose(index.score(["b", "b", "b"]), index.score(["b"]))


def test_round_trip_through_disk(tmp_path):
    index = build([["alpha", "beta"], ["beta", "gamma"], ["gamma"]])
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    assert loaded.search(["beta"], 5) == index.search(["beta"], 5)
    assert loaded.n_docs == 3
