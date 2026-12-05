import math

import pytest

from orbitdocs.evaluation import metrics as m
from orbitdocs.evaluation.dataset import GoldPassage
from tests.helpers import make_chunk

GOLD = [GoldPassage("cds", 12, "3U 6.00")]


def ranked(*pages: int):
    return [make_chunk(i, "x", pages=(p,)) for i, p in enumerate(pages, start=1)]


def test_hit_at_k_depends_on_rank():
    chunks = ranked(3, 4, 12)
    assert m.hit_at_k(chunks, GOLD, 2) == 0.0
    assert m.hit_at_k(chunks, GOLD, 3) == 1.0


def test_a_chunk_spanning_the_gold_page_counts():
    chunk = make_chunk(1, "x", pages=(11, 12))
    assert m.hit_at_k([chunk], GOLD, 1) == 1.0


def test_other_document_with_same_page_does_not_count():
    chunk = make_chunk(1, "x", doc="soa", pages=(12,))
    assert m.hit_at_k([chunk], GOLD, 1) == 0.0


def test_reciprocal_rank():
    assert m.reciprocal_rank(ranked(1, 2, 12), GOLD) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(ranked(1, 2), GOLD) == 0.0


def test_recall_counts_covered_gold_passages():
    gold = [GoldPassage("cds", 12), GoldPassage("cds", 13)]
    assert m.recall_at_k(ranked(12, 5), gold, 2) == 0.5
    assert math.isnan(m.recall_at_k(ranked(12), [], 1))


def test_ndcg_perfect_and_imperfect():
    gold = [GoldPassage("cds", 12), GoldPassage("cds", 13)]
    assert m.ndcg_at_k(ranked(12, 13, 1), gold, 3) == pytest.approx(1.0)
    worse = m.ndcg_at_k(ranked(1, 12, 13), gold, 3)
    assert 0 < worse < 1


def test_ndcg_never_exceeds_one_when_many_chunks_share_a_gold_page():
    gold = [GoldPassage("cds", 12)]
    assert m.ndcg_at_k(ranked(12, 12, 12, 12), gold, 4) == pytest.approx(1.0)
    assert m.ndcg_at_k(ranked(1, 12, 12), gold, 3) == pytest.approx(1 / math.log2(3))


def test_alternative_pages_satisfy_the_same_gold_passage():
    gold = [GoldPassage("cds", 12, "x", alternatives=(GoldPassage("cubesat101", 66, "y"),))]
    elsewhere = make_chunk(9, "x", doc="cubesat101", pages=(66,))
    assert m.hit_at_k([elsewhere], gold, 1) == 1.0
    assert m.recall_at_k([elsewhere], gold, 1) == 1.0
    assert m.ndcg_at_k([elsewhere, *ranked(12)], gold, 2) == pytest.approx(
        1.0
    )  # one passage, one gain
    assert m.citation_precision([elsewhere], gold) == 1.0


def test_citation_precision_and_recall():
    cited = ranked(12, 5)
    assert m.citation_precision(cited, GOLD) == 0.5
    assert m.citation_recall(cited, GOLD) == 1.0
    assert math.isnan(m.citation_precision([], GOLD))
    assert m.citation_recall([], GOLD) == 0.0


def test_fact_matching_ignores_case_spacing_and_trailing_zeros():
    assert m.contains_fact("The limit is 6.00 kg.", "6 kg")
    assert m.contains_fact("About 1,000 W", "1000 W")
    assert m.contains_fact("RBF  pin", "rbf pin")
    assert not m.contains_fact("The limit is 6 kg", "12 kg")


def test_fact_matching_respects_number_and_word_boundaries():
    assert not m.contains_fact("See clause 2.3.7 for details", "3")
    assert not m.contains_fact("A 16 kg payload", "6 kg")
    assert not m.contains_fact("Use the P-PODs.", "pod x")
    assert m.contains_fact("It weighs 6kg.", "6 kg")
    assert m.contains_fact("wait at least 30-minute periods", "30 minutes")
    assert m.contains_fact("clause 2.3.7 applies", "2.3.7")
    assert m.contains_fact("TML of 1.0 % and CVCM of 0.1 %", "0.1")


def test_fact_alternatives_are_separated_by_a_bar():
    assert m.contains_fact("at least three inhibits", "three|3 independent")
    assert m.contains_fact("3 independent inhibits", "three|3 independent")
    assert not m.contains_fact("two inhibits", "three|3 independent")


def test_key_fact_recall():
    assert m.key_fact_recall("6 kg and 10 cm", ["6 kg", "10 cm", "34 cm"]) == pytest.approx(2 / 3)
    assert math.isnan(m.key_fact_recall("anything", []))


def test_mean_ignores_nan():
    assert m.mean([1.0, math.nan, 3.0]) == 2.0
    assert math.isnan(m.mean([math.nan]))


def test_percentile_interpolates():
    assert m.percentile([10, 20, 30, 40], 50) == 25
    assert m.percentile([5], 95) == 5
    assert math.isnan(m.percentile([], 50))


def test_precision_recall_f1():
    p, r, f = m.precision_recall_f1(tp=8, fp=2, fn=8)
    assert (p, r) == (0.8, 0.5)
    assert f == pytest.approx(2 * 0.8 * 0.5 / 1.3)
    assert math.isnan(m.precision_recall_f1(0, 0, 0)[0])
