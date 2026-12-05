import pytest

from orbitdocs.retrieval.fusion import reciprocal_rank_fusion


def test_documents_ranked_high_in_both_lists_win():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 2, 9]])
    assert {doc for doc, _ in fused[:2]} == {2, 3}


def test_scores_follow_the_rrf_formula():
    fused = dict(reciprocal_rank_fusion([[7], [7]], k=60))
    assert fused[7] == pytest.approx(2 / 61)


def test_a_document_in_one_list_still_appears():
    assert {doc for doc, _ in reciprocal_rank_fusion([[1], [2]])} == {1, 2}


def test_ties_break_by_first_appearance():
    fused = reciprocal_rank_fusion([[5], [6]])
    assert [doc for doc, _ in fused] == [5, 6]


def test_weights_shift_the_outcome():
    plain = reciprocal_rank_fusion([[1], [2]])
    weighted = reciprocal_rank_fusion([[1], [2]], weights=[1.0, 3.0])
    assert plain[0][0] == 1 and weighted[0][0] == 2


def test_weight_count_must_match():
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])


def test_empty_input():
    assert reciprocal_rank_fusion([]) == []
