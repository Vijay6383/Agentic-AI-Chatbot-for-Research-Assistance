"""The benchmark's scores, with every expected value worked out by hand."""

from math import log2

import pytest

from benchmarks.metrics import mrr_at, ndcg_at, percentile, recall_at


def test_ndcg_discounts_each_place_by_the_logarithm_of_its_rank():
    # Found at places 1 and 3: 1/log2(2) + 1/log2(4) = 1.5. Best order, places 1 and 2:
    # 1 + 1/log2(3) = 1.6309297... So 1.5 / 1.6309297 = 0.9197207...
    assert ndcg_at(["a", "x", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(0.9197208)


def test_ndcg_uses_the_grade_itself_as_the_gain_as_trec_eval_does():
    # b (grade 1) before a (grade 2): 1 + 2/log2(3) = 2.2618595. Best: 2 + 1/log2(3) = 2.6309298.
    # An exponential gain (2**grade - 1) would give 0.7967 instead.
    assert ndcg_at(["b", "a"], {"a": 2, "b": 1}, 10) == pytest.approx(0.8597187)


def test_ndcg_gives_nothing_for_a_grade_of_zero():
    assert ndcg_at(["a", "b"], {"a": 0, "b": 1}, 10) == pytest.approx(1 / log2(3))


def test_ndcg_looks_at_the_first_k_places_only_also_for_the_best_order():
    assert ndcg_at(["x", "y", "a"], {"a": 1}, 2) == 0.0
    assert ndcg_at(["a"], {"a": 1, "b": 1, "c": 1}, 1) == 1.0


@pytest.mark.parametrize("metric", [ndcg_at, recall_at, mrr_at])
def test_a_question_with_no_relevant_result_found_counts_as_zero(metric):
    assert metric(["x", "y"], {"a": 1}, 10) == 0.0
    assert metric([], {"a": 1}, 10) == 0.0


@pytest.mark.parametrize("metric", [ndcg_at, recall_at, mrr_at])
def test_a_question_without_any_relevant_document_is_refused_not_scored(metric):
    with pytest.raises(ValueError, match="relevant"):
        metric(["a"], {"a": 0}, 10)


def test_recall_is_the_share_of_the_relevant_documents_among_the_first_k():
    # Relevant (grade 1 or more): a, b, d. The first three places hold b and a.
    assert recall_at(["b", "c", "a", "d"], {"a": 2, "b": 1, "c": 0, "d": 1}, 3) == pytest.approx(
        2 / 3
    )


def test_mrr_is_one_over_the_place_of_the_first_relevant_document():
    assert mrr_at(["x", "y", "a", "b"], {"a": 1, "b": 2}, 10) == pytest.approx(1 / 3)
    assert mrr_at(["x", "y", "a"], {"a": 1}, 2) == 0.0
    assert mrr_at(["c", "a"], {"a": 1, "c": 0}, 10) == 0.5


def test_a_document_that_is_listed_twice_counts_once_at_its_first_place():
    assert ndcg_at(["a", "a", "b"], {"a": 1, "b": 1}, 10) == 1.0
    assert recall_at(["a", "a", "b"], {"a": 1, "b": 1}, 2) == 1.0
    assert mrr_at(["x", "x", "a"], {"a": 1}, 10) == 0.5


def test_percentile_is_the_nearest_rank():
    assert percentile(list(range(20, 0, -1)), 95) == 19
    assert percentile(list(range(1, 11)), 95) == 10
    assert percentile([5.0], 95) == 5.0
