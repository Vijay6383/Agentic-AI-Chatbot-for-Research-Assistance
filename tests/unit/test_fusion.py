"""Reciprocal Rank Fusion, checked against numbers worked out by hand."""

from fractions import Fraction
from uuid import UUID

import pytest

from research_assistant.search.fusion import fuse, vote


def ids(count: int) -> list[UUID]:
    return [UUID(int=number + 1) for number in range(count)]


def test_fuse_matches_hand_calculation():
    a, b, c = ids(3)
    assert fuse([[a, b], [b, c]]) == [
        (b, pytest.approx(1 / 62 + 1 / 61)),
        (a, pytest.approx(1 / 61)),
        (c, pytest.approx(1 / 62)),
    ]


def test_fuse_takes_another_k():
    a, b = ids(2)
    assert fuse([[a, b]], k=0) == [(a, 1.0), (b, 0.5)]


def test_fuse_breaks_ties_the_same_way_every_time():
    a, b, c, d = ids(4)
    # Each pair has the same score: the order is by ID, whichever list named which first.
    for rankings in ([[b, d], [a, c]], [[a, c], [b, d]]):
        assert [item for item, _ in fuse(rankings)] == [a, b, c, d]


def test_fuse_of_nothing_is_nothing():
    assert fuse([]) == []
    assert fuse([[], []]) == []


def test_the_two_searches_and_the_reranker_have_one_vote_each():
    # k = 10: 1/(10 + 1) + 1/(10 + 4) + 1/(10 + 2)
    assert vote(1, 4, 2) == Fraction(1, 11) + Fraction(1, 14) + Fraction(1, 12)


def test_a_list_that_does_not_hold_the_chunk_adds_nothing():
    assert vote(None, 3, 1) == Fraction(1, 13) + Fraction(1, 11)
    assert vote(3, None, 1) == vote(None, 3, 1)
    assert vote(None, None, None) == 0


def test_votes_that_are_equal_as_fractions_compare_as_equal():
    """1/12 + 1/24 and 1/16 + 1/16 are both 1/8; as floating point numbers, added to a third
    share, such sums need not be equal."""
    assert vote(2, 14, 1) == vote(6, 6, 1)


def test_other_values_of_k_and_of_the_rerankers_votes_can_be_tried():
    assert vote(1, 2, 3, k=60, reranker_votes=2) == (
        Fraction(1, 61) + Fraction(1, 62) + Fraction(2, 63)
    )
