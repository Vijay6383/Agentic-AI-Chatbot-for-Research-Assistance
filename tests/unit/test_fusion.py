"""Reciprocal Rank Fusion, checked against numbers worked out by hand."""

from uuid import UUID

import pytest

from research_assistant.search.fusion import fuse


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
