"""Merging ranked lists with Reciprocal Rank Fusion, and letting the reranking model vote.

The app does this itself: Qdrant's own fusion does not say where a result stood in each list.
"""

from fractions import Fraction
from uuid import UUID

# How the reranking model's order is merged with the two searches' (``vote``). Alone, the model made
# the order worse on claims; as one vote of three it does not. k = 60, the value of the merging
# above, was left out because exact codes drop out of the first 6 with it. The weight was decided on
# practice questions: counting twice keeps more exact codes in first place, but scored lower on
# claims. The numbers are in benchmarks/README.md.
VOTE_K = 10
RERANKER_VOTES = 1


def fuse(rankings: list[list[UUID]], k: int = 60) -> list[tuple[UUID, float]]:
    """Every ID of the lists with its score, best first. The score is the sum of 1 / (k + rank)
    over the lists that hold the ID, rank 1 being the first. Equal scores are ordered by ID, so
    they always come out the same way."""
    scores: dict[UUID, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda scored: (-scored[1], str(scored[0])))


def vote(
    meaning: int | None,
    keyword: int | None,
    reranked: int | None,
    *,
    k: int = VOTE_K,
    reranker_votes: int = RERANKER_VOTES,
) -> Fraction:
    """What a chunk scores from its places (1 is best) in the meaning search, the keyword search
    and the reranking model's order: 1 / (k + place) from each search and ``reranker_votes`` times
    that from the model. A list that does not hold the chunk adds nothing. A fraction, so that
    sums that are equal are equal."""
    votes = ((1, meaning), (1, keyword), (reranker_votes, reranked))
    return sum(
        (Fraction(count, k + place) for count, place in votes if place is not None), Fraction()
    )
