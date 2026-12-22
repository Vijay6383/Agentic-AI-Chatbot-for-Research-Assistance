"""Merging ranked lists with Reciprocal Rank Fusion.

The app does this itself: Qdrant's own fusion does not say where a result stood in each list.
"""

from uuid import UUID


def fuse(rankings: list[list[UUID]], k: int = 60) -> list[tuple[UUID, float]]:
    """Every ID of the lists with its score, best first. The score is the sum of 1 / (k + rank)
    over the lists that hold the ID, rank 1 being the first. Equal scores are ordered by ID, so
    they always come out the same way."""
    scores: dict[UUID, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda scored: (-scored[1], str(scored[0])))
