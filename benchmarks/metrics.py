"""Scores of one ranking, and the percentile of the search times.

``ranked`` holds document IDs, best first; one that is listed twice counts at its first place.
``relevant`` holds the judged documents of the question with their grades: 1 or more is
relevant, 0 is judged and not relevant. A question without any relevant document has no score
(it is not part of a test set), so it is refused.
"""

from math import ceil, log2


def ndcg_at(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Normalized discounted cumulative gain of the first ``k``, computed as trec_eval and
    pytrec_eval (which BEIR uses) do: the gain is the grade itself (linear, not 2**grade - 1)
    and place ``i`` is discounted by log2(i + 1). The best possible order scores 1."""
    _check(relevant)
    best = sorted((grade for grade in relevant.values() if grade > 0), reverse=True)
    found = [max(relevant.get(document, 0), 0) for document in _first(ranked, k)]
    return _discounted(found) / _discounted(best[:k])


def recall_at(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """The share of the relevant documents that are among the first ``k``."""
    wanted = _check(relevant)
    return len(wanted.intersection(_first(ranked, k))) / len(wanted)


def mrr_at(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """1 / the place of the first relevant document, or 0 when none is among the first ``k``."""
    wanted = _check(relevant)
    for place, document in enumerate(_first(ranked, k), start=1):
        if document in wanted:
            return 1 / place
    return 0.0


def percentile(values: list[float], percent: int) -> float:
    """The nearest rank: the smallest value that ``percent`` % of the values do not exceed."""
    return sorted(values)[ceil(len(values) * percent / 100) - 1]


def _check(relevant: dict[str, int]) -> set[str]:
    wanted = {document for document, grade in relevant.items() if grade > 0}
    if not wanted:
        raise ValueError("the question has no relevant document, so it has no score")
    return wanted


def _first(ranked: list[str], k: int) -> list[str]:
    return list(dict.fromkeys(ranked))[:k]


def _discounted(grades: list[int]) -> float:
    return sum(grade / log2(place + 1) for place, grade in enumerate(grades, start=1))
