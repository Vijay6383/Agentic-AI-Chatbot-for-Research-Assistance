"""How the reranking model's order is best used, compared on practice questions.

    uv run python -m benchmarks.tune_ranking

The app's search runs once per question in the mode "hybrid_rerank"; every variant is then worked
out from the places each of the 20 results had after each stage. It asks all practice questions:
SciFact's training and NFCorpus's development questions, never a test question. Services as for
``run_search``.
"""

import argparse
import json
import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from qdrant_client import QdrantClient

from benchmarks import beir
from benchmarks.metrics import ndcg_at
from benchmarks.run_search import LIMIT, RESULTS, commit, hardware, indexed
from research_assistant.config import settings_or_exit
from research_assistant.search.embedder import Embedder
from research_assistant.search.fusion import RERANKER_VOTES, VOTE_K, vote
from research_assistant.search.qdrant import make_qdrant_client
from research_assistant.search.reranker import Reranker
from research_assistant.search.service import SearchService


@dataclass(frozen=True)
class Found:
    """One result of a search: its document and its places (1 is best)."""

    document: str
    meaning: int | None
    keyword: int | None
    fused: int
    reranked: int


def _vote_name(k: int, reranker_votes: int) -> str:
    times = "once" if reranker_votes == 1 else f"{reranker_votes} times"
    return f"vote, k = {k}, reranker counts {times}"


def _voted(k: int, reranker_votes: int) -> Callable[[Found], tuple[Any, ...]]:
    def key(f: Found) -> tuple[Any, ...]:
        score = vote(f.meaning, f.keyword, f.reranked, k=k, reranker_votes=reranker_votes)
        return (-score, f.fused)  # equal sums keep the merged order

    return key


# What each variant sorts the results by.
VARIANTS: dict[str, Callable[[Found], tuple[Any, ...]]] = {
    "hybrid": lambda f: (f.fused,),
    "reranker alone": lambda f: (f.reranked,),
    **{_vote_name(k, n): _voted(k, n) for k in (60, 10) for n in (1, 2)},
}
CHOSEN = _vote_name(VOTE_K, RERANKER_VOTES)  # what the app does
# The choice was between this and the reranking model counting the other of once and twice.
_OTHER_WEIGHT = _vote_name(VOTE_K, 3 - RERANKER_VOTES)
_PERMUTATIONS = 100_000
_SEED = 20261222


def order(found: list[Found], variant: Callable[[Found], tuple[Any, ...]]) -> list[str]:
    return [f.document for f in sorted(found, key=variant)]


def randomization_test(first: list[float], second: list[float]) -> float:
    """The two-sided p value of a paired randomization test on the means: how often a mean
    difference at least as large comes out when each question's two scores are swapped at
    random. Small means the difference is unlikely to be chance."""
    differences = [a - b for a, b in zip(first, second, strict=True) if a != b]
    observed = abs(sum(differences)) - 1e-12
    draw = random.Random(_SEED)
    reached = sum(
        abs(sum(d if draw.random() < 0.5 else -d for d in differences)) >= observed
        for _ in range(_PERMUTATIONS)
    )
    return (reached + 1) / (_PERMUTATIONS + 1)


def search_places(
    service: SearchService, user_id: UUID, names: dict[UUID, str], question: str
) -> list[Found]:
    """The app's 20 results for ``question``, each with its places after every stage."""
    hits = service.search(user_id, question, mode="hybrid_rerank", limit=LIMIT).hits
    found = []
    for hit in hits:
        ranks = hit.ranks
        assert ranks and ranks.fused is not None and ranks.reranked is not None
        places = (ranks.meaning, ranks.keyword, ranks.fused, ranks.reranked)
        found.append(Found(names[hit.document_id], *places))
    # The variant the app uses must be the order the app gave, or the others mean nothing.
    assert order(found, VARIANTS[CHOSEN]) == [f.document for f in found]
    return found


def tune(
    data: beir.Dataset,
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker,
    say: Callable[[str], None] = lambda message: None,
) -> dict[str, list[float]]:
    """nDCG@10 of each question under each variant."""
    scores: dict[str, list[float]] = {name: [] for name in VARIANTS}
    with indexed(data, client, embedder, reranker, say) as (service, user_id, names):
        say(f"searching {len(data.questions)} practice questions")
        for key, question in data.questions.items():
            found = search_places(service, user_id, names, question)
            for name, variant in VARIANTS.items():
                scores[name].append(ndcg_at(order(found, variant), data.relevant[key], 10))
    return scores


def summary(scores: dict[str, list[float]]) -> dict[str, Any]:
    return {
        "ndcg@10": {name: round(statistics.fmean(values), 4) for name, values in scores.items()},
        "p_of_chosen_against": {
            other: round(randomization_test(scores[CHOSEN], scores[other]), 4)
            for other in ("hybrid", "reranker alone", _OTHER_WEIGHT)
        },
    }


def markdown_table(result: dict[str, Any]) -> str:
    """nDCG@10 of every variant on both datasets, for benchmarks/README.md."""
    datasets = result["datasets"]
    rows = ["| Order of the 20 | SciFact | NFCorpus |", "|---|---|---|"]
    for name in VARIANTS:
        values = [f"{datasets[d]['ndcg@10'][name]:.4f}" for d in ("scifact", "nfcorpus")]
        cells = [name, *values]
        if name == result["chosen"]:
            cells = [f"**{cell}**" for cell in cells]
        rows.append(f"| {' | '.join(cells)} |")
    return "\n".join(rows)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare ways to use the reranking model.")
    parser.add_argument("--output", type=Path, default=RESULTS, help="folder for the result file")
    options = parser.parse_args(arguments)

    def say(message: str) -> None:
        print(message, flush=True)

    settings = settings_or_exit()
    models_dir = settings.models_dir.expanduser()
    embedder = Embedder(settings.embed_model, models_dir)
    reranker = Reranker(settings.rerank_model, models_dir)
    client = make_qdrant_client(settings.qdrant_url, timeout=60)
    result: dict[str, Any] = {
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "commit": commit(),
        "questions": "all practice questions: SciFact train, NFCorpus dev; never test questions",
        "chosen": CHOSEN,
        "permutations": _PERMUTATIONS,
        "hardware": hardware(),
        "datasets": {},
    }
    try:
        for name in beir.PRACTICE:
            data = beir.load_practice(name, models_dir.parent / "datasets")
            say(f"{name}: {len(data.questions)} questions, {len(data.corpus)} documents")
            result["datasets"][name] = {
                "questions": len(data.questions),
                "documents": len(data.corpus),
                "data": data.revisions,
                **summary(tune(data, client, embedder, reranker, say)),
            }
    finally:
        client.close()
    options.output.mkdir(parents=True, exist_ok=True)
    target = options.output / "tuning.json"
    target.write_text(json.dumps(result, indent=2) + "\n", "utf-8", newline="\n")
    print(markdown_table(result))
    for name, found in result["datasets"].items():
        print(f"{name}, p of the chosen variant against: {found['p_of_chosen_against']}")


if __name__ == "__main__":
    main()
