"""Does the right passage still come first when only an exact code tells it apart?

    uv run python -m benchmarks.exact_codes

The program makes its own collection, without downloads: 400 near-equal sections about spare parts,
each with a code in its title only; neighbouring codes differ by a digit and a letter. The app's
search runs once per question in the mode "hybrid_rerank", and every variant of ``tune_ranking`` is
worked out from the places of its 20 results. Services as for ``run_search``.

The counts move by a few between runs: many of these sections tie in BM25, and which of the tied
ones Qdrant returns among its 50 varies.
"""

import argparse
import json
import random
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from benchmarks import beir
from benchmarks.run_search import RESULTS, commit, hardware, indexed
from benchmarks.tune_ranking import CHOSEN, VARIANTS, order, search_places
from research_assistant.config import settings_or_exit
from research_assistant.search.embedder import Embedder
from research_assistant.search.qdrant import make_qdrant_client
from research_assistant.search.reranker import Reranker

SECTIONS = 400
ASKED_EVERY = 4  # every fourth section is asked for
SEED = 3
_PARTS = ("valve", "pump", "sensor", "filter", "motor", "cable", "relay", "gasket")


def collection(sections: int = SECTIONS) -> beir.Dataset:
    """The sections and the questions, the same on every call. Each asked section is asked twice:
    in a sentence, and by its code alone."""
    draw = random.Random(SEED)
    corpus, questions, relevant = {}, {}, {}
    for i in range(sections):
        code = f"XK-{4400 + i}-{chr(65 + i % 26)}"
        months, hall = draw.randint(2, 60), draw.randint(1, 9)
        text = (
            f"This {_PARTS[i % len(_PARTS)]} is replaced every {months} months and stored in hall "
            f"{hall}. Order it from the usual supplier with the number of the part."
        )
        corpus[str(i)] = (f"Part {code}", text)
        if i % ASKED_EVERY == 0:
            for form, question in (("when", f"When is {code} replaced?"), ("code", code)):
                questions[f"{form}-{i}"] = question
                relevant[f"{form}-{i}"] = {str(i): 1}
    return beir.Dataset("exact_codes", corpus, questions, relevant, revisions={})


def place(ranked: list[str], wanted: str) -> int | None:
    """The place of ``wanted`` (1 is first), or None when it is not there."""
    return ranked.index(wanted) + 1 if wanted in ranked else None


def counted(places: list[int | None]) -> dict[str, int]:
    """For how many questions the right section is first, and among the 6 the app reads."""
    return {
        "first": sum(p == 1 for p in places),
        "among the first 6": sum(p is not None and p <= 6 for p in places),
    }


def run(
    data: beir.Dataset,
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker,
    say: Callable[[str], None] = lambda message: None,
) -> dict[str, dict[str, int]]:
    """``counted`` for every variant."""
    places: dict[str, list[int | None]] = {name: [] for name in VARIANTS}
    with indexed(data, client, embedder, reranker, say) as (service, user_id, names):
        say(f"searching {len(data.questions)} questions")
        for key, question in data.questions.items():
            found = search_places(service, user_id, names, question)
            [wanted] = data.relevant[key]
            for name, variant in VARIANTS.items():
                places[name].append(place(order(found, variant), wanted))
    return {name: counted(values) for name, values in places.items()}


def markdown_table(result: dict[str, Any]) -> str:
    """The counts of every variant, for benchmarks/README.md."""
    rows = [
        f"| Order of the 20 | Right section first (of {result['questions']}) | Among the first 6 |",
        "|---|---|---|",
    ]
    for name in VARIANTS:
        found = result["variants"][name]
        cells = [name, str(found["first"]), str(found["among the first 6"])]
        if name == result["chosen"]:
            cells = [f"**{cell}**" for cell in cells]
        rows.append(f"| {' | '.join(cells)} |")
    return "\n".join(rows)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Count how often an exact code is found.")
    parser.add_argument("--output", type=Path, default=RESULTS, help="folder for the result file")
    options = parser.parse_args(arguments)

    def say(message: str) -> None:
        print(message, flush=True)

    settings = settings_or_exit()
    models_dir = settings.models_dir.expanduser()
    data = collection()
    embedder = Embedder(settings.embed_model, models_dir)
    reranker = Reranker(settings.rerank_model, models_dir)
    client = make_qdrant_client(settings.qdrant_url, timeout=60)
    try:
        variants = run(data, client, embedder, reranker, say)
    finally:
        client.close()
    result = {
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "commit": commit(),
        "sections": len(data.corpus),
        "questions": len(data.questions),
        "seed": SEED,
        "chosen": CHOSEN,
        "models": {"embedding": settings.embed_model, "reranking": settings.rerank_model},
        "hardware": hardware(),
        "variants": variants,
    }
    options.output.mkdir(parents=True, exist_ok=True)
    target = options.output / "exact_codes.json"
    target.write_text(json.dumps(result, indent=2) + "\n", "utf-8", newline="\n")
    print(markdown_table(result))


if __name__ == "__main__":
    main()
