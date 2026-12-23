"""How a document is cut for its summary, and how long that will take."""

import pytest

from research_assistant.chunking.model import Chunk
from research_assistant.summaries.service import estimate_seconds, split_for_summary


def chunks(*pieces: tuple[str | None, int]) -> list[Chunk]:
    """One chunk for each (section, tokens)."""
    return [
        Chunk(number, "text", f"t{number}", "", None, None, section, None, None, None, tokens)
        for number, (section, tokens) in enumerate(pieces)
    ]


def split(*pieces: tuple[str | None, int]) -> list[list[int]]:
    return [[chunk.ordinal for chunk in part] for part in split_for_summary(chunks(*pieces))]


@pytest.mark.parametrize(
    ("pieces", "parts"),
    [
        ([], []),
        ([("A", 10)], [[0]]),
        ([("A", 1000), ("B", 1000), ("C", 1000)], [[0, 1, 2]]),
        ([("A", 1000), ("B", 1000), ("C", 1001)], [[0, 1], [2]]),
        # B fits a part of its own, so it is not divided to fill the first one.
        ([("A", 2000), ("B", 900), ("B", 900)], [[0], [1, 2]]),
        # B fits in none, so it begins where there is room.
        ([("A", 1000), ("B", 1500), ("B", 1500), ("B", 1500)], [[0, 1], [2, 3]]),
        ([("A", 5000), ("A", 10)], [[0], [1]]),
        ([(None, 2000), (None, 900), (None, 900)], [[0, 1], [2]]),
        # The same name again, further down, is another section.
        ([("A", 1500), ("B", 1000), ("A", 1500), ("A", 400)], [[0, 1], [2, 3]]),
    ],
)
def test_sections_stay_together_where_they_fit(
    pieces: list[tuple[str | None, int]], parts: list[list[int]]
):
    assert split(*pieces) == parts


def test_a_part_has_no_more_chunks_than_a_source_number_can_count():
    parts = split(*[("A", 1)] * 250)
    assert [len(part) for part in parts] == [99, 99, 52]
    assert [n for part in parts for n in part] == list(range(250))


@pytest.mark.parametrize(
    ("tokens", "provider", "seconds"),
    [(8000, "groq", 60), (60_000, "groq", 450), (0, "groq", 0), (8000, "ollama", None)],
)
def test_groq_is_estimated_from_its_limit_and_ollama_not_at_all(
    tokens: int, provider: str, seconds: int | None
):
    assert estimate_seconds(tokens, provider) == seconds
