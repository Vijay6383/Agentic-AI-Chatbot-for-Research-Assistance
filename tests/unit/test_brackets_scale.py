"""Long texts: the time grows with the length of the text, and nothing recurses."""

import time
from collections.abc import Callable

import pytest

from research_assistant.agent.citations import check_citations
from research_assistant.agent.prompts import protect_references

SIZE = 100_000
LIMIT_SECONDS = 2.0

CASES = {
    "index chain": "x" + "[1]" * (SIZE // 3),
    "citation chain": "[1]" * (SIZE // 3),
    "one long word": "a" * SIZE + ") [1]",
    "word then bracket": "word [1] " * (SIZE // 9),
    "underscore name": "a_" * (SIZE // 2) + "[1]",
}
INDEXES = ("index chain", "underscore name")  # left alone: they are not citations


def timed(call: Callable[[], object]) -> float:
    started = time.perf_counter()
    call()
    return time.perf_counter() - started


@pytest.mark.parametrize("name", CASES)
def test_the_citation_check_is_fast_on_long_text(name: str):
    text = CASES[name]
    result: list[object] = []
    seconds = timed(lambda: result.append(check_citations(text, {1})))
    assert seconds < LIMIT_SECONDS
    checked = result[0]
    if name in INDEXES:
        assert checked.text == text and checked.used == []  # type: ignore[attr-defined]
    else:
        assert checked.text == text and checked.used == [1]  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", CASES)
def test_the_reference_protection_is_fast_on_long_text(name: str):
    text = CASES[name]
    result: list[str] = []
    seconds = timed(lambda: result.append(protect_references(text)))
    assert seconds < LIMIT_SECONDS
    if name in INDEXES:
        assert result[0] == text
    else:
        assert "(ref. 1)" in result[0] and "[1]" not in result[0]
