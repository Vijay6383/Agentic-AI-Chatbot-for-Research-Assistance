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
# For ``finish`` and ``fit_history``. Each of these backticks could be the first of a piece of
# inline code, whose end is looked for up to the end of the text.
LONG_RUNS = {
    "one run": "a " + "`" * 16_000 + "a" * 16_000,
    "each run longer": "a".join("`" * length for length in range(1, 250)),
}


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


HOSTILE = {
    "wide brackets without end": "【1†",
    "one wide bracket": "【1†" + "x" * 97,
    "spaces": " ",
    "tabs and spaces": " \t",
    "brackets without end": "[1",
    "brackets with spaces": "[1 ,",
    "a list without end": "1, ",
    "closing brackets": "]",
    "references without end": "(ref. 1, ",
    "backticks": "` `` ",
    "fences": "``` ",
    "blank lines": "`\n \n",
}


@pytest.mark.parametrize("name", HOSTILE)
def test_eight_times_the_text_does_not_take_sixty_four_times_as_long(name: str):
    def seconds(check: Callable[[str], object], size: int) -> float:
        start = "[" if name == "a list without end" else ""
        text = start + (HOSTILE[name] * size)[:size]
        return min(timed(lambda: check(text)) for _ in range(3))

    for check in (lambda text: check_citations(text, {1}), protect_references):
        small, large = seconds(check, 10_000), seconds(check, 80_000)
        assert large < 30 * small + 0.05, (name, small, large)
