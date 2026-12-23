"""Texts about a document, made of statements with the numbers of their sources: to put new
numbers in, and to take some of the statements without tearing one."""

import re
from dataclasses import dataclass, replace

from research_assistant.agent.citations import (
    MAX_SOURCE_NUMBER,
    CheckedAnswer,
    check_citations,
)
from research_assistant.agent.evidence import Counter
from research_assistant.agent.prompts import cut_to_tokens

_BULLET = re.compile(r"^[ \t]*(?:[-*•]|\d+[.)])[ \t]+", re.MULTILINE)
_BETWEEN_STATEMENTS = re.compile(r"(?<=\][.!?])\s+|(?<=\]。)\s*")


@dataclass(frozen=True)
class Passage:
    """A piece of the document that a summary can cite."""

    chunk_id: str
    kind: str
    text: str
    page_start: int | None
    page_end: int | None
    section: str | None
    label: str | None


@dataclass(frozen=True)
class Written:
    text: str
    cited: list[Passage]  # the first one is [1] in the text


def numbered_anew(
    checked: CheckedAnswer, numbered: dict[int, Passage], most: int = MAX_SOURCE_NUMBER
) -> Written:
    """The text with its source numbers from 1, in the order in which they appear."""
    used = checked.used[:most]
    new = {old: number for number, old in enumerate(used, start=1)}
    text = check_citations(checked.text, set(used), new).text
    return Written(text, [numbered[old] for old in used])


def with_numbers_from(first: int, written: Written) -> str:
    new = {n: n + first - 1 for n in range(1, len(written.cited) + 1)}
    return check_citations(written.text, set(new), new).text


def without_bullets(text: str) -> str:
    return _BULLET.sub("", text)


def whole_statements(text: str, room: int, count: Counter) -> str:
    """The lines that fit in ``room`` tokens. A torn statement can be a wrong one: "15 …" is not
    the "153,000 crowns" that it was."""
    cut = cut_to_tokens(text, room, count)
    if cut == text:
        return text
    return cut.rpartition("\n")[0] or _shortened(text.partition("\n")[0], room, count)


def first_statements(
    texts: dict[int, Written], most: int, longest: int, count: Counter
) -> dict[int, Written]:
    """The first statements about each of these parts, ``most`` in all, and none with more than
    ``longest`` tokens. When there are more parts than that, some are left out, but never the
    first or the last."""
    parts = list(texts)
    if len(parts) > most:
        parts = [parts[round(i * (len(parts) - 1) / (most - 1))] for i in range(most)]
    each, more = divmod(most, len(parts))
    first = {}
    for place, part in enumerate(parts):
        statements = _statements(texts[part])[: each + (place < more)]
        lines = [f"- {_shortened(statement, longest, count)}" for statement in statements]
        first[part] = replace(texts[part], text="\n".join(lines))
    return first


def _statements(written: Written) -> list[str]:
    """Those that have a source, or all when none has one."""
    numbers = set(range(1, len(written.cited) + 1))
    found = [
        statement
        for line in without_bullets(written.text).splitlines()
        for statement in _BETWEEN_STATEMENTS.split(line.strip())
        if statement
    ]
    return [s for s in found if check_citations(s, numbers).used] or found


def _shortened(statement: str, room: int, count: Counter) -> str:
    """The beginning of a statement that is too long, up to the end of a word, and the numbers of
    its sources."""
    if count(statement) <= room:
        return statement
    used = check_citations(statement, set(range(1, MAX_SOURCE_NUMBER + 1))).used[:3]
    numbers = "".join(f"[{number}]" for number in used)
    cut = cut_to_tokens(statement, room - count(numbers), count).removesuffix(" …")
    return f"{cut.rpartition(' ')[0] or cut} … {numbers}".rstrip()
