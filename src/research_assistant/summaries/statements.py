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

_BULLET = re.compile(r"^[ \t]*(?:[-*•]|\d{1,2}[.)])[ \t]+", re.MULTILINE)  # "1912." is a year
# With the word behind it, as in "```markdown", when there is nothing else in the line.
_CODE_MARK = re.compile(r"^[ \t]*(?:`{3,}|~{3,})(?:[\w+-]*[ \t]*(?:\n|\Z))?", re.MULTILINE)
_BETWEEN_STATEMENTS = re.compile(r"(?<=\][.!?])\s+|(?<=\]。)\s*")
_SOURCES = re.compile(r"(?:\[\d{1,2}\])+")
_ENDS_WITH_SOURCES = re.compile(rf"{_SOURCES.pattern}\Z")
# A word or a number at the end. Chinese and Japanese have no spaces: each letter is one there.
_LAST_WORD = re.compile(r"[^\s\u3000-\u9fff\uf900-\ufaff\uff00-\uff0f\uff1a-\uffef]+\Z")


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


def without_code_marks(text: str) -> str:
    return _CODE_MARK.sub("", text)


def is_in_form(text: str, numbers: set[int]) -> bool:
    """Whether each line says something and has the number of one of these sources."""
    lines = [line for line in text.splitlines() if line.strip()]
    return all(check_citations(line, numbers).used and what_it_says(line) for line in lines)


def each_once(statements: list[str]) -> list[str]:
    """Without those that say what another one has said already. Empty lines stay."""
    kept: dict[str | int, str] = {}
    for place, statement in enumerate(statements):
        kept.setdefault(what_it_says(statement) or place, statement)
    return list(kept.values())


def what_it_says(statement: str) -> str:
    """Its words with their signs, because 1.5 is not 15, but without the bullet, the numbers of
    the sources and the spaces."""
    words = check_citations(without_bullets(statement), set()).text
    return "".join(words.casefold().split())


def whole_statements(text: str, room: int, count: Counter) -> str:
    """The lines that fit in ``room`` tokens, or the statements when a line is longer than that. A
    torn statement can be a wrong one: "15 …" is not the "153,000 crowns" that it was."""
    cut = cut_to_tokens(text, room, count)
    if cut == text:
        return text
    lines = cut.rpartition("\n")[0]
    line = text[len(lines) :].strip().partition("\n")[0]
    if lines and (_sources(lines) or not _sources(line)):
        return lines
    ends = [between.start() for between in _BETWEEN_STATEMENTS.finditer(line)] + [len(line)]
    fitting = [line[:end] for end in ends if count(line[:end]) <= room]
    return fitting[-1] if fitting else _shortened(line, room, count)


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
    """Those that have a source, when they say more than the others. Else all of them: a line with
    a source can be only "Sources: [1][2]", below what was said."""
    lines = without_bullets(written.text).splitlines()
    found = [s for line in lines for s in _BETWEEN_STATEMENTS.split(line.strip()) if s]
    numbers = set(range(1, len(written.cited) + 1))
    with_source = each_once([s for s in found if check_citations(s, numbers).used])
    others = each_once([s for s in found if not check_citations(s, numbers).used])
    return with_source if _length(with_source) > _length(others) else found


def _length(statements: list[str]) -> int:
    return sum(len(what_it_says(statement)) for statement in statements)


def _shortened(statement: str, room: int, count: Counter) -> str:
    """The beginning of a statement that is too long, up to the end of a word. The numbers that
    come next in it are the sources of its last words."""
    if count(statement) <= room:
        return statement
    cut = cut_to_tokens(statement, room - count("[99][99][99]"), count).removesuffix(" …")
    beginning = _LAST_WORD.sub("", cut).rstrip()
    if not any(map(str.isalnum, beginning)):  # it is all one word
        beginning = cut.rstrip("0123456789.,")
    if _ENDS_WITH_SOURCES.search(beginning):
        return beginning
    numbers = "".join(f"[{number}]" for number in _next_sources(statement[len(beginning) :])[:3])
    return f"{beginning} … {numbers}".rstrip()


def _next_sources(text: str) -> list[int]:
    """The first number of a source in the text, and those that stand next to it."""
    for found in _SOURCES.finditer(text):
        if used := _sources(text[: found.end()]):
            return used
    return []


def _sources(text: str) -> list[int]:
    return check_citations(text, set(range(1, MAX_SOURCE_NUMBER + 1))).used
