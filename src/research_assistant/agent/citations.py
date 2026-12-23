"""Checking the source numbers an answer cites, so a citation always points at a real source."""

import re
from dataclasses import dataclass

from research_assistant.agent.brackets import (
    SQUARE_GROUP,
    WIDE_GROUP,
    IndexChecker,
    parse_group,
)

# The largest source number that can be a citation; a bigger number is something else.
MAX_SOURCE_NUMBER = 99
# The spaces before it are taken from their first one on, so a long run is read once.
_SPACE = r"(?P<space>(?:(?<![ \t])[ \t]++)?+)"
# The last form is ours: ``protect_references`` writes it for the model, which may copy it.
_MARKER = re.compile(rf"{_SPACE}(?:{SQUARE_GROUP}|{WIDE_GROUP}|\(ref\. (?P<ours>[\d, \-]+)\))")
# Fenced code (three or more backticks, also never closed) and inline code with any number of
# backticks: the closing run must be as long as the opening one. Text inside is not touched.
_CODE = re.compile(
    r"(?P<fence>`{3,}).*?(?:(?P=fence)(?!`)|\Z)"
    r"|(?P<tick>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=tick)(?!`)",
    re.DOTALL,
)


@dataclass(frozen=True)
class CheckedAnswer:
    text: str
    used: list[int]  # the markers still in the text, in order of first appearance


def check_citations(text: str, valid: set[int]) -> CheckedAnswer:
    """Keep the source numbers in ``valid`` and remove the others, and every ``(ref. 2)``.

    ``[1, 2]`` becomes ``[1][2]`` and ``[1-3]`` becomes ``[1][2][3]``; a marker with no valid
    number is removed with the space in front of it. Left exactly as they are: code, a group
    with 0 or a number above 99 (``[0, 1]``, ``[2017]``), the text of a Markdown link and an
    index after a short or underscored name (``x[1]``, ``my_list[1]``).
    """
    used: list[int] = []

    def fix(match: re.Match[str], checker: IndexChecker) -> str:
        if match["ours"]:
            return ""
        group = parse_group(match["square"] or match["wide"])
        if group is None or max(group.numbers) > MAX_SOURCE_NUMBER:
            return match.group()
        if match["square"] and not match["space"]:
            if checker.is_index(match.end("space")):
                return match.group()
        kept: list[int] = []
        for number in group.numbers:
            if number in valid and number not in kept:
                kept.append(number)
        if not kept:
            return ""
        used.extend(number for number in kept if number not in used)
        return match["space"] + "".join(f"[{number}]" for number in kept)

    def fix_segment(segment: str) -> str:
        checker = IndexChecker(segment)
        return _MARKER.sub(lambda match: fix(match, checker), segment)

    parts: list[str] = []
    position = 0
    for code in _CODE.finditer(text):
        parts.append(fix_segment(text[position : code.start()]))
        parts.append(code.group())
        position = code.end()
    parts.append(fix_segment(text[position:]))
    return CheckedAnswer("".join(parts), used)
