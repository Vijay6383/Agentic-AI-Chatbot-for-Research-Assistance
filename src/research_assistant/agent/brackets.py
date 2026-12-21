"""Numbers in brackets, such as [2] or [1, 3]. Both the prompt (which hides the document's own
reference numbers from the model) and the citation check (which reads the model's) use this
one definition of what such a group is."""

import re
from dataclasses import dataclass

# A number from 1 to 999. A group with 0, or with a year such as 2017, is not a group.
_NUMBER = r"[1-9]\d{0,2}"
_SEPARATOR = r"\s*[,;\u2013-]\s*"
GROUP_BODY = rf"{_NUMBER}(?:{_SEPARATOR}{_NUMBER})*"
# A bracket directly followed by "(" is the text of a Markdown link.
SQUARE_GROUP = rf"\[\s*(?P<square>{GROUP_BODY})\s*\](?!\()"
# The form some models write instead: 【1】 or 【1†L5-L9】.
WIDE_GROUP = rf"【\s*(?P<wide>{GROUP_BODY})\s*(?:†[^】]*)?】"

_NAME_BEFORE = re.compile(r"\w+\Z")
_PREVIOUS_BRACKET = re.compile(r"\[[^\[\]]*\]\Z")
_TOKEN_BEFORE = re.compile(r"\S+\Z")
# Before a single letter, these show that it is the end of an ordinary word (doesn't, GPT-J, 25 °C).
_NOT_A_NAME_START = "'\u2019\u02bc-\u2010\u2011\u2013\u2014\u00b0"
_SPLIT = re.compile(r"\s*([,;\u2013-])\s*")


def is_index(text: str, position: int) -> bool:
    """Whether the bracket at ``position`` is an index, as in ``x[1]``, ``my_list[1]`` or
    ``x[1][2]``, and not a reference or a citation.

    The name must stand directly before the bracket, with nothing in between (not even a
    newline). It is a one-letter name that does not end a longer word, or a name with an
    underscore that is not part of a DOI or a web address. A bracket directly after an index
    is an index too.
    """
    before = text[:position]
    if before.endswith("]"):
        previous = _PREVIOUS_BRACKET.search(before)
        return previous is not None and is_index(text, previous.start())
    found = _NAME_BEFORE.search(before)
    if found is None:
        return False
    name = found.group()
    if "_" in name:
        token = _TOKEN_BEFORE.search(before)
        return token is not None and "/" not in token.group()
    if len(name) == 1 and name.isalpha():
        start = found.start()
        if start == 0:
            return True
        previous_character = before[start - 1]
        return not (previous_character.isalnum() or previous_character in _NOT_A_NAME_START)
    return False


@dataclass(frozen=True)
class Group:
    numbers: list[int]  # every number, ranges written out ([1-3] gives 1, 2, 3)
    text: str  # the group as written, neatly spaced: "1, 3" or "4-6"


def parse_group(body: str) -> Group | None:
    """The numbers in the body of a group, or None for a backwards range such as 3-1."""
    parts = _SPLIT.split(body.strip())
    numbers: list[int] = [int(parts[0])]
    shown = parts[0]
    for separator, value in zip(parts[1::2], parts[2::2], strict=True):
        number = int(value)
        if separator in "-\u2013":
            if number < numbers[-1]:
                return None
            numbers.extend(range(numbers[-1] + 1, number + 1))
            shown += f"-{value}"
        else:
            numbers.append(number)
            shown += f", {value}"
    return Group(numbers, shown)
