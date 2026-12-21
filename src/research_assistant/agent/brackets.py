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

_NAME_BEFORE = re.compile(r"[A-Za-z0-9_]+$")
_SPLIT = re.compile(r"\s*([,;\u2013-])\s*")


def after_a_name_in_code(text: str, position: int) -> bool:
    """Whether the bracket at ``position`` is an index, as in ``x[1]`` or ``my_list[1]``:
    it follows a one-letter name or a name with an underscore directly."""
    found = _NAME_BEFORE.search(text, 0, position)
    if found is None:
        return False
    name = found.group()
    return "_" in name or (len(name) == 1 and name.isalpha())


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
