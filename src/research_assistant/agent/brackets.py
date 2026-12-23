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
WIDE_GROUP = rf"【\s*(?P<wide>{GROUP_BODY})\s*(?:†[^【】]{{0,200}})?】"

# Before a single letter, these show that it is the end of an ordinary word (doesn't, GPT-J, 25 °C).
_NOT_A_NAME_START = "'\u2019\u02bc-\u2010\u2011\u2013\u2014\u00b0"
_SPLIT = re.compile(r"\s*([,;\u2013-])\s*")
# Names and brackets are looked for only this far back, so the work per bracket is bounded.
_LOOK_BACK = 200


class IndexChecker:
    """Tells for the brackets of one text whether each is an index, as in ``x[1]``,
    ``my_list[1]`` or ``x[1][2]``, and not a reference or a citation.

    The name must stand directly before the bracket, with nothing in between (not even a
    newline). It is a one-letter name that does not end a longer word, or a name with an
    underscore that is not part of a DOI or a web address. A bracket directly after an index
    is an index too. Answers are remembered, so a long chain of brackets costs no more per
    bracket than a short one, and nothing recurses.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._known: dict[int, bool] = {}

    def is_index(self, position: int) -> bool:
        """Whether the bracket at ``position`` is an index."""
        chain: list[int] = []  # brackets that follow each other, each directly after the next
        while True:
            if position in self._known:
                result = self._known[position]
                break
            previous = self._bracket_ending_at(position)
            if previous is None:
                result = self._after_a_name(position)
                self._known[position] = result
                break
            chain.append(position)
            if previous < 0:  # a "]" with no "[" near it: not an index
                result = False
                break
            position = previous
        for bracket in chain:  # each is an index if the one before it is
            self._known[bracket] = result
        return result

    def _bracket_ending_at(self, position: int) -> int | None:
        """Where the ``[...]`` that ends right before ``position`` starts. None when no ``]``
        stands there; -1 when one does but no ``[`` belongs to it nearby."""
        text = self._text
        if position == 0 or text[position - 1] != "]":
            return None
        low = max(0, position - _LOOK_BACK)
        start = text.rfind("[", low, position - 1)
        if start == -1 or text.find("]", start + 1, position - 1) != -1:
            return -1
        return start

    def _after_a_name(self, position: int) -> bool:
        text = self._text
        if position <= 0:
            return False
        low = max(0, position - _LOOK_BACK)
        start = position
        while start > low and (text[start - 1].isalnum() or text[start - 1] == "_"):
            start -= 1
        name = text[start:position]
        if not name:
            return False
        if "_" in name:
            word = position
            while word > low and not text[word - 1].isspace():
                word -= 1
            return "/" not in text[word:position]
        if len(name) == 1 and name.isalpha():
            return start == 0 or not (
                text[start - 1].isalnum() or text[start - 1] in _NOT_A_NAME_START
            )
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
