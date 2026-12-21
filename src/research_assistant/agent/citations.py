"""Checking the source numbers an answer cites, so a citation always points at a real source."""

import re
from dataclasses import dataclass

# One or more numbers in square brackets: [1], [1, 2], [1;2]. The gpt-oss models sometimes
# write 【1】 or 【1†L5-L9】 instead; those are accepted too and become [1].
_NUMBERS = r"\d{1,6}(?:\s*[,;]\s*\d{1,6})*"
_MARKER = re.compile(
    rf"(?P<space>[ \t]*)"
    rf"(?:\[\s*(?P<plain>{_NUMBERS})\s*\]|【\s*(?P<wide>{_NUMBERS})\s*(?:†[^】]*)?】)"
)
# Fenced code blocks (also one that is never closed) and inline code. Text inside is not touched.
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.DOTALL)


@dataclass(frozen=True)
class CheckedAnswer:
    text: str
    used: list[int]  # the markers still in the text, in order of first appearance


def check_citations(text: str, valid: set[int]) -> CheckedAnswer:
    """Keep the source numbers in ``valid`` and remove the others.

    ``[1, 2]`` becomes ``[1][2]``; a marker with no valid number is removed with the space in
    front of it. Code spans and code blocks are left exactly as they are.
    """
    used: list[int] = []

    def fix(match: re.Match[str]) -> str:
        numbers = re.findall(r"\d+", match["plain"] or match["wide"])
        kept: list[int] = []
        for number in map(int, numbers):
            if number in valid and number not in kept:
                kept.append(number)
        if not kept:
            return ""
        used.extend(number for number in kept if number not in used)
        return match["space"] + "".join(f"[{number}]" for number in kept)

    parts: list[str] = []
    position = 0
    for code in _CODE.finditer(text):
        parts.append(_MARKER.sub(fix, text[position : code.start()]))
        parts.append(code.group())
        position = code.end()
    parts.append(_MARKER.sub(fix, text[position:]))
    return CheckedAnswer("".join(parts), used)
