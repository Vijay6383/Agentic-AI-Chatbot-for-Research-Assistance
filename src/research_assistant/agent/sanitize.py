"""Makes the text of a model safe to show as Markdown, while it is still arriving.

A document can tell the model to write an image whose address holds something private: showing the
answer would then send it out. This module does not guess what a reader of Markdown will see.
Its safety is a property of the text it writes, which one pattern can check:

- ``![`` stands nowhere, not even in code. Without it nothing becomes an image.
- Outside code there is no ``](``, no ``]:``, no ``<`` before a letter, ``/``, ``!`` or ``?``, no
  ``://`` with something straight after it, and no ``www.``. So there is no link, no definition of
  one, no HTML, and no address that the screen would make clickable by itself. The one exception
  is a whole link ``[text](<address>)`` that is written here, to a web result of this question.

What is code is decided by ``split_code`` and by nothing else. A link in a block of code is left
as it is, and is safe only because the screen splits the text with the same function.

Only two things are taken out: whole images, and the address of a link to anywhere else. All the
rest is broken up by a space, so nothing can come together that was not there before.

An email address stays as it is, although the screen makes it clickable: people ask for them,
showing one sends nothing, and a click only opens a draft.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import quote

from research_assistant.agent.brackets import GROUP_BODY

_OPENS = re.compile(r"[ \t]*(?P<mark>`{3,}+|~{3,}+)(?P<name>[^`\n]*)")
_LINE = re.compile(r"[^\n]*\n|[^\n]+")


def _closes(line: str, mark: str) -> bool:
    line = line.strip(" \t")
    return len(line) >= len(mark) and not line.strip(mark[0])


@dataclass(frozen=True)
class Piece:
    raw: str  # as it is written, with its fences; all pieces together are the whole text
    code: str | None = None  # what stands between the fences; None for ordinary text
    language: str = ""


def split_code(text: str) -> list[Piece]:
    """The text in order, as ordinary text and blocks of code.

    A block begins with a line of only spaces or tabs, then three or more backticks or tildes, and
    then a name without a backtick. It ends with the next line that has nothing but at least as
    many of the same character, or with the text. Nothing else is code: not what stands between
    backticks on one line, nor a block that is indented or in a quote.

    The screen (Task 14) splits an answer with this function too. It gives the code to ``st.code``
    and everything else to ``st.markdown``, so nothing that is called code here is ever read as
    Markdown. The safety of the links in a block of code rests on that.
    """
    pieces: list[Piece] = []
    lines: list[str] = []
    opened: re.Match[str] | None = None

    def end_piece(closed: bool = False) -> None:
        raw = "".join(lines)
        if opened is not None:
            code = "".join(lines[1 : -1 if closed else None]).removesuffix("\n")
            pieces.append(Piece(raw, code, (opened["name"].split() or [""])[0]))
        elif lines:
            pieces.append(Piece(raw))
        lines.clear()

    for line in _LINE.findall(text):
        content = line.removesuffix("\n")
        if opened is not None:
            lines.append(line)
            if _closes(content, opened["mark"]):
                end_piece(closed=True)
                opened = None
        elif opens := _OPENS.fullmatch(content):
            end_piece()
            opened = opens
            lines.append(line)
        else:
            lines.append(line)
    end_piece()
    return pieces


_FLAGS = re.ASCII | re.IGNORECASE
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")

# Each is what stands before the place where a space goes, and the character after it. So it can
# still be put in when that character arrives later. The last one keeps a line of text from
# becoming the first line of a block. The screen looks for addresses after it has read escapes
# and entities, so ``https:\/\/`` and ``https&#58;//`` are addresses too.
_BREAK = re.compile(
    r"!(?=\[)|\](?=[(:])|<(?=[a-z/!?])|:\\?/\\?/(?=\S)|www\\?(?=\.)"
    r"|&(?=#)|&(?:colon|sol|period)(?=;)|\n[ \t]*(?:``(?=`)|~~(?=~))",
    _FLAGS,
)
_BREAK_IN_CODE = re.compile(r"!(?=\[)")
_LONGEST_BEFORE = 8  # characters of the first part of one of these, but for the last

# The parts of a line that are looked at as a whole. A link has no bracket in its text and no more
# than two pairs of them in its address.
_NAME = r"[^\[\]\n]{0,500}+"
_IN = r"[^()\n]{0,1000}+"
_IN_ADDRESS = r"[^\s<>\[\]`\\\"|]"
_PART = re.compile(
    rf"(?P<bang>!?)\[(?P<name>{_NAME})\]\((?P<target>{_IN}(?:\({_IN}\){_IN}){{0,2}}+)\)"
    rf"|(?P<address>https?://{_IN_ADDRESS}{{1,1000}}+)(?!\Z)"
    # What may still become one of these when more text comes.
    rf"|(?P<open>(?:!|!?\[{_NAME}(?:\](?:\({_IN}(?:\({_IN}\){_IN}){{0,2}}+(?:\({_IN})?)?)?"
    rf"|h|ht|htt|http{_IN_ADDRESS}{{0,1000}}+)\Z)",
    _FLAGS,
)
_NUMBERS = re.compile(rf"\s*{GROUP_BODY}\s*")
_TARGET = re.compile(r"\s*(?:<(?P<angled>[^<>]*)>|(?P<plain>[^\s<>]+))(?:\s+[\"'(].*)?\s*")
_LIKE_AN_ADDRESS = re.compile(r"[:/#@?%&\\<]|\.[a-z]{2}", _FLAGS)
_AFTER_ADDRESS = ".,;:!?)'*_~"  # what a sentence puts behind an address
_WEB_ADDRESS = re.compile(r"https?://\S+", _FLAGS)
_NOT_IN_ADDRESS = re.compile(r"[\s<>()\"`\\|\[\]【】$]")


class StreamSanitizer:
    """Takes the text of one answer piece by piece and gives back what may be shown.

    What it gives back does not depend on how the text was cut, and is never taken back. ``feed``
    keeps for later what may still become an image, a link, an address or the line of a fence.
    """

    def __init__(self, allowed_urls: Iterable[str]) -> None:
        self._links: dict[str, str] = {}
        for url in allowed_urls:
            if _WEB_ADDRESS.fullmatch(url):
                written = _NOT_IN_ADDRESS.sub(lambda match: quote(match.group(), safe=""), url)
                self._links[url] = self._links[written] = written
        self._out: list[str] = []
        self._before = "\n"  # the end of what was written, as far as ``_BREAK`` looks back
        self._mark: str | None = None  # of the block of code that is open
        self._begin_line()

    def feed(self, text: str) -> str:
        first, *others = _CONTROL.sub("", text).split("\n")
        self._read(first)
        for line in others:
            self._end_line()
            self._write("\n")
            self._begin_line()
            self._read(line)
        return self._take()

    def close(self) -> str:
        """The rest. Call it once, after the last piece."""
        self._end_line()
        self._begin_line()
        return self._take()

    def _take(self) -> str:
        out = "".join(self._out)
        self._out.clear()
        return out

    # ---- line by line ----

    def _begin_line(self) -> None:
        self._held = ""  # read, and not decided yet
        self._is_blank = True  # nothing but spaces so far
        # The line so far, where only the whole line says whether a block begins or ends.
        self._whole: list[str] | None = None if self._mark is None else []

    def _read(self, text: str) -> None:
        """More of the current line."""
        if self._whole is not None:
            self._whole.append(text)
            if self._mark is not None:
                self._write(text)
            return
        self._held += text
        if self._is_blank:
            held = self._held.lstrip(" \t")
            self._write(self._held[: len(self._held) - len(held)])
            self._held = held
            if held in ("", "`", "``", "~", "~~"):
                return
            if held.startswith(("```", "~~~")):
                self._whole, self._held = [held], ""
                return
            self._is_blank = False
        self._held = self._read_parts(self._held)

    def _end_line(self) -> None:
        if self._whole is None:
            self._read_parts(f"{self._held}\n")
            return
        line = "".join(self._whole)
        if self._mark is not None:
            if _closes(line, self._mark):
                self._mark = None
        elif opens := _OPENS.fullmatch(line):
            self._mark = opens["mark"]
            self._write(line)
        else:
            # A backtick later in the line keeps it from opening a block. So that this stays true,
            # nothing is taken out of it, and its marks need no space.
            self._before = ""
            self._write(line)

    # ---- what is written ----

    def _write(self, text: str) -> None:
        """The only way out for text that was read. Puts in the spaces."""
        pattern = _BREAK if self._mark is None else _BREAK_IN_CODE
        written = len(self._before)

        # What is out already is only looked at: a space can no longer go into it.
        def broken(match: re.Match[str]) -> str:
            return f"{match.group()} " if match.end() >= written else match.group()

        self._out.append(pattern.sub(broken, self._before + text)[written:])
        self._look_back(self._before + self._out[-1])

    def _look_back(self, written: str) -> None:
        start = written.rfind("\n")
        marks = written[start + 1 :].lstrip(" \t") if start >= 0 else None
        at_the_start = marks in ("", "`", "``", "~", "~~")
        self._before = f"\n{marks}" if at_the_start else written[-_LONGEST_BEFORE:]

    def _write_link(self, name: str, address: str) -> None:
        name = _BREAK.sub(r"\g<0> ", name)
        self._write("[")
        self._out.append(f"{name}](<{address}>)")
        self._before = ")"

    # ---- within a line of text ----

    def _read_parts(self, text: str) -> str:
        """Write the text and return the end of it that is not decided yet. There is none when it
        ends with a line break, which is not written."""
        position = 0
        for part in _PART.finditer(text):
            self._write(text[position : part.start()])
            if part["open"] is not None:
                return part["open"]
            if part["address"] is not None:
                self._read_address(part["address"])
            else:
                self._read_link(part)
            position = part.end()
        self._write(text[position:].removesuffix("\n"))
        return ""

    def _read_link(self, part: re.Match[str]) -> None:
        name = part["name"]
        is_number = _NUMBERS.fullmatch(name) is not None
        if part["bang"] and not is_number:
            return  # an image
        if not _LIKE_AN_ADDRESS.search(part["target"]):  # [1](page 3)
            self._write(part.group())
            return
        target = _TARGET.fullmatch(part["target"])
        address = self._links.get(target["angled"] or target["plain"]) if target else None
        if is_number:  # a source, which has its address in the list of sources
            self._write(f"{part['bang']}[{name}]")
        elif address and name.strip():
            self._write_link(name, address)
        else:
            self._write(name)

    def _read_address(self, text: str) -> None:
        end = len(text)
        while text[:end] not in self._links and text[end - 1] in _AFTER_ADDRESS:
            end -= 1
        if address := self._links.get(text[:end]):
            self._write_link(re.sub(r"(?i)^https?://(?:www\.)?", "", address), address)
            text = text[end:]
        self._write(text)


def sanitize(text: str, allowed_urls: Iterable[str]) -> str:
    """The whole text at once."""
    sanitizer = StreamSanitizer(allowed_urls)
    return sanitizer.feed(text) + sanitizer.close()
