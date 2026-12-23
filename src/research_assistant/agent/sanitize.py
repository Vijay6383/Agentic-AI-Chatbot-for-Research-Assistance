"""Makes the text of a model safe to show as Markdown, while it is still arriving.

A document can tell the model to write an image whose address holds something private: showing the
answer would then send it out. This module does not guess what a reader of Markdown will see.
Its safety is a property of the text it writes, which one pattern can check:

- ``![`` stands nowhere, not even in code. Without it Markdown makes no image.
- Outside code there are never three backticks or three tildes in a row, so nothing there is a
  block of code for the screen either, whatever stands before it. Streamlit draws a block in the
  language ``mermaid`` as a diagram, and a diagram loads the images it names.
- Outside code there is no ``](``, no ``]:``, no ``<`` before a letter, ``/``, ``!`` or ``?``, no
  ``://`` with something straight after it, and no ``www.``. So there is no link, no definition of
  one, no HTML, and no address that the screen would make clickable by itself. The one exception
  is a whole link ``[text](<address>)`` that is written here, to a web result of this question.

What is code is decided by ``split_code`` and by nothing else. A link or a diagram in a block of
code is left as it is, and is safe only because the screen splits the text with the same function.

Three things are taken out: whole images, the address of a link to anywhere else, and of three or
more backticks in a row all but two. A space between them would let the marks of two pieces of
inline code pair up across the text between the pieces, and a source number there would be code.
Two backticks stay where the run was, so what stood on either side of it does not meet. All the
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

    The screen (Task 14) has to split an answer with this function too, also while it is still
    arriving. ``code`` goes to ``st.code`` and the ``raw`` text of all other pieces to
    ``st.markdown``. Code never goes into ``st.markdown``, not as a fence written again either.
    But for ``![`` it is left as it is: its links could be clicked there, and a block in the
    language ``mermaid`` would be drawn and could load an image from anywhere.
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
# still be put in when that character arrives later. The screen looks for addresses after it has
# read escapes and entities, so ``https:\/\/`` and ``https&#58;//`` are addresses too.
_BREAK = re.compile(
    r"!(?=\[)|\](?=[(:])|<(?=[a-z/!?])|:\\?/\\?/(?=\S)|www\\?(?=\.)"
    r"|&(?=#)|&(?:colon|sol|period)(?=;)|~~(?=~)",
    _FLAGS,
)
_TOO_MANY = re.compile(r"(?<=``)`+")  # the third backtick of a run and all after it
_BREAK_IN_CODE = re.compile(r"!(?=\[)")
_LONGEST_BEFORE = 8  # characters of the first part of one of these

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
    rf"|h|ht|htt|http{_IN_ADDRESS}{{0,1004}}+)\Z)",  # "s://" and the 1,000 from above
    _FLAGS,
)
_NUMBERS = re.compile(rf"\s*{GROUP_BODY}\s*")
_TARGET = re.compile(r"\s*(?:<(?P<angled>[^<>]*)>|(?P<plain>[^\s<>]+))(?:\s+[\"'(].*)?\s*")
_LIKE_AN_ADDRESS = re.compile(r"[:/#@?%&\\<]|\.[a-z]{2}", _FLAGS)
_AFTER_ADDRESS = ".,;:!?)'*_~"  # what a sentence puts behind an address
_WEB_ADDRESS = re.compile(r"https?://\S+", _FLAGS)
_NOT_IN_ADDRESS = re.compile(r"[\s<>()\"`\\|\[\]【】$]")


def _break_up(pattern: re.Pattern[str], text: str, written: int) -> str:
    """``text`` with the spaces. Its first ``written`` characters are out already, so they are
    only looked at."""
    return pattern.sub(lambda m: f"{m.group()} " if m.end() >= written else m.group(), text)


def _outside_code(text: str, written: int = 0) -> str:
    """``text`` as it may stand outside code. ``written``: as in ``_break_up``."""
    text = _TOO_MANY.sub(lambda m: "" if m.start() >= written else m.group(), text)
    return _break_up(_BREAK, text, written)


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
        self._before = ""  # the end of what was written, as far as ``_BREAK`` looks back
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
        else:  # a backtick later in the line keeps it from opening a block
            self._read_parts(f"{line}\n")

    # ---- what is written ----

    def _write(self, text: str) -> None:
        """The only way out for text that was read."""
        text, written = self._before + text, len(self._before)
        if self._mark is None:
            text = _outside_code(text, written)
        else:
            text = _break_up(_BREAK_IN_CODE, text, written)
        self._out.append(text[written:])
        self._before = text[-_LONGEST_BEFORE:]

    def _write_link(self, name: str, address: str) -> None:
        self._write("[")
        self._out.append(f"{_outside_code(name)}](<{address}>)")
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
