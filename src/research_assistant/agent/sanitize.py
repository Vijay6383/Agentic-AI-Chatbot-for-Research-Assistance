"""Makes the text of a model safe to show as Markdown, while it is still arriving.

A document can tell the model to write an image whose address holds something private: showing the
answer would then send it out. So images and HTML are taken out, and a link stays a link only when
its address is one of this turn's web results. Everything else that a Markdown screen would make
clickable (``https://…``, ``www.…``) loses its beginning and is plain text. An email address stays
as it is: nothing is sent by showing it, and a click only opens a new mail.

Code is passed on unread, but only where it is code for certain. Where code starts and ends can
depend on the list, quote or table around it, and a text that only looks like code must not carry
an image past this check. There the text stays, with a space put into whatever could be active.

Whatever is taken out could join its two neighbours to something new (``!`` and ``[x](…)``), so a
space goes between them when it would.
"""

import html
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto

from research_assistant.agent.brackets import GROUP_BODY

# How far a bracket, a tag or a title may reach. Markdown allows 999 characters in a link label.
_REACH = 1000
_LONGEST_ADDRESS = 2000  # a longer one is never a link
_FLAGS = re.ASCII | re.IGNORECASE

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_SPECIAL = re.compile(r"[`<\[\]!&\\$\n]|(?<![a-z])https?://|(?<![a-z0-9])www\.", _FLAGS)
# The end of the text so far, when it may be the beginning of an address.
_ADDRESS_BEGINS = re.compile(
    r"(?:(?<![a-z])h(?:t(?:t(?:p(?:s?(?::/?)?)?)?)?)?|(?<![a-z0-9])w{1,3})\Z", _FLAGS
)
# Two pieces that must not stand together: tested on the end of one and the first character of
# the next, so every way to begin such a thing is listed.
_JOINS = re.compile(
    r"(?:<[a-z/!?]|!\[|\][(:]|\\[^\w\s]|``|&[#a-z]|&#?\w*[\w;]"
    r"|(?<![a-z])(?:ht|htt|https?|https?:/{0,2})"
    r"|(?<![a-z0-9])(?:ww|www|www\.))\Z",
    _FLAGS,
)
_LONGEST_JOIN = 40

# What can stand before a block on its line: spaces, quote marks, list marks. Wider than Markdown.
_LEAD = re.compile(r"[ \t>*+\-\d.)]*+")
_FENCE_RUN = re.compile(r"`++|~++|\$++")
_FENCE_LINE = re.compile(r"[ \t>*+\-\d.)]*+(?:`{3,}+[^`]*\Z|~{3,}|\$\$)")
_MAY_CLOSE_FENCE = re.compile(r" {0,3}+[`~]*+[ \t]*+")
_TICKS = re.compile(r"`++")
_BLANK_LINE = re.compile(r"\n[ \t]*\n")

_NUMBERS = re.compile(rf"\s*{GROUP_BODY}\s*")
_GAP_IN_TARGET = re.compile(r"[ \t]*+\n?[ \t]*+")
_ANGLED = re.compile(r"<((?:[^<>\n\\]|\\.)*+)>")
_DESTINATION = re.compile(
    r"(?:[^\s()\\\x00-\x1f]|\\[^\n]"
    r"|\((?:[^\s()\\\x00-\x1f]|\\[^\n]|\((?:[^\s()\\\x00-\x1f]|\\[^\n])*+\))*+\))*+"
)
_TITLE = re.compile(r"\"(?:[^\"\\]|\\.)*+\"|'(?:[^'\\]|\\.)*+'|\((?:[^()\\]|\\.)*+\)", re.DOTALL)
_LABEL = re.compile(r"\[(?:[^\[\]\\]|\\.)*+\]", re.DOTALL)
_REST_OF_DEFINITION = re.compile(
    r":[ \t]*+(?P<address><[^<>\n]*+>|[^\s<]\S*+)"
    r"(?:[ \t]++(?:\"[^\"\n]*+\"|'[^'\n]*+'|\([^()\n]*+\)))?[ \t]*+"
)
_LOOKS_LIKE_ADDRESS = re.compile(r"[:/#@?%&\\]|\.[a-z]{2}", _FLAGS)

_ENTITY = re.compile(r"&(?:#\d{1,7}|#x[0-9a-f]{1,6}|[a-z][a-z0-9]{1,31});", _FLAGS)
_ENTITY_BEGINS = re.compile(r"&(?:#(?:\d{0,7}|x[0-9a-f]{0,6})|[a-z][a-z0-9]{0,31})?\Z", _FLAGS)
_IN_AN_ADDRESS = re.compile(r"[a-z0-9:/.]+", _FLAGS)

_AUTOLINK = re.compile(r"<([a-z][a-z0-9+.\-]{1,31}:[^\s<>]*+)>", _FLAGS)
_MAIL = re.compile(r"<([^\s<>@]++@[^\s<>]++)>")
_REMARK = re.compile(r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<!(?!--|\[)[^>]*+>", re.DOTALL)
_TAG = re.compile(
    r"</?(?P<name>[a-z][a-z0-9\-]*+)"
    r"(?P<rest>(?:\s++[^\s\"'=<>/`]++(?:\s*+=\s*+(?:\"[^\"]*+\"|'[^']*+'|[^\s\"'=<>`]++))?)*+)"
    r"\s*+/?>",
    _FLAGS,
)
# What may still become one of these four when more text comes.
_ANGLE_BEGINS = re.compile(r"</?[a-z][a-z0-9\-]*+[\s/>]|<[^\s<>]*+\Z|<[!?]", _FLAGS)
_ADDRESS_START = re.compile(r"(?<![a-z])https?://|(?<![a-z0-9])www\.", _FLAGS)
_BARE_ADDRESS = re.compile(rf"[^\s<>`\[\]|\\\"]{{0,{_LONGEST_ADDRESS + 1}}}+")
_AFTER_ADDRESS = ".,;:!?)'*_~"  # what a sentence puts behind an address
_NOT_IN_ADDRESS = re.compile(r"[\s<>()\"`\\|\[\]]")

# With one of these names it is HTML; `List<String>` and `x<y>` are not.
_HTML_NAMES = frozenset(
    "a abbr acronym address applet area article aside audio b base basefont bdi bdo bgsound big "
    "blink blockquote body br button canvas caption center cite code col colgroup data datalist dd "
    "del details dfn dialog dir div dl dt em embed fieldset figcaption figure font footer form "
    "frame frameset h1 h2 h3 h4 h5 h6 head header hgroup hr html i iframe image img input ins kbd "
    "label legend li link main map mark marquee math menu meta meter nav nobr noembed noframes "
    "noscript object ol optgroup option output p param picture plaintext pre progress q rp rt "
    "ruby s samp script search section select slot small source span strike strong style sub "
    "summary sup svg table tbody td template textarea tfoot th thead time title tr track tt u ul "
    "var video wbr xmp".split()
)

# For text that is probably code: what could be active gets a space inside, and nothing is lost.
_DEFUSE = [
    (re.compile(r"<(?=[a-z/!?])", _FLAGS), "< "),
    (re.compile(r"\](?=[(:])"), "] "),
    (re.compile(r"!(?=\[)"), "! "),
    (re.compile(r"&(?=[#a-z])", _FLAGS), "& "),
    (re.compile(r"(?<![a-z])(https?)(?=\\?:)", _FLAGS), r"\1 "),
    (re.compile(r"(?<![a-z0-9])(www)(?=\\?\.)", _FLAGS), r"\1 "),
]


def _defused(text: str) -> str:
    for pattern, replacement in _DEFUSE:
        text = pattern.sub(replacement, text)
    return text


def _canonical(address: str) -> str:
    """The address with every character encoded that could end it early in Markdown."""
    return _NOT_IN_ADDRESS.sub(lambda match: f"%{ord(match.group()):02X}", address)


class _Kind(Enum):
    TEXT = auto()
    GAP = auto()  # something was taken out here
    LINK = auto()  # a "[" that may still begin a link
    IMAGE = auto()  # a "![" that may still begin an image
    ADDRESS = auto()  # an allowed address, as "<address>"


@dataclass(slots=True)
class _Piece:
    kind: _Kind
    text: str
    number: int  # its place among all pieces
    start: int  # where it stands in the whole input
    leads: bool = False  # nothing but list and quote marks stands before it on its line


@dataclass(slots=True)
class _Fence:
    """A block of code between two lines of backticks or tildes."""

    certain: bool  # code for every reader of Markdown, so it is passed on unread
    closing: re.Pattern[str]
    inside_line: bool = False  # the beginning of the current line has been passed on


class _More(Enum):
    NEEDED = auto()


_MORE = _More.NEEDED


class StreamSanitizer:
    """Takes the text of one answer piece by piece and gives back what may be shown.

    ``feed`` holds back anything unfinished, so nothing it returned ever has to be taken back.
    ``close`` gives the rest. The result is the same however the text is split.
    """

    def __init__(self, allowed_urls: Iterable[str]) -> None:
        self._allowed: dict[str, str] = {}  # as it was given, and as it is written
        for url in allowed_urls:
            if re.match(r"https?://[^\s/]", url, _FLAGS) and len(url) <= _LONGEST_ADDRESS:
                self._allowed[url] = self._allowed[_canonical(url)] = _canonical(url)
        self._return = ""  # a carriage return whose newline may still come
        self._buffer = ""
        self._at = 0  # the buffer is read up to here
        self._offset = 0  # where the buffer starts in the whole input
        self._look_again_at = 0  # how long the unread part must be before it is read again

        self._line_begins = True
        self._fence: _Fence | None = None
        self._sure = True  # no block of code may be open that is not known here
        self._ticks_unclear = False  # in this paragraph, backticks may pair otherwise than here
        self._line_is_blank = True
        self._leads = True

        self._pieces: list[_Piece] = []  # not passed on: an open bracket stands before them
        self._first = 0  # the number of the first of them
        self._open: list[_Piece] = []

        self._out: list[str] = []
        self._tail = ""
        self._gap = False
        self._line: list[str] = []  # the current line of the result

    def feed(self, text: str) -> str:
        self._take(text)
        if len(self._buffer) - self._at < self._look_again_at:
            return ""
        return self._read(final=False)

    def close(self) -> str:
        self._buffer += "\n" if self._return else ""
        self._return = ""
        return self._read(final=True)

    # ---- reading ---------------------------------------------------------------------------------

    def _take(self, text: str) -> None:
        text = self._return + _CONTROL.sub("", text)
        self._return = "\r" if text.endswith("\r") else ""
        text = text.removesuffix("\r") if self._return else text
        self._buffer += text.replace("\r\n", "\n").replace("\r", "\n")

    def _read(self, final: bool) -> str:
        while self._at < len(self._buffer):
            if self._fence is not None:
                moved = self._read_fence(self._fence, final)
            elif self._line_begins:
                moved = self._read_line_start(final)
            else:
                moved = self._read_inline(final)
            if not moved:
                break
            self._pass_on()
        if final:
            self._end_paragraph()
        held = len(self._buffer) - self._at
        # What is held back is read again from its beginning. Waiting until it has doubled keeps
        # the work in proportion to the length of the text.
        self._look_again_at = 2 * held if held > _REACH else 0
        cut = max(0, self._at - 1)  # one character stays, for patterns that look at it
        self._buffer, self._offset, self._at = (
            self._buffer[cut:],
            self._offset + cut,
            self._at - cut,
        )
        shown = "".join(self._out)
        self._out.clear()
        return shown

    def _read_line_start(self, final: bool) -> bool:
        """See whether the line opens a block of code; the line itself is read afterwards."""
        buffer, at = self._buffer, self._at
        match = _LEAD.match(buffer, at)
        lead_end = match.end() if match else at
        run = _FENCE_RUN.match(buffer, lead_end)
        end = run.end() if run else lead_end
        if end == len(buffer) and not final:
            return False
        marks = run.group() if run else ""
        if marks.startswith("$$"):  # a block of mathematics can hold lines that look like fences
            self._sure = False
        if marks.startswith("$") or len(marks) < 3:
            self._line_begins = False
            return True
        line_end = buffer.find("\n", end)
        if line_end == -1:
            if not final:
                return False
            line_end = len(buffer)
        if marks[0] == "`" and "`" in buffer[end:line_end]:
            self._line_begins = False  # code inside a line
            return True
        self._end_paragraph()
        certain = self._sure and lead_end == at and not any(self._line)
        closing = rf"{marks[0]}{{{len(marks)},}}[ \t]*"
        self._fence = _Fence(certain, re.compile((" {0,3}" if certain else r"[ \t>]*") + closing))
        self._sure = certain
        self._write_line(self._fence, buffer[at:line_end], line_end)
        return True

    def _write_line(self, fence: _Fence, line: str, line_end: int) -> None:
        """Pass on a line of a block of code, with its newline if it has one."""
        ends = line_end < len(self._buffer)
        self._write((line if fence.certain else _defused(line)) + "\n" * ends, in_fence=True)
        self._at = line_end + ends

    def _read_fence(self, fence: _Fence, final: bool) -> bool:
        line_end = self._buffer.find("\n", self._at)
        ends = line_end != -1 or final
        line_end = len(self._buffer) if line_end == -1 else line_end
        line = self._buffer[self._at : line_end]
        if not ends and not fence.inside_line:
            if not fence.certain or _MAY_CLOSE_FENCE.fullmatch(line):
                return False
        closes = ends and not fence.inside_line and fence.closing.fullmatch(line)
        self._write_line(fence, line, line_end)
        fence.inside_line = not ends
        if closes:
            self._fence = None
            self._line_begins = True
            self._ticks_unclear = not fence.certain
        return True

    def _read_inline(self, final: bool) -> bool:
        buffer, at = self._buffer, self._at
        match = _SPECIAL.search(buffer, at)
        if match is None or match.start() > at:
            end = match.start() if match else len(buffer)
            if match is None and not final:
                begins = _ADDRESS_BEGINS.search(buffer, max(at, end - 8))
                end = begins.start() if begins else end
            if end > at:
                self._add(buffer[at:end])
                self._at = end
            return end > at
        mark = match.group()
        if len(mark) > 1:
            return self._read_address(match.end(), final)
        if mark == "\n":
            return self._read_newline()
        if mark == "$":  # mathematics can hold a backtick
            self._ticks_unclear = True
            return self._literal(1)
        if mark == "`":
            return self._read_ticks(final)
        if at + 1 == len(buffer) and not final:
            return False  # each of the others depends on the next character
        following = buffer[at + 1 : at + 2]
        if mark == "\\":
            return self._read_escape(following)
        if mark == "!":
            return self._read_opener(_Kind.IMAGE, "![") if following == "[" else self._literal(1)
        if mark == "[":
            return self._read_opener(_Kind.LINK, "[")
        if mark == "]":
            return self._read_closer(following, final)
        if mark == "&":
            return self._read_entity(final)
        return self._read_angle(final)

    # ---- single things ---------------------------------------------------------------------------

    def _literal(self, length: int) -> bool:
        self._add(self._buffer[self._at : self._at + length])
        self._at += length
        return True

    def _drop(self, end: int) -> bool:
        """Leave out the input up to ``end``."""
        self._add_gap()
        self._at = end
        return True

    def _read_newline(self) -> bool:
        blank = self._line_is_blank
        self._literal(1)
        self._line_begins = self._line_is_blank = self._leads = True
        if blank:
            self._end_paragraph()
        return True

    def _read_ticks(self, final: bool) -> bool:
        """Code inside a line: up to the next run of as many backticks."""
        buffer, at = self._buffer, self._at
        opening = _TICKS.match(buffer, at)
        assert opening is not None
        if opening.end() == len(buffer) and not final:
            return False
        line_end = buffer.find("\n", at)
        if line_end == -1 and not final:
            line_end = len(buffer)
            known = False
        else:
            line_end = len(buffer) if line_end == -1 else line_end
            known = True
        for closing in _TICKS.finditer(buffer, opening.end(), line_end):
            if closing.end() == len(buffer) and not known:
                return False
            if len(closing.group()) == len(opening.group()):
                content = buffer[opening.end() : closing.start()]
                # A table is cut at every "|", also between two backticks.
                if "|" in content:
                    self._ticks_unclear = True
                if self._ticks_unclear:
                    content = _defused(content)
                self._add(opening.group() + content + closing.group())
                self._at = closing.end()
                return True
        if not known:
            return False
        self._ticks_unclear = True
        return self._literal(len(opening.group()))

    def _read_escape(self, following: str) -> bool:
        if following and following in ":/." and _JOINS.search(self._before() + following):
            return self._drop(self._at + 1)  # "https\:" would still be made a link
        if following and following.isascii() and not following.isalnum() and following != "\n":
            self._ticks_unclear = self._ticks_unclear or following == "`"
            return self._literal(2)
        return self._literal(1)

    def _read_entity(self, final: bool) -> bool:
        match = _ENTITY.match(self._buffer, self._at)
        if match is None:
            if not final and _ENTITY_BEGINS.match(self._buffer, self._at):
                return False
            return self._literal(1)
        means = html.unescape(match.group())
        if _IN_AN_ADDRESS.fullmatch(means):
            self._drop(match.end())
            self._add(means)
            self._add_gap()
            return True
        return self._literal(len(match.group()))

    def _read_address(self, start_end: int, final: bool) -> bool:
        """``https://…`` or ``www.…``. An allowed one is written ``<…>``: then it is certain where
        it ends."""
        match = _BARE_ADDRESS.match(self._buffer, self._at)
        run = match.group() if match else ""
        if len(run) <= _LONGEST_ADDRESS:
            if self._at + len(run) == len(self._buffer) and not final:
                return False
            for url in sorted(self._allowed, key=len, reverse=True):
                if run.startswith(url) and not run[len(url) :].strip(_AFTER_ADDRESS):
                    self._add_address(self._allowed[url])
                    return self._drop(self._at + len(url))
        return self._drop(start_end)

    def _read_angle(self, final: bool) -> bool:
        """An address in angle brackets, HTML, or a plain "less than"."""
        rest = self._buffer[self._at : self._at + _REACH]
        blank = _BLANK_LINE.search(rest)
        region = rest[: blank.start()] if blank else rest
        end = self._at
        if match := _AUTOLINK.match(region) or _MAIL.match(region):
            address = match.group(1)
            allowed = self._allowed.get(address) or self._allowed.get(html.unescape(address))
            self._add_gap()
            if allowed:
                self._add_address(allowed)
            else:
                self._add(_defused(_ADDRESS_START.sub("", address)))
                self._ticks_unclear = self._ticks_unclear or "`" in address
            return self._drop(end + match.end())
        if match := _REMARK.match(region):
            return self._drop(end + match.end())
        if match := _TAG.match(region):
            name, attributes = match["name"].lower(), match["rest"]
            if name in _HTML_NAMES or "=" in attributes:
                self._drop(end + match.end())
                if name == "br":
                    self._add(" ")
                return True
        elif _ANGLE_BEGINS.match(region):
            if blank is None and len(rest) < _REACH and not final:
                return False
        self._literal(1)
        if self._buffer[self._at : self._at + 1].isalpha() or self._starts("/", "!", "?"):
            self._add(" ")
        return True

    def _starts(self, *marks: str) -> bool:
        return self._buffer.startswith(marks, self._at)

    # ---- brackets --------------------------------------------------------------------------------

    def _read_opener(self, kind: _Kind, mark: str) -> bool:
        leads = self._leads
        self._add(mark, kind)
        self._pieces[-1].leads = leads
        self._open.append(self._pieces[-1])
        self._at += len(mark)
        return True

    def _read_closer(self, following: str, final: bool) -> bool:
        """The ``]`` that may end a link, an image or the name of a definition."""
        opener = self._open[-1] if self._open else None
        if opener is None:
            self._literal(1)
            if following in ("(", ":"):
                self._add(" ")
            return True
        shown = "".join(piece.text for piece in self._pieces[opener.number - self._first + 1 :])
        numbers = _NUMBERS.fullmatch(shown) is not None
        if following == "(":
            target = self._target(self._at + 1, final)
            if target is _MORE:
                return False
            return self._close_target(opener, target, shown, numbers)
        if opener.kind is _Kind.IMAGE:
            if numbers:  # "It works![1]" is a citation; no image can have such a name
                self._open.pop().kind = _Kind.TEXT
                return self._literal(1)
            end = self._end_of_label(final) if following == "[" else self._at + 1
            return False if end is _MORE else self._take_out(opener, end)
        if following == ":" and opener.leads and not shown.startswith("^"):
            return self._close_definition(opener, numbers, final)
        self._open.pop()
        return self._literal(1)

    def _end_of_label(self, final: bool) -> int | _More:
        """Where "[label]" behind the ``]`` ends; right behind the ``]`` when it is none."""
        rest = self._buffer[self._at + 1 : self._at + _REACH]
        blank = _BLANK_LINE.search(rest)
        label = _LABEL.match(rest[: blank.start()] if blank else rest)
        if label is None and blank is None and len(rest) < _REACH - 1 and not final:
            return _MORE
        return self._at + 1 + (label.end() if label else 0)

    def _take_out(self, opener: _Piece, end: int) -> bool:
        """Leave out everything from ``opener`` to ``end``."""
        self._open.pop()
        del self._pieces[opener.number - self._first :]
        return self._drop(end)

    def _close_target(
        self, opener: _Piece, target: tuple[int, str] | None, shown: str, numbers: bool
    ) -> bool:
        """``](…)``, with where it ends and its address, or None when Markdown sees no link."""
        if target is not None:
            end, address = target
            if opener.kind is _Kind.IMAGE:
                return self._take_out(opener, end)
            plain = html.unescape(re.sub(r"\\([^\w\s])", r"\1", address))
            allowed = self._allowed.get(address) or self._allowed.get(plain)
            if not shown.strip() and (allowed or _LOOKS_LIKE_ADDRESS.search(address)):
                return self._take_out(opener, end)
            if numbers and (allowed or _LOOKS_LIKE_ADDRESS.search(address)):
                self._open.pop()  # a citation that the model made a link: "[1](https://…)"
                self._add("]")
                return self._drop(end)
            if allowed:
                self._open.pop()
                for piece in self._pieces[opener.number - self._first + 1 :]:
                    if piece.kind is _Kind.ADDRESS:  # a link holds no other link
                        piece.kind = _Kind.TEXT
                        piece.text = _ADDRESS_START.sub("", piece.text[1:-1])
                # With "<…>" the address ends where it should even if Markdown sees no link here,
                # because a block or a piece of code begins inside the text.
                self._add(f"](<{allowed}>)")
                self._open = [other for other in self._open if other.kind is _Kind.IMAGE]
                return self._drop(end)
            if _LOOKS_LIKE_ADDRESS.search(address):
                self._open.pop()
                opener.kind, opener.text = _Kind.GAP, ""
                return self._drop(end)
        self._open.pop()
        self._literal(1)
        self._add(" ")
        return True

    def _close_definition(self, opener: _Piece, numbers: bool, final: bool) -> bool:
        """``[name]: https://…`` at the beginning of a line gives an address to every ``[name]``."""
        line_end = self._buffer.find("\n", self._at)
        if line_end == -1:
            if not final:
                return False
            line_end = len(self._buffer)
        rest = _REST_OF_DEFINITION.fullmatch(self._buffer, self._at + 1, line_end)
        if rest and not numbers and _LOOKS_LIKE_ADDRESS.search(rest["address"]):
            return self._take_out(opener, line_end)
        self._open.pop()
        self._literal(1)
        return self._drop(self._at + 1)  # without its colon it defines nothing

    def _target(self, at: int, final: bool) -> tuple[int, str] | None | _More:
        """Read ``(address "title")`` at ``at``. None when it is not one."""
        buffer = self._buffer
        missing = None if final else _MORE

        def skip(position: int) -> int:
            match = _GAP_IN_TARGET.match(buffer, position)
            return match.end() if match else position

        at = skip(at + 1)
        if at == len(buffer):
            return missing
        if buffer[at] == "<":
            match = _ANGLED.match(buffer, at)
            if match is None or len(match.group()) > _LONGEST_ADDRESS:
                closed = re.compile(r"[\n<>]").search(buffer, at + 1)
                return None if closed or len(buffer) - at > _LONGEST_ADDRESS else missing
            address, after = match.group(1), match.end()
        else:
            match = _DESTINATION.match(buffer, at)
            assert match is not None
            address, after = match.group(), match.end()
            if self._runs_out(after):
                return missing
        at = skip(after)
        if at == len(buffer):
            return missing
        if buffer[at] != ")":
            if at == after or buffer[at] not in "\"'(":
                return None
            title = _TITLE.match(buffer, at)
            if title is None or title.end() - at > _REACH:
                known = len(buffer) - at > _REACH or _BLANK_LINE.search(buffer, at)
                return None if known else missing
            if _BLANK_LINE.search(title.group()):
                return None
            at = skip(title.end())
            if at == len(buffer):
                return missing
            if buffer[at] != ")":
                return None
        return at + 1, address

    def _runs_out(self, at: int) -> bool:
        """Whether an address that was read up to ``at`` may go on with the next piece of text: it
        ends with the buffer, or stands before a bracket whose partner is not there yet."""
        buffer = self._buffer
        if at == len(buffer) or buffer.startswith("\\", at):
            return at >= len(buffer) - 1
        if buffer[at] != "(":
            return False
        depth = 0
        for position in range(at, min(len(buffer), at + _LONGEST_ADDRESS)):
            character = buffer[position]
            depth += (character == "(") - (character == ")")
            if character.isspace() or depth == 0 or depth > 2:
                return False
        return len(buffer) < at + _LONGEST_ADDRESS

    # ---- writing ---------------------------------------------------------------------------------

    def _add(self, text: str, kind: _Kind = _Kind.TEXT) -> None:
        self._pieces.append(
            _Piece(kind, text, self._first + len(self._pieces), self._offset + self._at)
        )
        if text != "\n":
            self._line_is_blank = self._line_is_blank and not text.strip(" \t")
            lead = _LEAD.fullmatch(text) if self._leads else None
            self._leads = lead is not None

    def _add_gap(self) -> None:
        if not self._pieces or self._pieces[-1].kind is not _Kind.GAP:
            self._pieces.append(
                _Piece(_Kind.GAP, "", self._first + len(self._pieces), self._offset + self._at)
            )

    def _add_address(self, address: str) -> None:
        self._add_gap()
        self._add(f"<{address}>", _Kind.ADDRESS)

    def _before(self) -> str:
        """The end of the text so far, passed on or not."""
        text = ""
        for piece in reversed(self._pieces):
            text = piece.text + text
            if len(text) >= _LONGEST_JOIN:
                return text
        return self._tail + text

    def _end_paragraph(self) -> None:
        """No bracket and no backtick reaches past this point."""
        self._open.clear()
        self._ticks_unclear = False
        self._pass_on()

    def _pass_on(self) -> None:
        """Write what no open bracket can change any more."""
        position = self._offset + self._at
        while self._open and position - self._open[0].start > _REACH:
            self._open.pop(0)
        ready = self._open[0].number - self._first if self._open else len(self._pieces)
        if not ready:
            return
        for piece in self._pieces[:ready]:
            if piece.kind is _Kind.GAP:
                self._gap = True
            else:
                # An image that nothing ended here could still be ended by a link further on.
                self._write("! [" if piece.kind is _Kind.IMAGE else piece.text)
        del self._pieces[:ready]
        self._first += ready

    def _write(self, text: str, in_fence: bool = False) -> None:
        if not text:
            return
        if self._gap and _JOINS.search(self._tail + text[0]):
            text = " " + text
        self._gap = False
        self._out.append(text)
        self._tail = (self._tail + text[-_LONGEST_JOIN:])[-_LONGEST_JOIN:]
        if in_fence:
            self._line = []
            return
        first, *more = text.split("\n")
        self._line.append(first)
        for line in more:
            # A line that became a fence only because something before it was taken out.
            if _FENCE_LINE.match("".join(self._line)):
                self._sure = False
            self._line = [line]


def sanitize(text: str, allowed_urls: Iterable[str]) -> str:
    """The same for a text that is complete."""
    sanitizer = StreamSanitizer(allowed_urls)
    return sanitizer.feed(text) + sanitizer.close()
