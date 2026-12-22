"""Chunks that follow the structure of a document: its headings, blocks and tables.

A heading closes a chunk. Paragraphs, list items and code are collected until the next one would
pass the target; only a block that is too long by itself is cut, between sentences (code between
lines), and only those pieces overlap. A table is never mixed with text: it is one chunk, or it
is split between rows, and every piece repeats the caption and the header.

A chunk "fits" when its section together with its text is at most ``target`` tokens, and the text
is at most ``MAX_CHARACTERS_PER_TOKEN`` characters for each of them. Only a single row of a table
that is too long by itself goes over.
"""

import re
from bisect import bisect_left
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate
from typing import Literal

from research_assistant.chunking.fixed import cut_inside_word
from research_assistant.chunking.model import MAX_CHARACTERS_PER_TOKEN, Chunk, CountTokens
from research_assistant.parsing.model import Block, ParsedDocument, TableData

# A heading path or a caption that is repeated in front of chunks is at most this long.
_REPEATED_CHARACTERS = 200
_WORD = re.compile(r"\S+")
_LINE = re.compile(r"[^\n]+")
# The end of a sentence. It only starts at the first mark of a run, so that a long row of dots
# (the leaders of a table of contents) is looked at once.
_SENTENCE_END = re.compile(r"(?<![.!?])[.!?]+[\"'\u201d\u2019)\]]*(?=\s)")
_LAST_WORD = re.compile(r"[^\s(\[\"']*\Z")
_NUMBER = re.compile(r"\d+(?:\.\d+)*")
_ABBREVIATIONS = frozenset(
    "al approx cf dr e.g eq eqs etc fig figs i.e mr mrs ms no pp prof ref refs resp sec st tab "
    "vol vs".split()
)
_TABLE_NUMBER = re.compile(r"(?i:table)\s+((?:[A-Z]\.?)?\d+(?:\.\d+)*|[IVXL]+)\b")


def table_markdown(table: TableData, rows: slice | None = None) -> str:
    """The caption and the table in Markdown, with all rows or those of ``rows``.

    A table without a header row gets an empty one, as Markdown needs one.
    """
    width = _width(table)
    lines = [_head(table.header, width)]
    lines += [_line(row, width) for row in table.rows[rows or slice(None)]]
    return _captioned((table.caption or "").strip(), "\n".join(lines))


def table_search_text(table: TableData, rows: slice | None = None) -> str:
    """One line for each row, every value with the name of its column:
    ``Model: base; Dropout: 0.1``. A table with a header and no rows gives the names."""
    names = [_flat(name) for name in table.header or []]
    if not table.rows:
        return "; ".join(name for name in names if name)
    lines = [_pairs(names, row) for row in table.rows[rows or slice(None)]]
    return "\n".join(line for line in lines if line)


def chunk_structural(
    doc: ParsedDocument, count: CountTokens, target: int = 350, overlap: int = 50
) -> list[Chunk]:
    """Cut ``doc`` into chunks along its structure (see the module). ``count`` is the only access
    to the tokenizer; every limit is checked on the finished text."""
    if target < 1 or not 0 <= overlap < target:
        raise ValueError("target must be positive and overlap must be at least 0 and below target")
    splitter = _Splitter(count, target, overlap, any(_is_heading(b) for b in doc.blocks))
    return splitter.split(doc.blocks)


# ---- tables as text --------------------------------------------------------------------------


def _flat(value: str) -> str:
    """A cell on one line: a line break would end its row."""
    return " ".join(value.splitlines())


def _width(table: TableData) -> int:
    return max(len(table.header or []), max(map(len, table.rows), default=0), 1)


def _line(cells: list[str], width: int) -> str:
    """One row of a Markdown table. A pipe in a cell is escaped, so it cannot add a column."""
    padded = [_flat(cell).replace("|", "\\|") for cell in cells] + [""] * (width - len(cells))
    return f"| {' | '.join(padded)} |"


def _head(header: list[str] | None, width: int) -> str:
    return f"{_line(header or [], width)}\n{_line(['---'] * width, width)}"


def _pairs(names: list[str], row: list[str]) -> str:
    named = []
    for column, cell in enumerate(row):
        value = _flat(cell)
        if value.strip():
            name = names[column] if column < len(names) else ""
            named.append(f"{name}: {value}" if name else value)
    return "; ".join(named)


def _captioned(caption: str, body: str) -> str:
    return "\n\n".join(part for part in (caption, body) if part)


# ---- the splitter ----------------------------------------------------------------------------


@dataclass
class _Heading:
    level: int
    text: str  # as it stands in the section path: a very long one is shortened
    covered: bool = False  # some chunk holds it


@dataclass(frozen=True)
class _Item:
    """A block of text, or a piece of one."""

    text: str
    page: int | None
    number: int  # the place of the block in the file, from 1
    kind: str


@dataclass(frozen=True)
class _Atom:
    """A part of a long block that is never cut further."""

    start: int
    end: int
    begins: bool  # a sentence, or a line of code, starts here


def _is_heading(block: Block) -> bool:
    return block.kind == "heading" and bool(block.text.strip())


class _Splitter:
    def __init__(self, count: CountTokens, target: int, overlap: int, has_headings: bool) -> None:
        self._count = count
        self._target = target
        self._overlap = overlap
        self._max_characters = target * MAX_CHARACTERS_PER_TOKEN
        self._has_headings = has_headings
        self._stack: list[_Heading] = []
        self._chunks: list[Chunk] = []

    def split(self, blocks: list[Block]) -> list[Chunk]:
        run: list[_Item] = []  # the text blocks since the last heading or table
        tables = 0
        for number, block in enumerate(blocks, start=1):
            item = _Item(block.text, block.page, number, block.kind)
            if block.kind == "heading":
                if not _is_heading(block):
                    continue
                self._text(run)
                run = []
                level = block.level or 1
                self._close(level)
                full = block.text.strip()
                short = self._shortened(full)
                if short != full:  # the path cannot hold it all: it is text of its section too
                    run = [replace(item, kind="paragraph")]
                self._stack.append(_Heading(level, short, covered=short != full))
            elif block.table is not None:
                if block.text.strip():
                    run.append(replace(item, kind="paragraph"))
                self._text(run)
                run = []
                self._table(block.table, block.page, number, tables)
                tables += 1
            elif block.text.strip():
                run.append(item)
        self._text(run)
        self._close(0)
        return self._chunks

    # ---- headings ----------------------------------------------------------------------------

    def _shortened(self, text: str) -> str:
        """A heading or caption that leaves room for the text of a chunk."""
        short = text[:_REPEATED_CHARACTERS]
        limit = max(self._target // 3, 3)
        while len(short) > 1 and self._count(short) > limit:
            short = short[: len(short) * 3 // 4]
        return text if short == text else short.rstrip()

    def _path(self) -> list[_Heading]:
        """The headings that the section names: the innermost, and as many around it as fit."""
        for first in range(len(self._stack)):
            path = " > ".join(heading.text for heading in self._stack[first:])
            if first == len(self._stack) - 1 or self._shortened(path) == path:
                return self._stack[first:]
        return []

    def _section(self, number: int) -> str | None:
        """The heading path; in a file without headings, the number of the paragraph."""
        if not self._has_headings:
            return f"Paragraph {number}"
        return " > ".join(heading.text for heading in self._path()) or None

    def _close(self, level: int) -> None:
        """End the sections of this level and deeper. A heading that no chunk names (nothing
        stands under it) becomes a chunk of its own."""
        while self._stack and self._stack[-1].level >= level:
            heading = self._stack.pop()
            if not heading.covered:
                section = " > ".join(h.text for h in self._path()) or None
                self._add("text", heading.text, heading.text, section, (None,))

    # ---- chunks ------------------------------------------------------------------------------

    def _add(
        self,
        kind: Literal["text", "table"],
        display: str,
        search: str,
        section: str | None,
        pages: tuple[int | None, ...],
        label: str | None = None,
        table_index: int | None = None,
        part_index: int | None = None,
    ) -> None:
        for heading in self._path():
            heading.covered = True
        numbered = [page for page in pages if page is not None]
        self._chunks.append(
            Chunk(
                ordinal=len(self._chunks),
                kind=kind,
                display_text=display,
                search_text=search,
                page_start=min(numbered) if numbered else None,
                page_end=max(numbered) if numbered else None,
                section=section,
                label=label,
                table_index=table_index,
                part_index=part_index,
                token_count=self._count(display),
            )
        )

    def _fits(self, section: str | None, text: str) -> bool:
        if len(text) > self._max_characters:  # checked first: the tokenizer never sees more
            return False
        return self._count(f"{section}\n{text}" if section else text) <= self._target

    # ---- text --------------------------------------------------------------------------------

    def _text(self, run: list[_Item]) -> None:
        group: list[_Item] = []  # blocks that fit on their own, to be packed together
        for item in run:
            section = self._section(item.number)
            if self._fits(section, item.text):
                group.append(item)
                continue
            self._pack(group)
            pieces = self._cut(item, section)
            for piece in pieces[:-1]:
                self._add("text", piece, piece, section, (item.page,))
            group = [replace(item, text=pieces[-1])]  # what follows may join the last piece
        self._pack(group)

    def _pack(self, items: list[_Item]) -> None:
        """Make chunks of whole blocks: each takes as many as fit."""
        # Where each block would end if all were one text, with two characters between them.
        ends = list(accumulate((len(item.text) + 2 for item in items), initial=0))
        first = 0
        while first < len(items):
            section = self._section(items[first].number)

            def fits(last: int, first: int = first, section: str | None = section) -> bool:
                if ends[last + 1] - ends[first] - 2 * (last - first + 1) > self._max_characters:
                    return False
                return self._fits(section, _joined(items[first : last + 1]))

            last = _furthest(first, len(items), fits)
            text = _joined(items[first : last + 1])
            pages = tuple(item.page for item in items[first : last + 1])
            self._add("text", text, text, section, pages)
            first = last + 1

    def _cut(self, item: _Item, section: str | None) -> list[str]:
        """The pieces of a block that is too long, each overlapping the one before."""
        text = item.text
        atoms = list(self._atoms(text, item.kind == "code", section))

        def fits(first: int, last: int) -> bool:
            start, end = atoms[first].start, atoms[last].end
            return end - start <= self._max_characters and self._fits(section, text[start:end])

        pieces: list[str] = []
        first = 0
        while True:
            last = _furthest(first, len(atoms), partial(fits, first))
            pieces.append(text[atoms[first].start : atoms[last].end])
            if last == len(atoms) - 1:
                return pieces
            first = self._overlapping(text, atoms, first, last, item.kind == "code", fits)

    def _overlapping(
        self,
        text: str,
        atoms: list[_Atom],
        first: int,
        last: int,
        code: bool,
        fits: Callable[[int, int], bool],
    ) -> int:
        """The atom the piece after ``first .. last`` starts with: the earliest sentence (line of
        code) whose text up to ``last`` is at most the overlap, or else the earliest word. It
        leaves room for the atom after ``last``, so every piece holds something new."""
        end = atoms[last].end

        def short_enough(index: int) -> bool:
            start = atoms[index].start
            return (
                end - start <= self._overlap * MAX_CHARACTERS_PER_TOKEN
                and self._count(text[start:end]) <= self._overlap
                and fits(index, last + 1)
            )

        inside = range(first + 1, last + 1)
        earliest = first + 1 + bisect_left(inside, True, key=short_enough)
        for index in range(earliest, last + 1):
            if atoms[index].begins:
                return index
        return last + 1 if code else earliest

    def _atoms(self, text: str, code: bool, section: str | None) -> Iterator[_Atom]:
        """Sentences, or lines of code. One that is too long by itself is cut between words, and a
        word that is too long inside it."""

        def fits(start: int, end: int) -> bool:
            return end - start <= self._max_characters and self._fits(section, text[start:end])

        def with_section(piece: str) -> int:
            return self._count(f"{section}\n{piece}" if section else piece)

        for start, end in _lines(text) if code else _sentences(text):
            if fits(start, end):
                yield _Atom(start, end, True)
                continue
            begins = True
            for word in _WORD.finditer(text, start, end):
                left, right = word.span()
                if code and begins and fits(start, right):
                    left = start  # the indent of the line stays
                while not fits(left, right):
                    limit = min(right, left + self._max_characters)
                    stop = cut_inside_word(text, left, limit, self._target, with_section)
                    yield _Atom(left, stop, begins)
                    left, begins = stop, False
                yield _Atom(left, right, begins)
                begins = False

    # ---- tables ------------------------------------------------------------------------------

    def _table(self, table: TableData, page: int | None, number: int, index: int) -> None:
        section = self._section(number)
        caption = (table.caption or "").strip()
        short = self._shortened(caption)
        label = _label(caption, page, section)
        header, rows = table.header, table.rows
        width = _width(table)
        names = [_flat(name) for name in header or []]
        if header is not None:
            head, named = _head(header, width), "; ".join(name for name in names if name)
            if not (
                self._fits(section, _captioned(short, head))
                and self._fits(section, _captioned(short, named))
            ):  # too large to repeat: kept once, as the first row
                rows = [header, *rows]
                header, names = None, []
        head = _head(header, width)
        lines = [_line(row, width) for row in rows]
        searched = [_pairs(names, row) for row in rows]
        line_ends = list(accumulate((len(line) + 1 for line in lines), initial=0))
        search_ends = list(accumulate((len(line) + 1 for line in searched), initial=0))

        def piece(caption: str, first: int, stop: int) -> tuple[str, str]:
            """The two texts of the rows ``first`` up to ``stop``."""
            display = _captioned(caption, "\n".join([head, *lines[first:stop]]))
            found = "\n".join(line for line in searched[first:stop] if line)
            if not rows:
                found = "; ".join(name for name in names if name)
            return display, _captioned(caption, found)

        def fits(caption: str, first: int, stop: int) -> bool:
            if max(line_ends[stop] - line_ends[first], search_ends[stop] - search_ends[first]) > (
                self._max_characters + 1
            ):
                return False
            return all(self._fits(section, text) for text in piece(caption, first, stop))

        # The full caption goes with the first piece when it fits there; if not, it is text of
        # its own, and every piece has the short one.
        full = caption
        if full != short and not fits(full, 0, min(1, len(rows))):
            self._text([_Item(caption, page, number, "paragraph")])
            full = short

        first, part = 0, 0
        while True:
            shown = full if part == 0 else short

            def holds(last: int, shown: str = shown, first: int = first) -> bool:
                return fits(shown, first, last + 1)

            stop = 1 + _furthest(first, len(rows), holds) if rows else 0
            display, search = piece(shown, first, stop)
            self._add("table", display, search, section, (page,), label, index, part)
            first, part = stop, part + 1
            if first >= len(rows):
                return


def _label(caption: str, page: int | None, section: str | None) -> str:
    found = _TABLE_NUMBER.match(caption)
    if found:
        return f"Table {found[1]}"
    if page is not None:
        return f"Table on page {page}"
    return f"Table in {section}" if section else "Table"


def _joined(items: list[_Item]) -> str:
    """Blocks as one text: a blank line between them, a line break between list items."""
    parts = [items[0].text] if items else []
    for before, item in zip(items, items[1:], strict=False):
        parts.append("\n" if before.kind == item.kind == "list_item" else "\n\n")
        parts.append(item.text)
    return "".join(parts)


def _furthest(first: int, stop: int, fits: Callable[[int], bool]) -> int:
    """The largest index below ``stop`` that ``fits``, where ``first`` is taken in any case and
    nothing fits after the first index that does not. It asks a number of times that grows with
    the logarithm of the answer only."""
    low, step = first, 1
    while True:  # gallop forward until an index does not fit
        probe = min(low + step, stop - 1)
        if probe == low:
            return low
        if not fits(probe):
            break
        low, step = probe, step * 2
    high = probe
    while high - low > 1:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return low


def _lines(text: str) -> Iterator[tuple[int, int]]:
    """The lines that hold something, each with its indent."""
    for line in _LINE.finditer(text):
        length = len(line.group().rstrip())
        if length:
            yield line.start(), line.start() + length


def _sentences(text: str) -> Iterator[tuple[int, int]]:
    start = len(text) - len(text.lstrip())
    stop = len(text.rstrip())
    for mark in _SENTENCE_END.finditer(text):
        if mark.end() >= stop:
            break
        if mark.group().startswith(".") and _is_short(text, mark.start()):
            continue
        yield start, mark.end()
        following = _WORD.search(text, mark.end())
        assert following is not None  # the mark ends before the last word
        start = following.start()
    if start < stop:
        yield start, stop


def _is_short(text: str, dot: int) -> bool:
    """Whether the dot belongs to an abbreviation, an initial or a number, so it ends nothing."""
    found = _LAST_WORD.search(text[max(0, dot - 20) : dot])
    word = found.group().lower() if found else ""
    return (
        word in _ABBREVIATIONS
        or (len(word) == 1 and word.isalpha())
        or _NUMBER.fullmatch(word) is not None
    )
