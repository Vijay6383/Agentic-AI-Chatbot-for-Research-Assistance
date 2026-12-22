"""Chunks that follow the structure of a document: its headings, blocks and tables.

A heading closes a chunk. Paragraphs, list items and code are collected until the next one would
pass the target; only a block that is too long by itself is cut, between sentences (code between
lines), and only those pieces overlap: each starts with the last words of the one before (code with
its last lines). A table is never mixed with text: it is one chunk, or it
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
# "3", "3a", "3-1", "S1.2", "IV": a number ends where the word ends ("X-ray" is no number).
_TABLE_NUMBER = re.compile(
    r"(?i:table)\s+((?:[A-Z]\.?)?\d+(?:[.\-]\d+)*[A-Za-z]?|[IVXL]+)(?!\w|-\w)"
)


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
    ``Model: base; Dropout: 0.1``. Where no row holds a value, the names."""
    names = [_flat(name) for name in table.header or []]
    return _found(names, [_pairs(names, row) for row in table.rows[rows or slice(None)]])


def _found(names: list[str], lines: list[str]) -> str:
    """The lines of the rows that hold something; if none does, the names of the columns."""
    found = "\n".join(line for line in lines if line)
    return found or "; ".join(name for name in names if name)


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
    page: int | None
    number: int  # the place of the block in the file, from 1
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
                heading = _Heading(level, short, block.page, number, covered=short != full)
                self._keep_order(heading)
                self._stack.append(heading)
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

    def _path(self, stack: list[_Heading]) -> list[_Heading]:
        """The headings that a section names: the innermost, and as many around it as fit."""
        for first in range(len(stack)):
            path = " > ".join(heading.text for heading in stack[first:])
            if first == len(stack) - 1 or self._shortened(path) == path:
                return stack[first:]
        return []

    def _section(self, number: int, page: int | None) -> str | None:
        """The heading path. A file without headings cites the number of the paragraph, and so
        does a block without a page that stands under no heading."""
        path = " > ".join(heading.text for heading in self._path(self._stack))
        if path:
            return path
        return f"Paragraph {number}" if page is None or not self._has_headings else None

    def _close(self, level: int) -> None:
        """End the sections of this level and deeper. A heading that no chunk names (nothing
        stands under it) becomes a chunk of its own."""
        while self._stack and self._stack[-1].level >= level:
            heading = self._stack.pop()
            if not heading.covered:
                self._heading_chunk(heading, self._stack)

    def _keep_order(self, coming: _Heading) -> None:
        """A heading that the path under ``coming`` has no room for, and that no chunk holds yet,
        becomes a chunk now: before the text under it."""
        stack = [*self._stack, coming]
        for depth, heading in enumerate(stack[: len(stack) - len(self._path(stack))]):
            if not heading.covered:
                self._heading_chunk(heading, stack[:depth])

    def _heading_chunk(self, heading: _Heading, around: list[_Heading]) -> None:
        path = self._path(around)
        section = " > ".join(h.text for h in path) or None
        if section is None and heading.page is None:
            section = f"Paragraph {heading.number}"
        self._add("text", heading.text, heading.text, section, (heading.page,), [*path, heading])

    # ---- chunks ------------------------------------------------------------------------------

    def _add(
        self,
        kind: Literal["text", "table"],
        display: str,
        search: str,
        section: str | None,
        pages: tuple[int | None, ...],
        holds: list[_Heading] | None = None,  # the headings it holds; by default the path's
        label: str | None = None,
        table_index: int | None = None,
        part_index: int | None = None,
    ) -> None:
        for heading in self._path(self._stack) if holds is None else holds:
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

    def _fits(self, section: str | None, text: str, target: int | None = None) -> bool:
        if len(text) > self._max_characters:  # checked first: the tokenizer never sees more
            return False
        counted = f"{section}\n{text}" if section else text
        return self._count(counted) <= (self._target if target is None else target)

    # ---- text --------------------------------------------------------------------------------

    def _text(self, run: list[_Item]) -> None:
        group: list[_Item] = []  # blocks that fit on their own, to be packed together
        for item in run:
            section = self._section(item.number, item.page)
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
            section = self._section(items[first].number, items[first].page)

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
        code = item.kind == "code"
        atoms = list(self._atoms(text, code, section))

        def fits(start: int, last: int) -> bool:
            end = atoms[last].end
            return end - start <= self._max_characters and self._fits(section, text[start:end])

        pieces: list[str] = []
        start, first = atoms[0].start, 0  # where the piece starts, and its first new atom
        while True:
            last = _furthest(first, len(atoms), partial(fits, start))
            pieces.append(text[start : atoms[last].end])
            if last == len(atoms) - 1:
                return pieces
            if code:  # whole lines only: a line is never cut for the overlap
                places = [a.start for a in atoms[first : last + 1] if a.begins and a.start > start]
            else:
                words = _WORD.finditer(text, start + 1, atoms[last].end)
                places = [w.start() for w in words if text[w.start() - 1].isspace()]
            shared = self._overlapping(text, places, atoms[last].end, partial(fits, last=last + 1))
            first = last + 1
            start = atoms[first].start if shared is None else shared

    def _overlapping(
        self, text: str, places: list[int], end: int, fits: Callable[[int], bool]
    ) -> int | None:
        """Where the piece after one that ends at ``end`` starts: the first of ``places`` from
        which the text up to ``end`` is at most the overlap, and which leaves room for what is
        new (``fits``). None when there is no such place."""

        def short_enough(start: int) -> bool:
            return (
                end - start <= self._overlap * MAX_CHARACTERS_PER_TOKEN
                and self._count(text[start:end]) <= self._overlap
                and fits(start)
            )

        found = bisect_left(places, True, key=short_enough)
        return places[found] if found < len(places) else None

    def _atoms(self, text: str, code: bool, section: str | None) -> Iterator[_Atom]:
        """Sentences, or lines of code. One that is too long by itself is cut between words, and a
        word that is too long inside it. A sentence counts as too long when it leaves no room for
        the overlap in front of it."""
        room = self._target if code else max(self._target - self._overlap, self._target // 2)

        def fits(start: int, end: int) -> bool:
            return end - start <= self._max_characters and self._fits(
                section, text[start:end], room
            )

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
                    stop = cut_inside_word(text, left, limit, room, with_section)
                    yield _Atom(left, stop, begins)
                    left, begins = stop, False
                yield _Atom(left, right, begins)
                begins = False

    # ---- tables ------------------------------------------------------------------------------

    def _table(self, table: TableData, page: int | None, number: int, index: int) -> None:
        caption = (table.caption or "").strip()
        cells = [*(table.header or []), *(cell for row in table.rows for cell in row)]
        if not caption and not any(cell.strip() for cell in cells):
            return  # nothing to read or to find
        section = self._section(number, page)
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
            found = _captioned(caption, _found(names, searched[first:stop]))
            # Empty rows of a table without names or caption: found by what the table is called.
            return display, found or label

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
            self._add(
                "table",
                display,
                search,
                section,
                (page,),
                label=label,
                table_index=index,
                part_index=part,
            )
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
