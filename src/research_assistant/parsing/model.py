"""What a reader produces: a document as a list of blocks, plus text cleanup both readers share."""

import re
from dataclasses import dataclass
from typing import Any, Literal

# PDFium puts one of these where a word was split by a hyphen at the end of a line (and drops
# the hyphen and the line break), so removing it joins the two halves of the word.
_HYPHEN_MARKERS = "\x02\ufffe"
# Characters that separate text. Deleting them would join the words on either side.
_SEPARATORS = {
    "\x0b": "\n",  # vertical tab
    "\x0c": "\n\n",  # form feed: the page break of plain text files, so it ends a paragraph
    "\x1c": " ",
    "\x1d": " ",
    "\x1e": " ",
    "\x1f": " ",
    "\x85": "\n",  # next line
    "\u2028": "\n",  # line separator
    "\u2029": "\n\n",  # paragraph separator
}
# NUL, lone surrogates and the other control characters separate nothing and cannot be
# stored (or are noise), so they are dropped.
_UNSTORABLE = re.compile(r"[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\ud800-\udfff\uffff]")
_TRANSLATION = {ord(c): None for c in _HYPHEN_MARKERS} | {
    ord(c): replacement for c, replacement in _SEPARATORS.items()
}


_BYTE_ORDER_MARK = b"\xef\xbb\xbf"
# How much of the start of a file is looked at to recognise a PDF.
PDF_SNIFF_BYTES = 1024


def looks_like_pdf(start: bytes) -> bool:
    """Whether a file with these first bytes is a PDF: ``%PDF-`` at the very start, after an
    optional byte order mark and white space. A text file that merely mentions ``%PDF-`` is not.
    """
    start = start[:PDF_SNIFF_BYTES]
    if start.startswith(_BYTE_ORDER_MARK):
        start = start[len(_BYTE_ORDER_MARK) :]
    return start.lstrip().startswith(b"%PDF-")


def clean_text(text: str) -> str:
    """Make text safe for Postgres text and JSONB columns.

    Line endings become ``\\n``; hyphenation markers are removed; characters that separate
    text (form feed, vertical tab, ...) become a newline or a space; NUL, lone surrogates and
    other control characters are dropped. Newline and tab stay.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_TRANSLATION)
    return _UNSTORABLE.sub("", text)


@dataclass(frozen=True)
class TableData:
    header: list[str] | None
    rows: list[list[str]]
    caption: str | None


@dataclass(frozen=True)
class Block:
    kind: Literal["heading", "paragraph", "list_item", "code", "table"]
    text: str  # "" for tables
    page: int | None  # starts at 1; None when the format has no pages
    level: int | None = None  # headings only
    table: TableData | None = None


@dataclass(frozen=True)
class ParsedDocument:
    title: str
    blocks: list[Block]
    page_count: int | None
    reader: Literal["docling", "plain"]

    def to_json(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "page_count": self.page_count,
            "reader": self.reader,
            "blocks": [_block_to_json(block) for block in self.blocks],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ParsedDocument":
        return cls(
            title=data["title"],
            blocks=[_block_from_json(block) for block in data["blocks"]],
            page_count=data["page_count"],
            reader=data["reader"],
        )


def _block_to_json(block: Block) -> dict[str, Any]:
    table = block.table
    return {
        "kind": block.kind,
        "text": block.text,
        "page": block.page,
        "level": block.level,
        "table": None
        if table is None
        else {"header": table.header, "rows": table.rows, "caption": table.caption},
    }


def _block_from_json(data: dict[str, Any]) -> Block:
    table = data["table"]
    return Block(
        kind=data["kind"],
        text=data["text"],
        page=data["page"],
        level=data["level"],
        table=None
        if table is None
        else TableData(header=table["header"], rows=table["rows"], caption=table["caption"]),
    )
