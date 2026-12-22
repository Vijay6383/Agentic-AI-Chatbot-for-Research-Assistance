"""The simple reader: PDF text from PDFium, or UTF-8 text split into paragraphs."""

import threading
from pathlib import Path

import pypdfium2

from research_assistant.errors import UserFacingError
from research_assistant.parsing.model import (
    PDF_SNIFF_BYTES,
    Block,
    ParsedDocument,
    clean_text,
    looks_like_pdf,
)

# PDFium is not thread-safe, and the API calls the readers from several threads.
_PDFIUM_LOCK = threading.Lock()
_FENCES = ("```", "~~~")


def read_plain(path: Path, title: str) -> ParsedDocument:
    with path.open("rb") as file:
        start = file.read(PDF_SNIFF_BYTES)
    if looks_like_pdf(start):
        return _read_pdf(path, title)
    return _read_text(path, title)


def _read_pdf(path: Path, title: str) -> ParsedDocument:
    blocks: list[Block] = []
    with _PDFIUM_LOCK:
        pdf = pypdfium2.PdfDocument(path)  # opened from a path it is closed with the object
        try:
            page_count = len(pdf)
            for number in range(1, page_count + 1):
                page = pdf[number - 1]
                try:
                    text_page = page.get_textpage()
                    try:
                        text = clean_text(text_page.get_text_range()).strip()
                    finally:
                        text_page.close()
                finally:
                    page.close()
                if text:
                    blocks.append(Block(kind="paragraph", text=text, page=number))
        finally:
            pdf.close()
    return ParsedDocument(title=title, blocks=blocks, page_count=page_count, reader="plain")


def _read_text(path: Path, title: str) -> ParsedDocument:
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise UserFacingError(
            "This file is not a PDF and is not UTF-8 text. "
            "Save it as UTF-8 text, or upload it as a PDF, and try again."
        ) from None
    blocks = _text_blocks(clean_text(text))
    return ParsedDocument(title=title, blocks=blocks, page_count=None, reader="plain")


def _fence(line: str) -> str | None:
    """The fence (three backticks or tildes) that this line opens or closes a code block with."""
    stripped = line.strip()
    for fence in _FENCES:
        if stripped.startswith(fence):
            return fence
    return None


def _text_blocks(text: str) -> list[Block]:
    """Paragraphs are separated by blank lines. A paragraph keeps the indent of its first line, so
    code that is indented reads as it was written. A fenced block (three backticks or tildes)
    stays whole, blank lines in it too, and is a code block without its fences."""
    blocks: list[Block] = []
    lines: list[str] = []
    code: list[str] | None = None  # the lines of the fenced block being read
    fence = ""

    def end_paragraph() -> None:
        paragraph = "\n".join(lines).rstrip()
        if paragraph.strip():
            blocks.append(Block(kind="paragraph", text=paragraph, page=None))
        lines.clear()

    for line in text.split("\n"):
        if code is not None:
            if line.strip().startswith(fence):
                if "".join(code).strip():
                    blocks.append(Block(kind="code", text="\n".join(code).strip("\n"), page=None))
                code = None
            else:
                code.append(line.rstrip())
        elif (opened := _fence(line)) is not None:
            end_paragraph()
            code, fence = [], opened
        elif line.strip():
            lines.append(line.rstrip())
        else:
            end_paragraph()
    if code is not None and "".join(code).strip():  # a fence that is never closed
        blocks.append(Block(kind="code", text="\n".join(code).strip("\n"), page=None))
    end_paragraph()
    return blocks
