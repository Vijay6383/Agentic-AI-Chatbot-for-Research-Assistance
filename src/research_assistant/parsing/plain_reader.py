"""The simple reader: PDF text from PDFium, or UTF-8 text split into paragraphs."""

import re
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
_BLANK_LINE = re.compile(r"\n\s*\n")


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
    paragraphs = (part.strip() for part in _BLANK_LINE.split(clean_text(text)))
    blocks = [Block(kind="paragraph", text=p, page=None) for p in paragraphs if p]
    return ParsedDocument(title=title, blocks=blocks, page_count=None, reader="plain")
