"""What kind of file an upload is. The content decides; the name only separates Markdown."""

import io
import zipfile

from research_assistant.errors import UserFacingError
from research_assistant.parsing.model import PDF_SNIFF_BYTES, looks_like_pdf

ACCEPTED_TYPES = "PDF, Word (.docx), Markdown (.md) or plain text (UTF-8)"
_MARKDOWN_SUFFIXES = (".md", ".markdown")


def detect_type(data: bytes, filename: str) -> str:
    """ "pdf", "docx", "md" or "txt". Anything else raises ``UserFacingError``."""
    if not data:
        raise UserFacingError("This file is empty. Choose a file with some text in it.")
    if looks_like_pdf(data[:PDF_SNIFF_BYTES]):
        return "pdf"
    if _is_word_file(data):
        return "docx"
    if _is_text(data):
        return "md" if filename.lower().endswith(_MARKDOWN_SUFFIXES) else "txt"
    raise UserFacingError(f"This type of file is not supported. Upload {ACCEPTED_TYPES}.")


def _is_word_file(data: bytes) -> bool:
    """A zip that holds ``word/document.xml``. Only the list of names is read."""
    if not data.startswith(b"PK"):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return "word/document.xml" in archive.namelist()
    except zipfile.BadZipFile:
        return False


def _is_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True
