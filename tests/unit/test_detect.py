import io
import zipfile

import pytest
from pdf_builder import build_pdf

from research_assistant.documents.detect import detect_type
from research_assistant.errors import UserFacingError

PDF_BYTES = build_pdf([["Hello"]])
EXE_BYTES = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00" + bytes(range(256))


def make_zip(*names: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, "<x/>")
    return buffer.getvalue()


def test_type_comes_from_content_not_name():
    assert detect_type(PDF_BYTES, "notes.txt") == "pdf"
    with pytest.raises(UserFacingError):
        detect_type(EXE_BYTES, "paper.pdf")


def test_a_pdf_may_start_with_a_byte_order_mark_and_white_space():
    assert detect_type(b"\xef\xbb\xbf \r\n%PDF-1.7\n...", "a.bin") == "pdf"


def test_a_text_file_that_mentions_the_pdf_header_is_text():
    data = b"Notes: every PDF starts with %PDF- and a version number.\n"
    assert detect_type(data, "notes.txt") == "txt"


def test_a_zip_with_the_word_document_part_is_a_word_file():
    data = make_zip("[Content_Types].xml", "word/document.xml")
    assert detect_type(data, "report.docx") == "docx"


def test_a_zip_that_is_not_a_word_file_is_refused():
    with pytest.raises(UserFacingError, match="not supported"):
        detect_type(make_zip("notes.txt", "photo.png"), "report.docx")


def test_a_damaged_zip_is_refused():
    with pytest.raises(UserFacingError):
        detect_type(make_zip("word/document.xml")[:-30], "report.docx")


def test_markdown_is_told_from_text_by_name():
    assert detect_type(b"# Title\n", "readme.MD") == "md"
    assert detect_type(b"# Title\n", "readme.markdown") == "md"
    assert detect_type(b"# Title\n", "readme.txt") == "txt"
    assert detect_type("café".encode(), "noextension") == "txt"


@pytest.mark.parametrize("data", [b"caf\xe9 in latin-1", b"text with a \x00 nul"])
def test_text_must_be_utf8_without_nul(data: bytes):
    with pytest.raises(UserFacingError) as error:
        detect_type(data, "a.txt")
    assert "PDF" in error.value.message and "plain text" in error.value.message


def test_an_empty_file_is_refused():
    with pytest.raises(UserFacingError, match="empty"):
        detect_type(b"", "a.txt")
