"""Reading with Docling: what comes out for a PDF, a Word file and a Markdown file with the same
content, every table cell by cell; and the files that cannot be read, each with its message.

Most of the tests read in this process, through ``read_docling``, so Docling and its models load
once for the whole session. The tests that need a process of their own (the limits, the child,
the fallback) are in ``test_reader_process.py``; a few here read through ``read_document`` for
real, in a child process."""

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from pdf_builder import build_pdf
from reading_support import (
    CAPTION,
    FIXTURES,
    MARKDOWN,
    PDF,
    SALES_TABLE,
    STAFF_TABLE,
    media_type,
)

from research_assistant.errors import PermanentError
from research_assistant.parsing import reader
from research_assistant.parsing.model import ParsedDocument, TableData

pytestmark = [
    pytest.mark.real_reading,
    # Docling itself reads a field of its own options that it has deprecated.
    pytest.mark.filterwarnings("ignore:This field is deprecated:DeprecationWarning"),
]

FORMATS = ["tables.pdf", "tables.docx", "tables.md"]
INTRO = "This report sums up sales and staffing for the year. All figures are invented."
Reader = Callable[[str], tuple[ParsedDocument, list[int]]]


@pytest.fixture(scope="session")
def read_in_process() -> Reader:
    """Read a test document with Docling in this process, once per session and name."""
    pytest.importorskip("docling")
    from research_assistant.config import Settings
    from research_assistant.parsing.docling_reader import read_docling

    models_dir = Settings().models_dir
    cache: dict[str, tuple[ParsedDocument, list[int]]] = {}

    def read(name: str) -> tuple[ParsedDocument, list[int]]:
        if name not in cache:
            seen: list[int] = []
            parsed = read_docling(
                FIXTURES / name, name, media_type(name), seen.append, models_dir=models_dir
            )
            cache[name] = (parsed, seen)
        return cache[name]

    return read


def tables_of(parsed: ParsedDocument) -> list[TableData]:
    return [block.table for block in parsed.blocks if block.kind == "table" and block.table]


def headings_of(parsed: ParsedDocument) -> list[tuple[int | None, str]]:
    return [(b.level, b.text) for b in parsed.blocks if b.kind == "heading"]


# ---- tables, cell by cell -----------------------------------------------------------------------


@pytest.mark.parametrize("name", FORMATS)
def test_tables_match_cell_by_cell(name: str, read_in_process: Reader):
    parsed, _ = read_in_process(name)
    sales, staff = tables_of(parsed)
    assert replace(sales, caption=None) == SALES_TABLE  # header, every row, every cell
    assert replace(staff, caption=None) == STAFF_TABLE
    assert len(tables_of(parsed)) == 2 and parsed.reader == "docling"


@pytest.mark.parametrize("name", FORMATS)
def test_the_same_report_gives_the_same_blocks_in_every_format(name: str, read_in_process: Reader):
    parsed, _ = read_in_process(name)
    assert [(b.kind, b.text) for b in parsed.blocks if b.kind != "table"] == [
        ("heading", "Quarterly Report"),
        ("paragraph", INTRO),
        ("heading", "Sales by region"),
        ("paragraph", "Totals are in thousands of units."),
        ("heading", "Staff"),
        ("paragraph", "That is the end of the report."),
    ]  # fmt: skip
    assert [b.kind for b in parsed.blocks] == [
        "heading", "paragraph", "heading", "table", "paragraph", "heading", "table", "paragraph",
    ]  # fmt: skip


def test_borderless_table_is_found(read_in_process: Reader):
    parsed, _ = read_in_process("tables.pdf")  # the staff table has no lines at all
    staff = tables_of(parsed)[1]
    assert staff == STAFF_TABLE
    assert [b.page for b in parsed.blocks if b.kind == "table"] == [1, 2]


def test_a_caption_belongs_to_its_table_and_is_not_repeated_as_a_paragraph(
    read_in_process: Reader,
):
    for name in ("tables.pdf", "tables.docx"):
        parsed, _ = read_in_process(name)
        assert [t.caption for t in tables_of(parsed)] == [CAPTION, None]
        assert CAPTION not in [b.text for b in parsed.blocks]
    markdown, _ = read_in_process("tables.md")  # Markdown has no captions
    assert [t.caption for t in tables_of(markdown)] == [None, None]


def test_a_merged_cell_repeats_its_value_in_every_cell_it_covers(read_in_process: Reader):
    parsed, _ = read_in_process("merged.docx")
    assert tables_of(parsed) == [
        TableData(
            header=["Region", "City", "Sales"],
            rows=[["North", "Oslo", "10"], ["North", "Bergen", "20"], ["South", "Rome", "30"]],
            caption=None,
        )
    ]


def test_a_table_without_a_header_row_keeps_every_row_and_has_no_header(
    tmp_path: Path, read_in_process: Reader
):
    read_in_process("tables.md")  # loads Docling once
    from research_assistant.parsing.docling_reader import read_docling

    path = tmp_path / "plain-grid.md"
    path.write_text("|a|b|\n|---|---|\n|1|2|\n", encoding="utf-8")
    parsed = read_docling(path, "t", MARKDOWN, print)
    (table,) = tables_of(parsed)
    assert table.header == ["a", "b"] and table.rows == [["1", "2"]]  # Markdown always has one
    # A table whose first row is not a header: built on the Docling document itself.
    from docling_core.types.doc.document import DoclingDocument, TableCell
    from docling_core.types.doc.document import TableData as Grid

    from research_assistant.parsing.docling_reader import _table

    document = DoclingDocument(name="t")
    cells = [
        TableCell(text=text, start_row_offset_idx=r, end_row_offset_idx=r + 1,
                  start_col_offset_idx=c, end_col_offset_idx=c + 1)
        for r, row in enumerate([["x", "y"], ["1", "2"]]) for c, text in enumerate(row)
    ]  # fmt: skip
    item = document.add_table(data=Grid(table_cells=cells, num_rows=2, num_cols=2))
    assert _table(item, document) == TableData(
        header=None, rows=[["x", "y"], ["1", "2"]], caption=None
    )


def test_a_table_that_continues_on_the_next_page_stays_two_tables(read_in_process: Reader):
    parsed, _ = read_in_process("tables.pdf")
    assert [b.page for b in parsed.blocks if b.kind == "table"] == [
        1,
        2,
    ]  # one per page, never merged


# ---- headings and pages -------------------------------------------------------------------------


def test_headings_and_page_numbers_are_kept(read_in_process: Reader):
    parsed, _ = read_in_process("tables.pdf")
    assert headings_of(parsed) == [(1, "Quarterly Report"), (2, "Sales by region"), (2, "Staff")]
    assert [(b.kind, b.page) for b in parsed.blocks] == [
        ("heading", 1), ("paragraph", 1), ("heading", 1), ("table", 1), ("paragraph", 1),
        ("heading", 2), ("table", 2), ("paragraph", 2),
    ]  # fmt: skip
    assert parsed.page_count == 2


@pytest.mark.parametrize("name", ["tables.docx", "tables.md"])
def test_word_and_markdown_have_levels_and_no_pages(name: str, read_in_process: Reader):
    parsed, _ = read_in_process(name)
    assert headings_of(parsed) == [(1, "Quarterly Report"), (2, "Sales by region"), (2, "Staff")]
    assert {b.page for b in parsed.blocks} == {None} and parsed.page_count is None


def test_markdown_lists_and_code_keep_their_shape(tmp_path: Path, read_in_process: Reader):
    read_in_process("tables.md")
    from research_assistant.parsing.docling_reader import read_docling

    path = tmp_path / "rich.md"
    path.write_text(
        "# One\n\nIntro.\n\n# Two\n\n### Deep\n\n- first\n- second\n\n"
        "```python\ndef f(x):\n\n    return x\n```\n\nlast.\n",
        encoding="utf-8",
    )
    parsed = read_docling(path, "t", MARKDOWN, print)
    assert [(b.kind, b.level, b.text) for b in parsed.blocks] == [
        ("heading", 1, "One"), ("paragraph", None, "Intro."), ("heading", 1, "Two"),
        ("heading", 3, "Deep"), ("list_item", None, "first"), ("list_item", None, "second"),
        ("code", None, "def f(x):\n\n    return x"), ("paragraph", None, "last."),
    ]  # fmt: skip


def test_pictures_and_page_furniture_are_dropped(read_in_process: Reader):
    for name in FORMATS:
        parsed, _ = read_in_process(name)
        assert all(b.kind in ("heading", "paragraph", "table") for b in parsed.blocks)


def test_a_pdf_is_read_in_batches_and_the_progress_goes_up(read_in_process: Reader):
    read_in_process("tables.pdf")
    from research_assistant.config import Settings
    from research_assistant.parsing.docling_reader import read_docling

    seen: list[int] = []
    parsed = read_docling(
        FIXTURES / "tables.pdf", "t", PDF, seen.append, models_dir=Settings().models_dir,
        pages_per_batch=1,
    )  # fmt: skip
    assert seen == [50, 99]  # a page at a time; 100 is for the end, which the caller says
    assert [b.page for b in parsed.blocks if b.kind == "table"] == [1, 2]


# ---- the whole way: a child process, the checks, the progress -----------------------------------


def test_progress_increases_to_100(monkeypatch: pytest.MonkeyPatch, read_in_process: Reader):
    monkeypatch.setattr(reader, "PAGES_PER_BATCH", 1)
    seen: list[int] = []
    parsed, note = reader.read_document(
        FIXTURES / "tables.pdf", "tables.pdf", PDF, max_pages=1000, on_progress=seen.append
    )
    assert note is None and parsed.reader == "docling"
    assert seen == [50, 99, 100]  # never down, 100 only at the end
    in_process = read_in_process("tables.pdf")[0]  # a child gives what this process gives; the
    assert [b.text for b in parsed.blocks] == [b.text for b in in_process.blocks]  # levels of
    assert tables_of(parsed) == tables_of(in_process)  # headings depend on the batch (see below)


@pytest.mark.parametrize("name", ["tables.docx", "tables.md"])
def test_a_word_or_markdown_file_is_read_in_a_child_with_no_note(
    name: str, read_in_process: Reader
):
    seen: list[int] = []
    parsed, note = reader.read_document(
        FIXTURES / name, name, media_type(name), max_pages=1000, on_progress=seen.append
    )
    assert note is None and seen == [100]
    assert parsed == read_in_process(name)[0]


# ---- files that cannot be read ------------------------------------------------------------------

SCANNED = "This PDF is scanned, so it has no readable text."
PASSWORD = "This PDF is password-protected. Remove the password and upload it again."
DAMAGED = "This file is damaged and can't be opened."
EMPTY = "This file has no text."
BAD_FILES = [
    ("scanned.pdf", SCANNED),
    ("protected.pdf", PASSWORD),
    ("damaged.pdf", DAMAGED),
    ("damaged.docx", DAMAGED),
    ("empty.docx", EMPTY),
    ("empty.md", EMPTY),
]


@pytest.mark.parametrize(("name", "message"), BAD_FILES)
def test_bad_files_fail_with_clear_message(name: str, message: str):
    with pytest.raises(PermanentError) as failure:
        reader.read_document(
            FIXTURES / name, name, media_type(name), max_pages=1000, on_progress=print
        )
    assert str(failure.value) == message


def test_a_pdf_with_too_many_pages_is_refused_at_once_before_anything_is_read():
    started = time.monotonic()
    path = FIXTURES.parent / "too-many-pages.pdf"
    try:
        path.write_bytes(build_pdf([["x"]] * 1001))
        with pytest.raises(PermanentError) as failure:
            reader.read_document(path, "big.pdf", PDF, max_pages=1000, on_progress=print)
    finally:
        path.unlink(missing_ok=True)
    assert (
        str(failure.value) == "This file has more than 1,000 pages. Split it and upload the parts."
    )
    assert time.monotonic() - started < 20  # nothing was read: not even Docling was started


def test_the_page_limit_is_the_one_that_is_set():
    with pytest.raises(PermanentError, match="more than 1 pages"):
        reader.read_document(FIXTURES / "tables.pdf", "t", PDF, max_pages=1, on_progress=print)


def test_a_pdf_that_averages_under_20_characters_a_page_is_scanned(tmp_path: Path):
    few = tmp_path / "few.pdf"
    few.write_bytes(build_pdf([["Page 1"], ["2"], [""]]))  # 7 characters on 3 pages
    with pytest.raises(PermanentError) as failure:
        reader.read_document(few, "few.pdf", PDF, max_pages=1000, on_progress=print)
    assert str(failure.value) == SCANNED


def test_a_pdf_with_no_text_at_all_is_scanned_and_not_empty(tmp_path: Path):
    blank = tmp_path / "blank.pdf"
    blank.write_bytes(build_pdf([[], []]))
    with pytest.raises(PermanentError) as failure:
        reader.read_document(blank, "blank.pdf", PDF, max_pages=1000, on_progress=print)
    assert str(failure.value) == SCANNED


@pytest.mark.parametrize("content", [b"", b"  \n\n\t \n"])
def test_a_text_file_with_nothing_in_it_has_no_text(tmp_path: Path, content: bytes):
    path = tmp_path / "nothing.txt"
    path.write_bytes(content)
    with pytest.raises(PermanentError) as failure:
        reader.read_document(path, "nothing.txt", "text/plain", max_pages=1000, on_progress=print)
    assert str(failure.value) == EMPTY


def test_a_text_file_is_read_in_this_process_with_the_plain_reader(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
    seen: list[int] = []
    parsed, note = reader.read_document(
        path, "notes.txt", "text/plain", max_pages=1000, on_progress=seen.append
    )
    assert [b.text for b in parsed.blocks] == ["First paragraph.", "Second paragraph."]
    assert (parsed.reader, parsed.page_count, note, seen) == ("plain", None, None, [100])


def test_a_text_file_that_is_not_utf8_says_what_to_do(tmp_path: Path):
    path = tmp_path / "latin.txt"
    path.write_bytes("café".encode("latin-1"))
    with pytest.raises(PermanentError, match="Save it as UTF-8 text"):
        reader.read_document(path, "latin.txt", "text/plain", max_pages=1000, on_progress=print)
