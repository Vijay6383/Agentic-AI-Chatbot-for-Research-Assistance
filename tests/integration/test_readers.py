"""Reading with Docling: what comes out for a PDF, a Word file and a Markdown file with the same
content, every table cell by cell; and the files that cannot be read, each with its message.

Most of the tests read in this process, through ``read_docling``, so Docling and its models load
once for the whole session. The tests that need a process of their own (the limits, the child,
the fallback) are in ``test_reader_process.py``; a few here read through ``read_document`` for
real, in a child process."""

import importlib.util
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import docx
import pytest
from pdf_builder import build_pdf
from reading_support import (
    BLOCKED_CHILD,
    CAPTION,
    FIXTURES,
    MARKDOWN,
    PDF,
    SALES_TABLE,
    STAFF_TABLE,
    WORD,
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
LONG_ROWS = [[f"Item {n:02d}", f"Group {n % 3 + 1}", str(n * 7 % 50 + 10)] for n in range(1, 31)]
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
    parsed, _ = read_in_process("furniture.pdf")  # a list of 30 rows, 15 on page 2 and 15 on page 3
    _, first, second = tables_of(parsed)
    assert [b.page for b in parsed.blocks if b.kind == "table"] == [1, 2, 3]
    assert [first.header, *first.rows] == LONG_ROWS[:15]  # every cell, none lost or merged
    assert [second.header, *second.rows] == LONG_ROWS[15:]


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


def test_page_headers_and_footers_are_dropped_and_the_picture_with_it_but_not_its_caption(
    read_in_process: Reader,
):
    parsed, _ = read_in_process("furniture.pdf")  # a header and a footer on each of 3 pages
    assert [(b.kind, b.page, b.text) for b in parsed.blocks] == [
        ("heading", 1, "Trends and results"),
        ("paragraph", 1, "The chart shows what was sold, and the table how the models did."),
        ("paragraph", 1, "Figure 1: Sales rose in every quarter."),  # the picture itself is not
        ("heading", 1, "Results"),
        ("table", 1, ""),
        ("paragraph", 1, "* Trained for twice as many steps as the other models."),
        ("heading", 2, "Inventory"),
        ("paragraph", 2, "The list goes on over two pages."),
        ("table", 2, ""),
        ("table", 3, ""),
    ]  # fmt: skip
    for name in FORMATS:
        other, _ = read_in_process(name)
        assert all(b.kind in ("heading", "paragraph", "table") for b in other.blocks)


def test_a_table_with_an_empty_corner_cell_has_its_header_row(read_in_process: Reader):
    parsed, _ = read_in_process("furniture.pdf")
    results = tables_of(parsed)[0]
    assert results == TableData(
        header=["", "Accuracy", "Recall", "F1"],
        rows=[["Baseline", "0.71", "0.65", "0.68"], ["Large*", "0.84", "0.80", "0.82"],
              ["Small", "0.77", "0.70", "0.73"]],
        caption=None,
    )  # fmt: skip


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


# ---- formatted words are one sentence, notes are kept, front matter is kept ---------------------

DOSE = "The dose was not changed during the study."
FOOTNOTE = "Except in week three, when it was halved."
ENDNOTE = "All data are invented."
FRONT_MATTER = "title: Dose study\nauthors: A. Smith"
LIST = [
    ("list_item", "Speed: it is fast"),
    ("list_item", "plain item"),
    ("list_item", "1. First step"),
    ("list_item", "2. Repeat step 1"),
]


def shape(parsed: ParsedDocument) -> list[tuple[str, int | None, str]]:
    return [(b.kind, b.level, b.text) for b in parsed.blocks]


def test_formatted_words_in_a_word_file_are_one_sentence_and_notes_are_kept(
    read_in_process: Reader,
):
    parsed, _ = read_in_process("inline.docx")
    assert shape(parsed) == [
        ("heading", 1, "Dose study"),
        ("paragraph", None, DOSE),  # "not" is bold
        ("paragraph", None, "Read the protocol first."),  # a link in the middle
        ("heading", 2, "Using read_document in practice"),  # code in a heading
        ("list_item", None, LIST[0][1]),  # an item that starts bold
        ("list_item", None, LIST[1][1]),
        ("list_item", None, LIST[2][1]),
        ("list_item", None, LIST[3][1]),
        ("paragraph", None, "The end."),
        ("paragraph", None, FOOTNOTE),  # the notes come after the text
        ("paragraph", None, ENDNOTE),
    ]  # fmt: skip


def test_formatted_words_in_a_markdown_file_are_one_sentence_and_front_matter_is_kept(
    read_in_process: Reader,
):
    parsed, _ = read_in_process("inline.md")
    assert shape(parsed) == [
        ("paragraph", None, FRONT_MATTER),  # as it was written, without the --- lines
        ("heading", 1, "Dose study"),
        (
            "paragraph",
            None,
            "The dose was not changed; see read_document, really, and the protocol.",
        ),  # bold, code, italic and a link in one sentence
        ("heading", 2, "Using read_document in practice"),  # code in a heading: still a heading
        ("list_item", None, LIST[0][1]),
        ("list_item", None, LIST[1][1]),
        ("list_item", None, LIST[2][1]),
        ("list_item", None, LIST[3][1]),
    ]  # fmt: skip


def test_runs_are_joined_exactly_as_docling_keeps_them():
    """Docling keeps the spaces of the runs, so no space between two of them means none."""
    from research_assistant.parsing.docling_reader import _join_runs

    assert _join_runs(["H", "2", "O"]) == "H2O"
    assert _join_runs(["The dose was ", "not", " changed."]) == "The dose was not changed."
    assert _join_runs(["  ", "word"]) == "word"


def test_a_pdf_with_white_space_before_its_header_and_no_extension_is_read_with_docling(
    tmp_path: Path, read_in_process: Reader
):
    read_in_process("tables.pdf")
    from research_assistant.parsing.docling_reader import read_docling

    stored = tmp_path / "stored-without-extension"  # the upload keeps no extension
    stored.write_bytes(b"\r\n\n" + (FIXTURES / "tables.pdf").read_bytes())
    parsed = read_docling(stored, "t", PDF, print)
    assert parsed.reader == "docling" and tables_of(parsed)[0].header == SALES_TABLE.header


def test_a_word_file_with_only_a_table_that_has_one_row_has_text(tmp_path: Path):
    import docx

    path = tmp_path / "one.docx"
    document = docx.Document()
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "Only"
    document.save(str(path))
    parsed, _ = reader.read_document(path, "one.docx", WORD, max_pages=1000, on_progress=print)
    assert tables_of(parsed)[0].header == ["Only", ""] or tables_of(parsed)[0].rows == [
        ["Only", ""]
    ]


# ---- words stay whole, the cause of a failure is named, nothing comes twice ----------------------


def read_with_docling(path: Path) -> ParsedDocument:
    from research_assistant.parsing.docling_reader import read_docling

    return read_docling(path, "t", media_type(path.name), lambda percent: None)


def markdown(tmp_path: Path, text: str) -> list[tuple[str, int | None, str]]:
    path = tmp_path / "file.md"
    path.write_bytes(text.encode("utf-8"))
    return shape(read_with_docling(path))


def word(tmp_path: Path, document: Any) -> list[tuple[str, int | None, str]]:
    path = tmp_path / "file.docx"
    document.save(str(path))
    return shape(read_with_docling(path))


def test_words_written_in_pieces_stay_whole_in_a_word_file(tmp_path: Path):
    document = docx.Document()
    water = document.add_paragraph("H")
    water.add_run("2").font.subscript = True
    water.add_run("O")
    believable = document.add_paragraph("un")
    believable.add_run("believ").bold = True
    believable.add_run("able")
    protein = document.add_paragraph("p")
    protein.add_run("53").italic = True
    protein.add_run("-positive")
    heading = document.add_heading("pre", level=1)
    heading.add_run("fix").italic = True
    assert [text for _, _, text in word(tmp_path, document)] == [
        "H2O",
        "unbelievable",
        "p53-positive",
        "prefix",
    ]


def test_words_written_in_pieces_stay_whole_in_a_markdown_file(tmp_path: Path):
    text = "H*2*O\n\nun**believ**able\n\np*53*-positive\n\n## pre**fix**\n"
    assert [text for _, _, text in markdown(tmp_path, text)] == [
        "H2O",
        "unbelievable",
        "p53-positive",
        "prefix",
    ]


TWO_PARAGRAPHS = [("paragraph", None, "First part."), ("paragraph", None, "Second part.")]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "---\ntitle: Deep learning: a survey\n---\n\nText.\n",
            [
                ("heading", 2, "title: Deep learning: a survey"),
                ("paragraph", None, "Text."),
            ],
            id="invalid YAML that Docling keeps",
        ),
        pytest.param(
            "---\n\nFirst part.\n\nSecond part.\n\n---\n",
            TWO_PARAGRAPHS,
            id="a file that starts with a rule",
        ),
        pytest.param("---\nOne sentence.\n\n---\n", None, id="one sentence between two rules"),
        pytest.param(
            "---\ntitle: Dose study\n...\n\nText.\n",
            [("paragraph", None, "title: Dose study"), ("paragraph", None, "Text.")],
            id="front matter that ends with three dots",
        ),
    ],
)
def test_the_top_of_a_markdown_file_is_there_exactly_once(
    tmp_path: Path, source: str, expected: list[tuple[str, int | None, str]] | None
):
    found = markdown(tmp_path, source)
    if expected is None:
        assert [text for _, _, text in found].count("One sentence.") == 1 and len(found) == 1
    elif expected == TWO_PARAGRAPHS:
        assert [block for block in found if block[2]] == expected
    else:
        assert found == expected


def test_a_numbered_item_with_a_second_paragraph_has_its_number_once(tmp_path: Path):
    source = "1. **First** item\n\n   Second *para* of one.\n"
    assert markdown(tmp_path, source) == [
        ("list_item", None, "1. First item"),
        ("paragraph", None, "Second para of one."),
    ]


def test_a_table_inside_a_cell_of_a_word_table_keeps_its_text_in_that_cell(tmp_path: Path):
    document = docx.Document()
    outer = document.add_table(rows=2, cols=2)
    for number, text in enumerate(["Name", "Detail", "Trial A", "Plan:"]):
        outer.rows[number // 2].cells[number % 2].text = text
    inner = outer.rows[1].cells[1].add_table(rows=2, cols=2)
    for number, text in enumerate(["dose", "5 mg", "days", "14"]):
        inner.rows[number // 2].cells[number % 2].text = text
    path = tmp_path / "nested.docx"
    document.save(str(path))
    blocks = read_with_docling(path).blocks
    assert [block.kind for block in blocks] == ["table"]
    table = blocks[0].table
    assert table is not None
    cells = [cell for row in [table.header or [], *table.rows] for cell in row]
    assert "Plan: dose 5 mg days 14" in cells


@pytest.mark.parametrize("caption", ["above", "below", "none"])
def test_footnotes_that_follow_a_picture_are_kept_after_it(tmp_path: Path, caption: str):
    script = FIXTURES.parent / "make_documents.py"
    spec = importlib.util.spec_from_file_location("make_documents", script)
    assert spec is not None and spec.loader is not None
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    path = tmp_path / "notes.pdf"
    path.write_bytes(make._write_pdf([make.footnote_page(caption)]))
    texts = [block.text for block in read_with_docling(path).blocks]
    # Whether the model joins the two notes in one paragraph depends on the font that draws the
    # page, and does not matter: their words are there once, in order, after everything else.
    text = " ".join(" ".join(texts).split())
    assert text.endswith(" ".join(make.FOOTNOTES))
    assert [text.count(note) for note in make.FOOTNOTES] == [1, 1]
    assert text.count(make.FIGURE_CAPTION) == (0 if caption == "none" else 1)


# ---- the real child, with something broken -------------------------------------------------------


def block_packages(monkeypatch: pytest.MonkeyPatch, names: str) -> None:
    monkeypatch.setattr(reader, "CHILD_COMMAND", [sys.executable, "-I", str(BLOCKED_CHILD), names])


def test_the_log_names_the_class_of_the_error_that_docling_raised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    path = tmp_path / "broken.docx"
    with zipfile.ZipFile(FIXTURES / "tables.docx") as source, zipfile.ZipFile(path, "w") as out:
        for info in source.infolist():
            data = b"<w:document" if info.filename == "word/document.xml" else source.read(info)
            out.writestr(info, data)
    with caplog.at_level("INFO"), pytest.raises(PermanentError):
        reader.read_document(path, "t", WORD, max_pages=1000, on_progress=print)
    assert "failed (ConversionError)" in caplog.text
    assert "DoclingFailed" not in caplog.text


def test_a_pdf_when_torch_cannot_be_imported_is_read_plain_and_the_log_says_why(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    block_packages(monkeypatch, "torch")
    with caplog.at_level("INFO"):
        parsed, note = reader.read_document(
            FIXTURES / "tables.pdf", "t", PDF, max_pages=1000, on_progress=print
        )
    assert (parsed.reader, note) == ("plain", "Tables may be incomplete.")
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "ModuleNotFoundError" in errors[0]


@pytest.mark.parametrize(("name", "package"), [("tables.md", "marko"), ("tables.docx", "docx")])
def test_a_file_is_not_called_damaged_when_a_package_cannot_be_imported(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str, package: str
):
    block_packages(monkeypatch, package)
    with caplog.at_level("INFO"), pytest.raises(reader.ReaderUnavailable):
        reader.read_document(
            FIXTURES / name, name, media_type(name), max_pages=1000, on_progress=print
        )
    assert any(record.levelname == "ERROR" for record in caplog.records)


@pytest.mark.parametrize("name", ["tables.md", "tables.docx"])
def test_a_library_that_cannot_be_loaded_is_a_broken_installation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str
):
    block_packages(monkeypatch, "torch:OSError")
    with caplog.at_level("INFO"), pytest.raises(reader.ReaderUnavailable):
        reader.read_document(
            FIXTURES / name, name, media_type(name), max_pages=1000, on_progress=print
        )
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "OSError" in errors[0]


@pytest.mark.parametrize("value", ["2024-00-00", "2024-13-45"])
def test_front_matter_with_an_impossible_date_is_kept_and_the_file_is_read(
    tmp_path: Path, value: str
):
    source = f"---\ndate: {value}\n---\n\nText.\n"
    assert markdown(tmp_path, source) == [
        ("paragraph", None, f"date: {value}"),
        ("paragraph", None, "Text."),
    ]


def test_only_the_first_block_is_front_matter_when_its_date_is_impossible(tmp_path: Path):
    source = "---\ndate: 2024-00-00\n---\n---\nnote: kept\n---\n\nText.\n"
    texts = [text for _, _, text in markdown(tmp_path, source)]
    assert texts[0] == "date: 2024-00-00" and texts[-1] == "Text."
    assert sum("note: kept" in text for text in texts) == 1


# ---- tables inside the cells of a table ----------------------------------------------------------


def a_table(cell: Any, *texts: str) -> Any:
    """A table of one row in a cell of a Word table."""
    table = cell.add_table(rows=1, cols=len(texts))
    for number, text in enumerate(texts):
        table.rows[0].cells[number].text = text
    return table


def one_cell(cell: Any) -> None:
    cell.text = "Plan:"
    a_table(cell, "only cell text")
    cell.add_paragraph("after")


def one_cell_two_deep(cell: Any) -> None:
    cell.text = "Plan:"
    inner = a_table(cell, "level one")
    a_table(inner.rows[0].cells[0], "level two")


def nothing_but_a_box(cell: Any) -> None:
    a_table(cell, "only")


def text_around(cell: Any) -> None:
    cell.text = "before"
    a_table(cell, "dose", "5 mg")
    cell.add_paragraph("after")


def two_deep(cell: Any) -> None:
    cell.text = "top"
    inner = a_table(cell, "mid", "in")
    a_table(inner.rows[0].cells[1], "deep", "er")
    inner.rows[0].cells[1].add_paragraph("end")


def content_control(cell: Any) -> None:
    from docx.oxml import parse_xml

    cell.text = "kept"
    cell._tc.append(
        parse_xml(
            '<w:sdt xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:sdtContent><w:p><w:r><w:t>in a control</w:t></w:r></w:p></w:sdtContent></w:sdt>"
        )
    )


def detail_cell(path: Path) -> str:
    """The text of the last cell of the one table of a file (and it is nowhere else)."""
    blocks = read_with_docling(path).blocks
    assert [block.kind for block in blocks] == ["table"]
    table = blocks[0].table
    assert table is not None
    return [table.header or [], *table.rows][-1][-1]


@pytest.mark.parametrize(
    ("fill", "expected"),
    [
        (one_cell, "Plan: only cell text after"),
        (one_cell_two_deep, "Plan: level one level two"),
        (nothing_but_a_box, "only"),
        (text_around, "before dose 5 mg after"),
        (two_deep, "top mid in deep er end"),
        (content_control, "kept in a control"),
    ],
)
def test_a_cell_of_a_word_table_has_all_its_text_once_and_in_order(
    tmp_path: Path, fill: Callable[[Any], None], expected: str
):
    document = docx.Document()
    table = document.add_table(rows=2, cols=2)
    for number, text in enumerate(["Name", "Detail", "Row"]):
        table.rows[number // 2].cells[number % 2].text = text
    fill(table.rows[1].cells[1])
    path = tmp_path / "cell.docx"
    document.save(str(path))
    assert detail_cell(path) == expected


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        pytest.param(
            "\n\n| dose | days |\n|---|---|\n| 5 mg | 14 |\n\n",
            "dose days 5 mg 14",
            id="a Markdown table",
        ),
        pytest.param(
            "before<table><tr><td>dose</td><td>5 mg</td></tr></table>after",
            "before dose 5 mg after",
            id="an HTML table",
        ),
        pytest.param(
            "before<table><tr><td>only</td></tr></table>", "before only", id="an HTML box"
        ),
    ],
)
def test_a_table_inside_an_html_table_of_a_markdown_file_is_there_once(
    tmp_path: Path, cell: str, expected: str
):
    path = tmp_path / "file.md"
    path.write_bytes(f"<table><tr><td>x</td><td>{cell}</td></tr></table>\n".encode())
    table = read_with_docling(path).blocks[0].table
    assert table is not None
    assert [table.header or [], *table.rows][-1][-1] == expected


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        pytest.param(
            "<table><caption>Cap alone</caption><tr><td>k</td><td>v</td></tr></table>",
            "Cap alone k v",
            id="a caption",
        ),
        pytest.param(
            "<table><caption>Cap one</caption><tr><td>only</td></tr></table>",
            "Cap one only",
            id="a caption and one cell",
        ),
        pytest.param("<table><tr><td>k</td><td>v</td></tr></table>", "k v", id="no caption"),
    ],
)
def test_the_caption_of_a_table_inside_a_cell_stays_with_its_cells(
    tmp_path: Path, cell: str, expected: str
):
    path = tmp_path / "file.md"
    path.write_bytes(f"<table><tr><td>x</td><td>{cell}</td></tr></table>\n".encode())
    parsed = read_with_docling(path)
    assert [b.table for b in parsed.blocks] == [TableData(None, [["x", expected]], None)]
