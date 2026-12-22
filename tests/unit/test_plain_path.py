import json
import threading
from collections.abc import Callable
from math import ceil
from pathlib import Path

import pytest

from research_assistant.chunking.fixed import chunk_fixed
from research_assistant.chunking.model import MAX_CHARACTERS_PER_TOKEN
from research_assistant.errors import UserFacingError
from research_assistant.parsing.model import Block, ParsedDocument, TableData, clean_text
from research_assistant.parsing.plain_reader import read_plain

SPECIAL_TOKENS = 2


def count(text: str) -> int:
    """Behaves like a word-piece tokenizer: long words are several tokens, plus two specials.

    Like the real BERT tokenizer, a word of over 100 characters is one unknown token.
    """
    return SPECIAL_TOKENS + sum(
        1 if len(word) > 100 else ceil(len(word) / 6) for word in text.split()
    )


def count_pieces(text: str) -> int:
    """Like ``count`` but with no unknown-word rule: a long word is always many tokens."""
    return SPECIAL_TOKENS + sum(ceil(len(word) / 6) for word in text.split())


class CountedCharacters:
    """A token counter that also adds up how many characters it was given."""

    def __init__(self) -> None:
        self.characters = 0

    def __call__(self, text: str) -> int:
        self.characters += len(text)
        return count_pieces(text)


def doc_of(*blocks: Block, page_count: int | None = None) -> ParsedDocument:
    return ParsedDocument(title="t", blocks=list(blocks), page_count=page_count, reader="plain")


def para(text: str, page: int | None = None) -> Block:
    return Block(kind="paragraph", text=text, page=page)


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


@pytest.fixture
def count_tokens() -> Callable[[str], int]:
    return count


@pytest.fixture
def long_doc() -> ParsedDocument:
    return doc_of(para(words(2000)))


@pytest.fixture
def two_page_doc() -> ParsedDocument:
    return doc_of(para("alpha beta", 1), para("gamma delta", 2), page_count=2)


@pytest.fixture
def parsed_with_table() -> ParsedDocument:
    table = TableData(header=["a", "b"], rows=[["1", "2"], ["3", "4"]], caption="Table 1")
    return doc_of(
        Block(kind="heading", text="Intro", page=1, level=2),
        para("Some text.", 1),
        Block(kind="table", text="", page=2, table=table),
        Block(kind="table", text="", page=None, table=TableData(None, [["x"]], None)),
        page_count=2,
    )


# --- the four tests from the brief -------------------------------------------------------


def test_plain_reader_keeps_page_numbers(two_page_pdf: Path) -> None:
    assert [b.page for b in read_plain(two_page_pdf, "t").blocks] == [1, 2]


def test_parsed_document_round_trips_through_json(parsed_with_table: ParsedDocument) -> None:
    restored = ParsedDocument.from_json(json.loads(json.dumps(parsed_with_table.to_json())))
    assert restored == parsed_with_table


def test_fixed_chunks_cover_all_text_within_size(
    long_doc: ParsedDocument, count_tokens: Callable[[str], int]
) -> None:
    chunks = chunk_fixed(long_doc, count_tokens)
    assert all(c.token_count <= 350 for c in chunks)
    assert set(long_doc.blocks[0].text.split()) <= set(
        " ".join(c.display_text for c in chunks).split()
    )


def test_chunk_spanning_pages_records_both(
    two_page_doc: ParsedDocument, count_tokens: Callable[[str], int]
) -> None:
    first = chunk_fixed(two_page_doc, count_tokens)[0]
    assert (first.page_start, first.page_end) == (1, 2)


# --- text cleanup -----------------------------------------------------------------------


def test_clean_text_removes_what_postgres_cannot_store() -> None:
    dirty = "a\x00b\ud800c\x07d\x7fe\ufffef\x02g tab\tkeep\nline\r\nnext\rend"
    cleaned = clean_text(dirty)
    assert cleaned == "abcdefg tab\tkeep\nline\nnext\nend"
    assert json.loads(json.dumps(cleaned, ensure_ascii=True)) == cleaned
    cleaned.encode("utf-8")  # a lone surrogate would raise here


@pytest.mark.parametrize(
    "separator", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x1f", "\x85", "\u2028", "\u2029"]
)
def test_clean_text_keeps_words_apart_where_a_control_character_separated_them(
    separator: str,
) -> None:
    assert clean_text(f"one{separator}two").split() == ["one", "two"]


def test_form_feed_ends_the_paragraph_in_a_text_file(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("page one\x0cpage two\x0bx\x1cy\x85z", encoding="utf-8")
    assert [b.text for b in read_plain(path, "t").blocks] == ["page one", "page two\nx y\nz"]


def test_clean_text_keeps_ordinary_unicode() -> None:
    assert clean_text("naïve café 日本語 😀") == "naïve café 日本語 😀"


# --- reading ----------------------------------------------------------------------------


def test_empty_pdf_page_between_two_full_ones_keeps_numbering(
    make_pdf: Callable[[list[list[str]]], Path],
) -> None:
    parsed = read_plain(make_pdf([["one"], [], ["three"]]), "t")
    assert [(b.page, b.text) for b in parsed.blocks] == [(1, "one"), (3, "three")]
    assert parsed.page_count == 3
    assert parsed.reader == "plain"


def test_pdf_without_text_has_no_blocks_but_a_page_count(
    make_pdf: Callable[[list[list[str]]], Path],
) -> None:
    parsed = read_plain(make_pdf([[], []]), "t")
    assert parsed.blocks == []
    assert parsed.page_count == 2


def test_pdf_is_recognised_by_content_not_name(two_page_pdf: Path, tmp_path: Path) -> None:
    renamed = tmp_path / "notes.txt"
    renamed.write_bytes(two_page_pdf.read_bytes())
    assert [b.page for b in read_plain(renamed, "t").blocks] == [1, 2]


def test_hyphenated_line_break_joins_the_word(
    make_pdf: Callable[[list[list[str]]], Path],
) -> None:
    parsed = read_plain(make_pdf([["An extraordinarily-", "long word"]]), "t")
    text = parsed.blocks[0].text
    assert "extraordinarilylong" in text
    assert not any(ord(c) < 32 and c not in "\n\t" for c in text)


def test_pdf_file_can_be_deleted_after_reading(two_page_pdf: Path) -> None:
    read_plain(two_page_pdf, "t")
    two_page_pdf.unlink()  # fails on Windows if the file is still open


def test_pdf_can_be_read_from_several_threads(two_page_pdf: Path) -> None:
    results: list[list[int | None]] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            results.append([b.page for b in read_plain(two_page_pdf, "t").blocks])
        except BaseException as error:  # noqa: BLE001 - collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert results == [[1, 2]] * 8


def test_text_file_gives_one_block_per_paragraph_without_pages(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_text("# Title\nline two\n\n\n  second para  \n\t\nthird\n", encoding="utf-8")
    parsed = read_plain(path, "T")
    assert [b.text for b in parsed.blocks] == ["# Title\nline two", "  second para", "third"]
    assert {b.page for b in parsed.blocks} == {None}
    assert parsed.page_count is None
    assert parsed.title == "T"


def test_text_file_drops_byte_order_mark_and_control_characters(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xef\xbb\xbfhello\x00 world\r\n\r\nnext")
    assert [b.text for b in read_plain(path, "t").blocks] == ["hello world", "next"]


def test_text_file_that_is_not_utf8_is_refused_in_plain_words(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes("café".encode("latin-1"))
    with pytest.raises(UserFacingError, match="UTF-8"):
        read_plain(path, "t")


# --- chunking ---------------------------------------------------------------------------


def test_every_chunk_fits_and_text_is_a_slice_of_the_original(
    long_doc: ParsedDocument,
) -> None:
    chunks = chunk_fixed(long_doc, count, size=40, overlap=8)
    original = long_doc.blocks[0].text
    assert len(chunks) > 10
    for number, chunk in enumerate(chunks):
        assert chunk.ordinal == number
        assert chunk.token_count == count(chunk.display_text) <= 40
        assert chunk.display_text in original
        assert chunk.search_text == chunk.display_text
        assert chunk.kind == "text"
        assert (chunk.section, chunk.label, chunk.table_index, chunk.part_index) == (None,) * 4


def test_neighbouring_chunks_overlap_and_always_move_forward() -> None:
    doc = doc_of(para(words(600)))
    chunks = chunk_fixed(doc, count, size=40, overlap=10)
    original = doc.blocks[0].text
    previous_start = -1
    for before, after in zip(chunks, chunks[1:], strict=False):
        start = original.index(after.display_text)
        assert start > previous_start
        previous_start = start
        shared = set(before.display_text.split()) & set(after.display_text.split())
        assert shared  # they overlap
        assert count(" ".join(shared)) <= 10 + 2  # about ``overlap`` tokens, not more
        assert after.display_text.split()[-1] not in before.display_text.split()


def test_no_chunk_only_repeats_the_end_of_the_one_before() -> None:
    for total in range(30, 120):
        chunks = chunk_fixed(doc_of(para(words(total))), count, size=30, overlap=12)
        for before, after in zip(chunks, chunks[1:], strict=False):
            assert not before.display_text.endswith(after.display_text)
            assert after.display_text.split()[-1] not in before.display_text.split()


def test_all_words_survive_for_many_sizes() -> None:
    text = words(257)
    for size, overlap in [(5, 0), (8, 3), (30, 29), (350, 50), (1000, 50)]:
        chunks = chunk_fixed(doc_of(para(text)), count, size=size, overlap=overlap)
        seen = " ".join(c.display_text for c in chunks).split()
        assert set(text.split()) <= set(seen)
        assert all(c.token_count <= size for c in chunks)


def test_a_word_longer_than_the_limit_is_cut_and_nothing_is_lost() -> None:
    url = "https://example.com/" + "a" * 500
    doc = doc_of(para(f"see {url} for more"))
    chunks = chunk_fixed(doc, count, size=20, overlap=4)
    assert all(c.token_count <= 20 for c in chunks)
    assert len(chunks) > 2
    assert all(len(c.display_text) <= 20 * MAX_CHARACTERS_PER_TOKEN for c in chunks)
    # Cut pieces do not repeat each other, so together they are exactly the original text.
    assert "".join(c.display_text.replace(" ", "") for c in chunks) == f"see{url}formore"


def test_text_without_spaces_is_cut_to_size_and_complete() -> None:
    text = "日本語のテキスト" * 200
    chunks = chunk_fixed(doc_of(para(text)), count, size=20, overlap=0)
    assert all(c.token_count <= 20 for c in chunks)
    assert "".join(c.display_text for c in chunks) == text


def test_a_cut_word_is_split_without_repeats() -> None:
    text = "x" * 600
    chunks = chunk_fixed(doc_of(para(text)), count, size=20, overlap=10)
    assert all(c.token_count <= 20 for c in chunks)
    assert len(chunks) > 2
    assert "".join(c.display_text for c in chunks) == text


def test_tables_are_flattened_so_no_cell_disappears(parsed_with_table: ParsedDocument) -> None:
    chunks = chunk_fixed(parsed_with_table, count)
    assert len(chunks) == 1
    text = chunks[0].display_text
    for piece in ["Intro", "Some text.", "Table 1", "a | b", "1 | 2", "3 | 4", "x"]:
        assert piece in text
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_empty_document_gives_no_chunks() -> None:
    assert chunk_fixed(doc_of(), count) == []
    assert chunk_fixed(doc_of(para("  \n "), para("")), count) == []


def test_same_input_gives_same_chunks(long_doc: ParsedDocument) -> None:
    assert chunk_fixed(long_doc, count, size=50, overlap=10) == chunk_fixed(
        long_doc, count, size=50, overlap=10
    )


def test_pages_cover_exactly_the_pages_whose_text_is_in_the_chunk() -> None:
    doc = doc_of(
        para(words(30, "a"), 1),
        para(words(30, "b"), 2),
        para(words(30, "c"), 3),
        page_count=3,
    )
    chunks = chunk_fixed(doc, count, size=30, overlap=4)
    for chunk in chunks:
        present = {
            page
            for page, prefix in [(1, "a"), (2, "b"), (3, "c")]
            if f" {prefix}" in f" {chunk.display_text}"
        }
        assert (chunk.page_start, chunk.page_end) == (min(present), max(present))


def test_chunks_of_a_document_without_pages_have_no_pages() -> None:
    chunk = chunk_fixed(doc_of(para("a b c")), count)[0]
    assert (chunk.page_start, chunk.page_end) == (None, None)


def test_invalid_sizes_are_refused() -> None:
    with pytest.raises(ValueError):
        chunk_fixed(doc_of(para("a")), count, size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_fixed(doc_of(para("a")), count, size=0, overlap=0)


def test_thousand_page_document_is_chunked_completely() -> None:
    pages = [para(words(500, f"p{n}_"), n) for n in range(1, 1001)]
    doc = doc_of(*pages, page_count=1000)
    assert sum(len(b.text) for b in doc.blocks) > 2_500_000
    chunks = chunk_fixed(doc, count)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 1000


# --- bounds on the text handed to `count`, and on chunk length ------------------------------


def test_one_very_long_word_costs_time_in_proportion_to_its_length() -> None:
    text = "".join(chr(0x4E00 + i % 3000) for i in range(40_000))
    counter = CountedCharacters()
    chunks = chunk_fixed(doc_of(para(text)), counter)
    assert "".join(c.display_text for c in chunks) == text
    assert counter.characters < 25 * len(text)


def test_ordinary_text_costs_time_in_proportion_to_its_length() -> None:
    text = words(60_000)
    counter = CountedCharacters()
    chunk_fixed(doc_of(para(text)), counter)
    assert counter.characters < 60 * len(text)


def test_count_is_never_given_more_text_than_a_chunk_could_hold() -> None:
    longest = 0

    def counting(text: str) -> int:
        nonlocal longest
        longest = max(longest, len(text))
        return count(text)

    chunk_fixed(doc_of(para("a" * 100_000 + " " + words(2000))), counting, size=350)
    assert longest <= 350 * MAX_CHARACTERS_PER_TOKEN


def test_a_long_word_that_counts_as_one_token_still_makes_bounded_chunks() -> None:
    word = "QUJD" * 50_000  # like base64: the tokenizer calls it a single unknown token
    chunks = chunk_fixed(doc_of(para(word)), count)
    assert all(len(c.display_text) <= 350 * MAX_CHARACTERS_PER_TOKEN for c in chunks)
    assert "".join(c.display_text for c in chunks) == word


def test_wrapped_base64_makes_bounded_chunks_and_loses_nothing() -> None:
    lines = ["".join(chr(65 + (i * 7 + j) % 26) for j in range(120)) for i in range(1500)]
    chunks = chunk_fixed(doc_of(para(" ".join(lines))), count)
    assert all(len(c.display_text) <= 350 * MAX_CHARACTERS_PER_TOKEN for c in chunks)
    assert all(c.token_count <= 350 for c in chunks)
    seen = set(" ".join(c.display_text for c in chunks).split())
    assert set(lines) <= seen


def test_long_runs_of_white_space_make_bounded_chunks_and_lose_nothing() -> None:
    text = "start" + " " * 50_000 + "middle" + "\n" * 50_000 + "end"
    chunks = chunk_fixed(doc_of(para(text)), count)
    assert all(len(c.display_text) <= 350 * MAX_CHARACTERS_PER_TOKEN for c in chunks)
    assert set(" ".join(c.display_text for c in chunks).split()) == {"start", "middle", "end"}


def test_length_bound_scales_with_size() -> None:
    chunks = chunk_fixed(doc_of(para("x" * 5000)), count, size=20, overlap=5)
    assert max(len(c.display_text) for c in chunks) == 20 * MAX_CHARACTERS_PER_TOKEN


def test_overlap_is_also_bounded_in_characters() -> None:
    lines = [f"{i:04d}" + "Q" * 116 for i in range(300)]
    chunks = chunk_fixed(doc_of(para(" ".join(lines))), count)
    assert len(chunks) < 80  # not one new word per chunk
    for before, after in zip(chunks, chunks[1:], strict=False):
        shared = set(before.display_text.split()) & set(after.display_text.split())
        assert sum(len(word) for word in shared) <= 50 * MAX_CHARACTERS_PER_TOKEN


def test_a_text_file_that_mentions_the_pdf_header_is_read_as_text(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("A PDF file starts with %PDF- and a version.\n\nSecond paragraph.")
    parsed = read_plain(path, "notes")
    assert [block.text for block in parsed.blocks] == [
        "A PDF file starts with %PDF- and a version.",
        "Second paragraph.",
    ]


def read_text(tmp_path: Path, text: str) -> ParsedDocument:
    path = tmp_path / "notes.txt"
    path.write_text(text, encoding="utf-8", newline="\n")
    return read_plain(path, "t")


def test_an_indented_paragraph_keeps_the_indent_of_its_first_line(tmp_path: Path):
    parsed = read_text(tmp_path, "Intro\n\n    total = 1\n      more = 2\n\nAfter   \n")
    assert [b.text for b in parsed.blocks] == [
        "Intro",
        "    total = 1\n      more = 2",
        "After",
    ]


def test_a_fenced_block_stays_whole_with_its_blank_lines_and_is_code(tmp_path: Path):
    text = "Before\n\n```python\ndef f():\n\n    return 1\n```\n\nAfter\n"
    parsed = read_text(tmp_path, text)
    assert [(b.kind, b.text) for b in parsed.blocks] == [
        ("paragraph", "Before"),
        ("code", "def f():\n\n    return 1"),
        ("paragraph", "After"),
    ]


def test_a_tilde_fence_works_too_and_a_fence_that_is_never_closed_runs_to_the_end(tmp_path: Path):
    parsed = read_text(tmp_path, "~~~\none\n\ntwo\n~~~\n\n```\nopen\n\nstill code\n")
    assert [(b.kind, b.text) for b in parsed.blocks] == [
        ("code", "one\n\ntwo"),
        ("code", "open\n\nstill code"),
    ]


def test_a_text_with_blank_lines_only_has_no_blocks(tmp_path: Path):
    assert read_text(tmp_path, " \n\n\t\n").blocks == []
