"""The splitter that follows the structure of a document. Tokens are counted by a stand-in that
splits words and punctuation as the real tokenizer does, so no model is needed."""

import random
import re
import time
from collections import Counter

import pytest

from research_assistant.chunking.model import MAX_CHARACTERS_PER_TOKEN, Chunk
from research_assistant.chunking.structural import (
    chunk_structural,
    table_markdown,
    table_search_text,
)
from research_assistant.parsing.model import Block, ParsedDocument, TableData


def count(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text)) + 2  # the two special tokens


def heading(text: str, level: int = 1, page: int | None = None) -> Block:
    return Block("heading", text, page, level=level)


def paragraph(text: str, page: int | None = None) -> Block:
    return Block("paragraph", text, page)


def item(text: str, page: int | None = None) -> Block:
    return Block("list_item", text, page)


def code(text: str, page: int | None = None) -> Block:
    return Block("code", text, page)


def table(
    rows: list[list[str]],
    header: list[str] | None = None,
    caption: str | None = None,
    page: int | None = None,
) -> Block:
    return Block("table", "", page, table=TableData(header=header, rows=rows, caption=caption))


def doc(*blocks: Block) -> ParsedDocument:
    return ParsedDocument("paper", list(blocks), None, "docling")


HEADER = ["Model", "Dropout", "Score"]
RESULTS = [["base", "0.1", "25.8"], ["large", "0.3", "26.4"]]
T = TableData(header=HEADER, rows=RESULTS, caption=None)
CAPTION = "Table 3: Results by model"


def results(rows: int) -> list[list[str]]:
    return [[f"model-{n}", "0.1", f"score {n}"] for n in range(rows)]


def sentences(n: int, prefix: str = "Sentence") -> str:
    return " ".join(f"{prefix} {i} says that the setting was changed once." for i in range(n))


def tables(chunks: list[Chunk]) -> list[Chunk]:
    return [c for c in chunks if c.kind == "table"]


def data_lines(chunk: Chunk) -> list[str]:
    """The rows of the Markdown table of a chunk, without the header and the line under it."""
    lines = [line for line in chunk.display_text.split("\n") if line.startswith("|")]
    return lines[2:]


def within(chunk: Chunk, target: int = 350) -> bool:
    prefix = f"{chunk.section}\n" if chunk.section else ""
    return all(
        count(prefix + text) <= target and len(text) <= target * MAX_CHARACTERS_PER_TOKEN
        for text in (chunk.display_text, chunk.search_text)
    )


# ---- tables ----------------------------------------------------------------------------------


def test_small_table_is_one_chunk_with_caption_and_section():
    chunks = chunk_structural(
        doc(
            heading("3 Experiments"),
            heading("3.2 Results", 2),
            table(RESULTS, HEADER, CAPTION, page=8),
        ),
        count,
    )
    (piece,) = chunks
    assert piece.kind == "table"
    assert piece.display_text == (
        "Table 3: Results by model\n\n| Model | Dropout | Score |\n| --- | --- | --- |\n"
        "| base | 0.1 | 25.8 |\n| large | 0.3 | 26.4 |"
    )
    assert piece.search_text.startswith(CAPTION)
    assert "Model: large; Dropout: 0.3; Score: 26.4" in piece.search_text
    assert (piece.section, piece.label) == ("3 Experiments > 3.2 Results", "Table 3")
    assert (piece.page_start, piece.page_end, piece.table_index, piece.part_index) == (8, 8, 0, 0)
    assert piece.token_count == count(piece.display_text)


def test_large_table_pieces_repeat_caption_and_header():
    chunks = chunk_structural(doc(table(results(200), HEADER, CAPTION)), count)
    pieces = tables(chunks)
    assert len(pieces) > 1
    assert all(
        p.display_text.startswith("Table 3: Results by model\n\n| Model | Dropout | Score |")
        for p in pieces
    )
    assert [p.part_index for p in pieces] == list(range(len(pieces)))
    assert all(p.label == "Table 3" and p.table_index == 0 for p in pieces)
    assert all(within(p) for p in pieces)


def test_every_row_appears_exactly_once():
    chunks = chunk_structural(doc(table(results(200), HEADER, CAPTION)), count)
    rows = [line for c in chunks for line in data_lines(c)]
    assert rows == [f"| model-{n} | 0.1 | score {n} |" for n in range(200)]
    searched = "\n".join(c.search_text for c in chunks)
    assert Counter(re.findall(r"Model: (model-\d+);", searched)) == Counter(
        f"model-{n}" for n in range(200)
    )


def test_both_texts_of_a_piece_stay_under_the_target_with_long_column_names():
    header = ["Validation accuracy after the final epoch of training " + str(n) for n in range(4)]
    rows = [[str(n), "1", "2", "3"] for n in range(100)]
    pieces = chunk_structural(doc(table(rows, header, CAPTION)), count)
    assert len(pieces) > 5 and all(within(p) for p in pieces)


def test_search_text_pairs_values_with_columns():
    assert table_search_text(T) == (
        "Model: base; Dropout: 0.1; Score: 25.8\nModel: large; Dropout: 0.3; Score: 26.4"
    )
    assert table_search_text(T, slice(1, 2)) == "Model: large; Dropout: 0.3; Score: 26.4"


def test_table_markdown_takes_some_rows_and_keeps_caption_and_header():
    captioned = TableData(header=HEADER, rows=RESULTS, caption=CAPTION)
    assert table_markdown(captioned, slice(1, 2)) == (
        f"{CAPTION}\n\n| Model | Dropout | Score |\n| --- | --- | --- |\n| large | 0.3 | 26.4 |"
    )


def test_a_cell_cannot_add_a_column_or_a_row():
    markdown = table_markdown(TableData(["a|b", "c"], [["1 | 2", "x\ny"]], None))
    assert markdown == "| a\\|b | c |\n| --- | --- |\n| 1 \\| 2 | x y |"


def test_table_without_header_keeps_all_values():
    pieces = chunk_structural(doc(table([["alpha", "1"], ["beta", "2"]], None, CAPTION)), count)
    (piece,) = pieces
    assert data_lines(piece) == ["| alpha | 1 |", "| beta | 2 |"]
    assert "alpha; 1" in piece.search_text and "beta; 2" in piece.search_text


def test_a_header_only_table_and_a_ragged_row_keep_their_values():
    (only,) = chunk_structural(doc(table([], ["Alpha", "Beta"])), count)
    assert "Alpha" in only.display_text and "Beta" in only.search_text
    (ragged,) = chunk_structural(doc(table([["1", "2", "3"]], ["a"])), count)
    assert "| 1 | 2 | 3 |" in ragged.display_text and "a: 1; 2; 3" in ragged.search_text


def test_one_huge_cell_does_not_crash_or_lose_text():
    huge = "word " * 5000 + "Q" * 20_000
    chunks = chunk_structural(
        doc(table([["a", "b"], ["c", huge], ["e", "f"]], ["x", "y"], CAPTION)), count
    )
    (long,) = [c for c in chunks if huge.strip() in c.display_text]  # one row is never cut
    assert long.display_text.startswith(f"{CAPTION}\n\n| x | y |")
    assert data_lines(long) == [f"| c | {huge} |"]
    assert huge.strip() in long.search_text
    assert [line for c in chunks for line in data_lines(c)] == [
        "| a | b |",
        f"| c | {huge} |",
        "| e | f |",
    ]


def test_a_header_too_large_to_repeat_is_kept_once_as_a_row():
    huge = "word " * 1000
    chunks = chunk_structural(doc(table([["1"], ["2"]], [huge.strip()], CAPTION)), count)
    assert sum(c.display_text.count(huge.strip()) for c in chunks) == 1
    assert all(within(c) for c in chunks if huge.strip() not in c.display_text)


def test_a_long_caption_is_shortened_in_the_pieces_and_kept_once_in_full():
    caption = "Table 7: " + "results of the long study " * 30 + "end"
    chunks = chunk_structural(doc(table(results(100), HEADER, caption)), count)
    pieces = tables(chunks)
    assert len(pieces) > 1
    assert sum(c.display_text.count(caption) for c in chunks) == 1
    assert all(p.display_text.startswith("Table 7: results of") for p in pieces)
    assert all(len(p.display_text.split("\n\n")[0]) <= 200 for p in pieces[1:])
    assert all(p.label == "Table 7" and within(p) for p in pieces)


@pytest.mark.parametrize(
    ("caption", "page", "label"),
    [
        ("Table 3: Results", 8, "Table 3"),
        ("TABLE IV. Results", 8, "Table IV"),
        ("Table S1.2 Results", None, "Table S1.2"),
        ("Table of results", 8, "Table on page 8"),
        ("Table 3a: Results", 8, "Table 3a"),
        ("Table 3-1. Results", 8, "Table 3-1"),
        ("Table X-ray results", 8, "Table on page 8"),
        ("Table 3D results", 8, "Table 3D"),
        (None, 8, "Table on page 8"),
        ("Results (see Table 3)", None, "Table in 2 Method"),
    ],
)
def test_the_label_of_a_table(caption: str | None, page: int | None, label: str):
    (piece,) = chunk_structural(
        doc(heading("2 Method"), table(RESULTS, HEADER, caption, page)), count
    )
    assert piece.label == label


def test_tables_are_numbered_by_position():
    chunks = chunk_structural(doc(table(RESULTS), paragraph("between"), table(RESULTS)), count)
    assert [c.table_index for c in chunks] == [0, None, 1]
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_a_table_of_empty_cells_makes_no_chunk():
    empty = table([["", " "], ["", ""]], ["", ""])
    assert chunk_structural(doc(empty), count) == []
    chunks = chunk_structural(doc(empty, table(RESULTS)), count)
    assert [c.table_index for c in chunks] == [1]  # still numbered by position
    (captioned,) = chunk_structural(doc(table([["", ""]], None, CAPTION)), count)
    assert captioned.search_text == CAPTION


def test_a_table_with_a_header_and_only_empty_rows_is_found_by_its_column_names():
    empty = TableData(["w1", "w2"], [["", ""], [" ", ""]], None)
    assert table_search_text(empty) == "w1; w2"
    (chunk,) = chunk_structural(doc(Block("table", "", None, table=empty)), count)
    assert chunk.search_text == "w1; w2"
    assert data_lines(chunk) == ["|  |  |", "|   |  |"]


@pytest.mark.parametrize("header", [["Model", "Score"], None])
def test_no_piece_of_a_table_has_an_empty_search_text(header: list[str] | None):
    rows = [["alpha", "1"], *[["", ""]] * 100, ["omega", "2"]]
    pieces = chunk_structural(doc(table(rows, header)), count, target=60, overlap=10)
    assert len(pieces) > 3 and all(p.search_text.strip() and within(p, 60) for p in pieces)
    shown = sum(len(data_lines(p)) for p in pieces)
    assert shown == len(rows)  # every row is still there, the empty ones too


def test_text_and_table_never_share_a_chunk():
    chunks = chunk_structural(
        doc(paragraph("Before."), table(RESULTS, HEADER), paragraph("After.")), count
    )
    assert [c.kind for c in chunks] == ["text", "table", "text"]
    assert [c.display_text for c in chunks if c.kind == "text"] == ["Before.", "After."]
    assert all(c.label is None and c.table_index is None for c in chunks if c.kind == "text")


# ---- headings, joining and pages -------------------------------------------------------------


def test_heading_starts_a_new_chunk():
    chunks = chunk_structural(
        doc(
            heading("1 Intro"),
            paragraph("First."),
            heading("2 Method"),
            paragraph("Second."),
            heading("2.1 Data", 2),
            paragraph("Third."),
            heading("3 End"),
            paragraph("Fourth."),
        ),
        count,
    )
    assert [(c.section, c.display_text) for c in chunks] == [
        ("1 Intro", "First."),
        ("2 Method", "Second."),
        ("2 Method > 2.1 Data", "Third."),
        ("3 End", "Fourth."),
    ]
    assert all(c.search_text == c.display_text and c.kind == "text" for c in chunks)


def test_heading_levels_that_jump_still_give_a_path():
    chunks = chunk_structural(
        doc(
            heading("Deep", 3),
            paragraph("a"),
            heading("Top", 1),
            heading("Third", 3),
            paragraph("b"),
            heading("Second", 2),
            paragraph("c"),
        ),
        count,
    )
    assert [c.section for c in chunks] == ["Deep", "Top > Third", "Top > Second"]


def test_a_heading_with_nothing_under_it_is_not_lost_and_keeps_its_page():
    chunks = chunk_structural(
        doc(
            heading("A Title", page=1),
            heading("Abstract", page=2),
            paragraph("Body.", page=2),
            heading("Appendix", page=7),
        ),
        count,
    )
    assert [(c.section, c.display_text, c.page_start, c.page_end) for c in chunks] == [
        (None, "A Title", 1, 1),
        ("Abstract", "Body.", 2, 2),
        (None, "Appendix", 7, 7),
    ]


def test_without_pages_what_stands_under_no_heading_has_a_paragraph_number():
    chunks = chunk_structural(
        doc(
            paragraph("Before any heading."),
            table(RESULTS),
            heading("A Title"),
            heading("Abstract"),
            paragraph("Body."),
        ),
        count,
    )
    assert [c.section for c in chunks] == ["Paragraph 1", "Paragraph 2", "Paragraph 3", "Abstract"]
    assert chunks[1].label == "Table in Paragraph 2"


def test_with_pages_what_stands_before_the_first_heading_has_no_section():
    chunks = chunk_structural(
        doc(paragraph("Before.", page=1), heading("A"), paragraph("Body.", page=1)), count
    )
    assert [c.section for c in chunks] == [None, "A"]


@pytest.mark.parametrize("levels", [(1, 2), (1, 2, 3)])
def test_a_heading_left_out_of_a_long_path_stands_before_the_text_under_it(levels: tuple):
    names = [f"Heading {level} " + "about the long study " * 7 + "end" for level in levels]
    chunks = chunk_structural(
        doc(
            *(heading(name, level) for name, level in zip(names, levels, strict=True)),
            paragraph("Body."),
            heading("Next"),
            paragraph("More."),
        ),
        count,
    )
    assert [c.display_text for c in chunks] == [*names[:-1], "Body.", "More."]
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert chunks[-2].section == names[-1]


def test_a_very_long_heading_is_shortened_and_kept_in_full_as_text():
    long = "A heading that goes on " * 40
    chunks = chunk_structural(doc(heading(long), paragraph("Body.")), count)
    assert all(len(c.section or "") <= 200 and within(c) for c in chunks)
    assert long.strip() in chunks[0].display_text and "Body." in chunks[-1].display_text


def test_paragraphs_and_list_items_are_joined_and_nothing_inside_a_block_changes():
    block = "def f():\n    return  1"
    (chunk,) = chunk_structural(
        doc(paragraph("A  b"), paragraph("C"), item("1. one"), item("2. two"), code(block)), count
    )
    assert chunk.display_text == f"A  b\n\nC\n\n1. one\n2. two\n\n{block}"


def test_blocks_are_added_until_the_next_would_pass_the_target():
    blocks = [paragraph(sentences(3, f"P{n}")) for n in range(8)]  # 33 tokens each
    chunks = chunk_structural(doc(*blocks), count, target=100, overlap=20)
    assert [c.display_text.count("P") for c in chunks] == [9, 9, 6]
    assert all(within(c, 100) for c in chunks)


def test_page_ranges_cover_only_the_blocks_in_the_chunk():
    chunks = chunk_structural(
        doc(
            paragraph(sentences(5), page=1),
            paragraph("two", page=2),
            paragraph(sentences(5), page=3),
        ),
        count,
        target=70,
        overlap=10,
    )
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 2), (3, 3)]


def test_a_file_without_headings_uses_the_paragraph_number():
    blocks = [paragraph(sentences(3)) for _ in range(5)]
    chunks = chunk_structural(doc(*blocks, table(RESULTS)), count, target=70, overlap=10)
    assert [c.section for c in chunks] == [
        "Paragraph 1",
        "Paragraph 3",
        "Paragraph 5",
        "Paragraph 6",
    ]
    assert chunks[-1].label == "Table in Paragraph 6"


# ---- cutting a long block --------------------------------------------------------------------


def test_overlap_only_inside_a_cut_passage():
    blocks = [paragraph("Short one."), paragraph(sentences(60)), paragraph("Short two.")]
    chunks = chunk_structural(doc(*blocks), count, target=100, overlap=30)
    assert chunks[0].display_text == "Short one."  # nothing of it in the cut pieces
    pieces = [c.display_text for c in chunks[1:]]
    assert len(pieces) > 5 and all(within(c, 100) for c in chunks)
    said = [re.findall(r"Sentence (\d+) ", p) for p in pieces]
    for before, after in zip(said, said[1:], strict=False):
        assert set(before) & set(after)  # the pieces overlap ...
        assert int(after[-1]) > int(before[-1])  # ... and go forward
    assert all(p.split("\n\n")[0].endswith(".") for p in pieces)  # cut between sentences
    assert sorted({int(n) for group in said for n in group}) == list(range(60))


def numbered_sentences(lengths: list[int]) -> str:
    """Sentences of that many words; every word is there once, so what two chunks have in common
    was really repeated."""
    number = iter(range(1_000_000))
    return " ".join(" ".join(f"w{next(number)}" for _ in range(n)) + "." for n in lengths)


def shared_words(before: Chunk, after: Chunk) -> list[str]:
    """The end of ``before`` that ``after`` starts with."""
    first, second = before.display_text.split(), after.display_text.split()
    return next((first[i:] for i in range(len(first)) if second[: len(first) - i] == first[i:]), [])


@pytest.mark.parametrize(
    ("lengths", "target", "overlap"),
    [
        pytest.param([49, 55, 60] * 8, 350, 50, id="a little longer than the overlap"),
        pytest.param([40] * 20, 60, 10, id="many times the overlap"),
        pytest.param([300, 320, 345, 30] * 3, 350, 50, id="nearly as long as a chunk"),
        pytest.param([random.Random(1).randint(1, 90) for _ in range(300)], 350, 50, id="random"),
        pytest.param([random.Random(2).randint(1, 200) for _ in range(200)], 350, 50, id="wider"),
        pytest.param([3, 80, 2, 90, 1] * 20, 100, 30, id="short and long in turns"),
        pytest.param([50, 70] * 10, 100, 90, id="a large overlap"),
    ],
)
def test_every_cut_inside_a_passage_shares_about_the_overlap(
    lengths: list[int], target: int, overlap: int
):
    text = numbered_sentences(lengths)
    chunks = chunk_structural(doc(paragraph(text)), count, target, overlap)
    assert len(chunks) > 2 and all(within(c, target) for c in chunks)
    said = chunks[0].display_text.split()
    for before, after in zip(chunks, chunks[1:], strict=False):
        shared = shared_words(before, after)
        # a word and its full stop count two
        assert overlap - 3 <= count(" ".join(shared)) <= overlap
        new = after.display_text.split()[len(shared) :]
        assert new  # every piece goes on
        said += new
    assert said == text.split()


@pytest.mark.parametrize("short", ["e.g.", "i.e.", "et al.", "Fig.", "0.", "J."])
def test_a_passage_is_not_cut_after_an_abbreviation_or_a_number(short: str):
    head = f"The values of one two three four five six {short}"
    sentence = f"{head} seven eight nine ten."
    # Room for a sentence and the next one up to the abbreviation: a cut there would be taken.
    target = count(f"Paragraph 1\n{sentence} {head}")
    chunks = chunk_structural(doc(paragraph(" ".join([sentence] * 30))), count, target, 0)
    assert len(chunks) > 3
    assert all(
        c.display_text.startswith("The values") and c.display_text.endswith("ten.") for c in chunks
    )


def test_a_long_code_block_is_cut_between_lines_and_keeps_its_indents():
    lines = [f"    value_{n} = compute(value_{n}, {n})" for n in range(80)]
    chunks = chunk_structural(doc(code("\n".join(lines))), count, target=100, overlap=20)
    assert len(chunks) > 3
    got = [line for c in chunks for line in c.display_text.split("\n")]
    assert all(line in lines for line in got)  # never a part of a line, indents kept
    assert list(dict.fromkeys(got)) == lines
    assert all(within(c, 100) for c in chunks)


def test_the_overlap_of_code_leaves_room_for_the_next_line():
    short = [f"a{n} = {n}" for n in range(12)]
    long = " ".join(f"b{n}" for n in range(92))  # nearly a chunk by itself
    chunks = chunk_structural(doc(code("\n".join([*short, long, *short]))), count, 100, 40)
    assert all(within(c, 100) for c in chunks)
    assert any(long in c.display_text for c in chunks)


def test_a_line_of_code_that_is_too_long_keeps_its_indent():
    line = "        " + " ".join(f"word{n}" for n in range(200))
    full = " ".join(f"s{n}" for n in range(56))  # the piece after it starts the long line
    chunks = chunk_structural(doc(code(f"{full}\n{line}")), count, target=60, overlap=0)
    assert any(c.display_text.startswith("        word0 ") for c in chunks)


def test_a_word_too_long_for_a_chunk_is_cut_inside_it():
    blob = "QmFzZTY0" * 3000
    chunks = chunk_structural(doc(paragraph(f"before {blob} after")), count, target=100, overlap=0)
    assert all(within(c, 100) for c in chunks)
    assert "".join("".join(c.display_text.split()) for c in chunks) == f"before{blob}after"


def test_a_document_with_nothing_in_it_has_no_chunks():
    assert chunk_structural(doc(), count) == []
    assert chunk_structural(doc(paragraph("  \n "), heading(" ")), count) == []


@pytest.mark.parametrize(("target", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_bad_sizes_are_refused(target: int, overlap: int):
    with pytest.raises(ValueError):
        chunk_structural(doc(paragraph("a")), count, target, overlap)


# ---- properties over made-up documents -------------------------------------------------------

WORDS = ["alpha", "beta", "e.g.", "0.1", "Fig.", "3", "x|y", "end.", "why?", "yes!", "Ünïcode"]


def made_up(rng: random.Random) -> ParsedDocument:
    """A document of random blocks in which every word carries its own number."""
    number = iter(range(1_000_000))

    def words(low: int, high: int) -> str:
        chosen = [f"{rng.choice(WORDS)}#{next(number)};" for _ in range(rng.randint(low, high))]
        if chosen and rng.random() < 0.05:
            chosen.append("Z" * rng.randint(300, 1500) + f"#{next(number)};")
        return " ".join(w + ("." if rng.random() < 0.1 else "") for w in chosen)

    blocks: list[Block] = []
    for _ in range(rng.randint(1, 25)):
        kind = rng.choice(["heading", "paragraph", "paragraph", "list_item", "code", "table"])
        page = rng.randint(1, 9)
        if kind == "heading":
            blocks.append(heading(words(1, 6 if rng.random() < 0.9 else 60), rng.randint(1, 4)))
        elif kind == "code":
            lines = [" " * rng.randint(0, 6) + words(0, 12) for _ in range(rng.randint(1, 30))]
            blocks.append(code("\n".join(lines), page))
        elif kind == "table":
            width = rng.randint(1, 4)
            cell = lambda: words(0, 3 if rng.random() < 0.97 else 200)  # noqa: E731
            rows = [[cell() for _ in range(width)] for _ in range(rng.randint(0, 40))]
            header = [words(1, 3) for _ in range(width)] if rng.random() < 0.8 else None
            caption = words(1, 8 if rng.random() < 0.9 else 90) if rng.random() < 0.6 else None
            if rows or header:
                blocks.append(table(rows, header, caption, page))
        else:
            blocks.append(Block(kind, words(1, 30 if rng.random() < 0.8 else 250), page))
    return doc(*blocks)


def token(text: str) -> list[str]:
    return re.findall(r"#(\d+);", text)


@pytest.mark.parametrize("seed", range(150))
def test_nothing_is_lost_repeated_or_reordered(seed: int):
    rng = random.Random(seed)
    parsed = made_up(rng)
    target = rng.choice([80, 150, 350])
    chunks = chunk_structural(parsed, count, target, overlap=target // 7)

    # Every character that is not white space is somewhere.
    # (A word cut in two is found across the chunks that hold its halves, without the overlap
    # of 0 characters that a cut inside a word has.)
    shown = "".join("".join(c.display_text.replace("\\|", "|").split()) for c in chunks)
    everything = shown + " ".join("".join((c.section or "").split()) for c in chunks)
    for block in parsed.blocks:
        texts = [block.text]
        if block.table is not None:
            t = block.table
            texts = [t.caption or "", *(t.header or []), *(cell for row in t.rows for cell in row)]
        for text in texts:
            assert all(word in everything for word in text.split())

    assert all(chunk.search_text.strip() for chunk in chunks)

    # Table rows exactly once, in order.
    wanted_rows = [
        token(" ".join(row))
        for block in parsed.blocks
        if block.table is not None
        for row in block.table.rows
        if token(" ".join(row))
    ]
    found_rows = []
    for chunk in tables(chunks):
        t = parsed.blocks
        table_block = [b for b in t if b.table is not None][chunk.table_index or 0].table
        assert table_block is not None
        header_tokens = set(token(" ".join(table_block.header or [])))
        for line in chunk.display_text.split("\n"):
            if line.startswith("|") and token(line) and not set(token(line)) <= header_tokens:
                found_rows.append(token(line))
    assert found_rows == wanted_rows

    # Text of the blocks: once outside the overlap, and in order.
    body = [
        n
        for block in parsed.blocks
        if block.table is None and block.kind != "heading"
        for n in token(block.text)
    ]
    headings = {n for b in parsed.blocks if b.kind == "heading" for n in token(b.text)}
    captions = {n for b in parsed.blocks if b.table for n in token(b.table.caption or "")}
    seen: list[str] = []
    previous: set[str] = set()
    for chunk in chunks:
        if chunk.kind != "text":
            previous = set()
            continue
        here = [n for n in token(chunk.display_text) if n not in headings | captions]
        new = [n for n in here if n not in previous]
        assert here[len(here) - len(new) :] == new  # what is repeated stands in front
        seen += new
        previous = set(here)
    assert seen == body

    # No chunk over the limits; only a single row that is too long by itself goes over.
    for chunk in chunks:
        assert within(chunk, target) or (chunk.kind == "table" and len(data_lines(chunk)) <= 1)


# ---- quick enough ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(table(results(10_000), HEADER, CAPTION), id="a table of 10,000 rows"),
        pytest.param(paragraph(sentences(20_000)), id="a paragraph of 1 MB"),
        pytest.param(paragraph("x" * 1_000_000), id="a word of 1 MB"),
        pytest.param(paragraph("ab " * 350_000), id="1 MB without sentences"),
    ],
)
def test_splitting_stays_quick(block: Block):
    started = time.perf_counter()
    chunks = chunk_structural(doc(block), count)
    assert chunks and time.perf_counter() - started < 20


def test_many_short_blocks_stay_quick():
    started = time.perf_counter()
    chunk_structural(doc(*(item(f"item {n}") for n in range(20_000))), count)
    assert time.perf_counter() - started < 20
