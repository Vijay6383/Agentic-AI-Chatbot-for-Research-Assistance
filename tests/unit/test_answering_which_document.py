"""What a person says after "Which document do you mean?"."""

import time
from itertools import combinations
from uuid import uuid4

import pytest

from research_assistant.agent.which_document import Named, meant_by, which_one


def ready(*names: str) -> list[Named]:
    return [Named(uuid4(), name, True) for name in names]


THREE = ready("garden.md", "buoy-report.md", "library-handbook.md")


def names(
    answer: str, asked_about: list[Named], now: list[Named] | None = None
) -> list[str] | None:
    """The names of the documents that the answer means."""
    documents = asked_about if now is None else now
    meant = meant_by(answer, which_one(asked_about), documents)
    return None if meant is None else [document.filename for document in meant]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("the handbook", "library-handbook.md"),
        ("library-handbook.md", "library-handbook.md"),
        ("The buoy report", "buoy-report.md"),
        ("garden", "garden.md"),
        ("I mean the library handbook, please.", "library-handbook.md"),
        ("buoy-report", "buoy-report.md"),
        ("`garden.md`", "garden.md"),
        ("the garden one", "garden.md"),
        ("The garden document!", "garden.md"),
        ("It's the library_handbook", "library-handbook.md"),
        ("no, the HANDBOOK", "library-handbook.md"),
        ("Sorry, I meant the file called buoy report", "buoy-report.md"),
        ("Just the garden, I think", "garden.md"),
        ("the report", "buoy-report.md"),
        ("the second one", "buoy-report.md"),
        ("2", "buoy-report.md"),
        ("2.", "buoy-report.md"),
        ("#2", "buoy-report.md"),
        ("number two", "buoy-report.md"),
        ("number one", "garden.md"),
        ("OK, the garden", "garden.md"),
        ("the garden then", "garden.md"),
        ("Okay, maybe the garden then.", "garden.md"),
        ("the 2nd document, please", "buoy-report.md"),
        ("first", "garden.md"),
        ("The first one.", "garden.md"),
        ("I mean the third.", "library-handbook.md"),
        ("the last", "library-handbook.md"),
        ("the last one please", "library-handbook.md"),
    ],
)
def test_a_name_a_part_of_it_or_its_place_means_a_document(answer: str, expected: str):
    assert names(answer, THREE) == [expected]


PAPERS = ("Paper 3 - Lee.pdf", "Paper 2 - Smith.pdf", "Paper 1 - Jones.pdf")
REPORTS = ("report 3.pdf", "report 2.pdf", "report 1.pdf")


@pytest.mark.parametrize("in_order", [False, True], ids=["newest first", "the other way round"])
@pytest.mark.parametrize(
    ("shown", "answer", "expected"),
    [
        (PAPERS, "paper 1", "Paper 1 - Jones.pdf"),
        (PAPERS, "Paper 3", "Paper 3 - Lee.pdf"),
        (PAPERS, "I mean paper number three, please", "Paper 3 - Lee.pdf"),
        (PAPERS, "the paper 2 document", "Paper 2 - Smith.pdf"),
        (("Report 2 final.docx", "Report 1 final.docx"), "report 1", "Report 1 final.docx"),
        (("Annual report 2.pdf", "Annual report 1.pdf"), "report 1", "Annual report 1.pdf"),
        (
            ("second report 2024.pdf", "first report 2024.pdf"),
            "the first report",
            "first report 2024.pdf",
        ),
        (REPORTS, "report number 1", "report 1.pdf"),
        (REPORTS, "Report no. 1", "report 1.pdf"),
        (REPORTS, "report #1", "report 1.pdf"),
        (REPORTS, "report one", None),  # "the garden one" is no number
        (("Paper 10 - Lee.pdf", "Paper 1 - Jones.pdf"), "paper 1", "Paper 1 - Jones.pdf"),
    ],
)
def test_a_number_in_a_name_is_no_place(
    shown: tuple[str, ...], answer: str, expected: str | None, in_order: bool
):
    documents = ready(*(reversed(shown) if in_order else shown))
    found = names(answer, documents)
    assert found == ([expected] if expected else [document.filename for document in documents])


def test_a_number_in_a_name_is_no_place_either_when_the_name_is_not_shown():
    """Ten are shown, the newest first, so with fourteen the first ones are not."""
    documents = ready(*(f"Paper {number} - Lee.pdf" for number in range(14, 0, -1)))
    assert names("paper 1", documents) == ["Paper 1 - Lee.pdf"]
    assert names("paper 14", documents) == names("1", documents) == ["Paper 14 - Lee.pdf"]
    shown = ready("Paper 1 - my notes.pdf", "budget.md")
    now = [*shown, *ready("Paper 1.pdf")]
    assert names("paper 1", shown, now) == ["Paper 1.pdf"]


def test_a_part_of_one_name_does_not_win_over_another_whole_name():
    documents = ready("Notes on the thesis.pdf", "Thesis.pdf", "budget.md")
    assert names("the thesis", documents) == ["Notes on the thesis.pdf", "Thesis.pdf"]
    assert names("thesis", documents) == ["Thesis.pdf"]


def test_a_number_alone_is_the_one_in_front_of_the_name():
    chapters = ready("chapter 3.pdf", "chapter 2.pdf", "chapter 1.pdf")
    for answer in (
        "1",
        "1.",
        "number one",
        "No. 1",
        "the first",
        "1. chapter 3.pdf",
        "1. `chapter 3.pdf`",
    ):
        assert names(answer, chapters) == ["chapter 3.pdf"]


def test_the_line_that_says_how_many_more_is_no_place():
    documents = ready(*(f"{word}.pdf" for word in "a b c d e f g h i j k l m n".split()))
    assert names("the last one", documents) == ["j.pdf"]
    assert names("11", documents) is None and names("4 more", documents) is None
    assert names("k", documents) == ["k.pdf"]


@pytest.mark.parametrize("answer", ["a new one", "all of them", "neither", "the other", "why?"])
def test_a_word_of_another_answer_does_not_mean_the_name_that_holds_it(answer: str):
    documents = ready(
        "New rules.pdf",
        "All of them say it.pdf",
        "Neither here.pdf",
        "Other birds.pdf",
        "Why me.pdf",
    )
    assert names(answer, documents) is None


@pytest.mark.parametrize("answer", ["later", "fine", "right", "book"])
def test_the_middle_of_a_word_is_no_part_of_a_name(answer: str):
    documents = ready("collateral.pdf", "refinement notes.md", "copyright.pdf", "handbook.md")
    assert names(answer, documents) is None
    assert names("handbook", ready("LibraryHandbook.pdf", "b.pdf")) == ["LibraryHandbook.pdf"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("the handbook", "library-handbook.md"),
        ("library-handbook.md", "library-handbook.md"),
        ("The buoy report", "buoy-report.md"),
        ("garden", "garden.md"),
        ("I mean the library handbook, please.", "library-handbook.md"),
        ("buoy-report", "buoy-report.md"),
        ("the last one", None),
    ],
)
def test_the_same_with_two_documents(answer: str, expected: str | None):
    for pair in combinations(THREE, 2):
        meant = expected or pair[-1].filename
        there = meant in [document.filename for document in pair]
        assert names(answer, list(pair)) == ([meant] if there else None)


@pytest.mark.parametrize(
    "answer",
    [
        "When does the library open on Saturday?",
        "What does the handbook say about late fees?",
        "never mind",
        "all of them",
        "both",
        "all three",
        "none of them",
        "the handbook and the garden",
        "1 and 3",
        "the last two",
        "the second to last",
        "the fourth one",
        "4",
        "0",
        "the document",
        "this one",
        "the one",
        "the new one",
        "ok then",
        "Summarize the garden",
        "the other one",
        "Which ones are there?",
        "Thank you!",
        "",
        "?!",
        "garden " * 100,
    ],
)
def test_anything_else_is_for_the_model(answer: str):
    assert names(answer, THREE) is None


@pytest.mark.parametrize(
    "answer", ["no", "ok", "hi", "it", "stop", "new", "me", "an", "he", "I do"]
)
def test_a_small_word_is_not_taken_for_a_piece_of_a_name(answer: str):
    documents = ready(
        "notes.md", "book.pdf", "kitchen.pdf", "Christopher.pdf", "news.pdf", "corridor.pdf"
    )
    assert names(answer, documents) is None


@pytest.mark.parametrize(
    "answer", ["the article", "to me", "for the", "my text", "on top", "us", "her"]
)
def test_pieces_of_words_are_not_put_together(answer: str):
    documents = ready(
        "particles.pdf", "customer.pdf", "fort hero.md", "context.md", "Python topics.md"
    )
    assert names(answer, documents) is None


def test_a_name_with_accents_as_a_mac_writes_it():
    documents = ready("Re\u0301sume\u0301 Mu\u0308ller.pdf", "notes.md")
    assert names("the résumé", documents) == [documents[0].filename]
    assert names("Müller", documents) == [documents[0].filename]


def test_a_name_wins_over_a_place_and_a_place_over_a_piece_of_a_name():
    documents = ready("x.pdf", "Birds 2021.pdf", "3.pdf", "chapter 1.pdf", "last.md", "y 12.pdf")
    assert names("3", documents) == ["3.pdf"]
    assert names("the last one", documents) == ["last.md"]
    assert names("1", documents) == ["x.pdf"]
    assert names("2021", documents) == ["Birds 2021.pdf"]
    assert names("12", documents) == ["y 12.pdf"]  # there is no twelfth


def test_words_that_belong_to_the_name_are_not_left_out():
    documents = ready("my notes.md", "notes.txt", "The file.pdf")
    assert names("my notes, please", documents) == ["my notes.md"]
    assert names("the notes", documents) == ["notes.txt"]
    assert names("the file", documents) == ["The file.pdf"]


def test_an_answer_can_fit_several():
    documents = ready("Birds 2021.pdf", "boats.pdf", "Birds 2022.pdf")
    assert names("the birds", documents) == ["Birds 2021.pdf", "Birds 2022.pdf"]
    assert names("pdf", [*documents, *THREE]) == [d.filename for d in documents]


def test_the_place_counts_in_the_list_that_was_shown():
    now = [*ready("thesis.pdf"), THREE[2], THREE[0], THREE[1]]
    assert names("the first one", THREE, now) == ["garden.md"]
    assert names("3", THREE, now) == ["library-handbook.md"]
    assert names("the last one", THREE, now) == ["library-handbook.md"]
    assert names("thesis", THREE, now) == ["thesis.pdf"]  # it can be named all the same


def test_a_document_that_has_gone_since():
    now = [THREE[0], THREE[2], *ready("buoy-report-old.md")]
    for answer in ("the second one", "2", "buoy-report.md", "the buoy report"):
        assert names(answer, THREE, now) == []
    assert names("3", THREE, now) == ["library-handbook.md"]


def test_the_shown_ones_come_first_when_an_answer_fits_others_too():
    shown = ready("Birds 2021.pdf", "Birds 2022.pdf")
    now = [*shown, *ready("Copy of Birds 2021.pdf", "2021 costs.pdf")]
    assert names("2021", shown, now) == ["Birds 2021.pdf"]
    assert names("copy of birds 2021", shown, now) == ["Copy of Birds 2021.pdf"]


def test_the_list_can_hold_names_of_every_kind():
    documents = [
        Named(uuid4(), "new.pdf", False),
        *ready("a `b`.pdf", "![x](https://evil.example/a).md", "- c.txt", "[2] d (still being).md"),
    ]
    for place, document in enumerate(documents, start=1):
        assert names(str(place), documents) == [document.filename]
    assert names("new", documents) == ["new.pdf"]


@pytest.mark.parametrize(
    "last_answer",
    [
        "The garden is described in garden.md [1].",
        "Which documents do you mean?\n\n1. `garden.md`\n2. `buoy-report.md`",  # for a comparison
        "",
    ],
)
def test_nothing_is_an_answer_when_that_was_not_asked(last_answer: str):
    assert meant_by("garden", last_answer, THREE) is None


def test_a_long_answer_takes_no_time():
    """Every beginning and end of it can be the name, so there is a longest one."""
    documents = ready(*[f"The report about the harbour and its buoys {n}.pdf" for n in range(200)])
    started = time.perf_counter()
    for word in ("the ", "I mean ", "garden ", "- ", "2 "):
        assert names(word * (8000 // len(word)), documents) is None
    assert time.perf_counter() - started < 10
