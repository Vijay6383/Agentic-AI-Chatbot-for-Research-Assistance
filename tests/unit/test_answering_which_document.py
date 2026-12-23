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
        "Which documents do you mean?\n\n- `garden.md`\n- `buoy-report.md`",  # for a comparison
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
