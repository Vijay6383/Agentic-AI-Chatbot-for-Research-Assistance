"""What a person says after "Which document do you mean?"."""

import time
from itertools import combinations, product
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


PAPERS_01 = ("Paper 03 - Lee.pdf", "Paper 02 - Smith.pdf", "Paper 01 - Jones.pdf")
REPORTS_NO_1 = ("Report No. 3 final.pdf", "Report No. 2 final.pdf", "Report No. 1 final.pdf")
WITHOUT_NUMBERS = ("Budget.pdf", "Garden.pdf", "Handbook.pdf")
ONLY_THE_NUMBER = ("1", "number 1", "no. 1", "#1", "number one", "the first one", "the first")


@pytest.mark.parametrize("in_order", [False, True], ids=["newest first", "the other way round"])
@pytest.mark.parametrize(
    ("shown", "answers", "expected"),
    [
        (PAPERS_01, "paper 1|paper number 1|paper 01|Paper 1, please", "Paper 01 - Jones.pdf"),
        (("Paper 03.pdf", "Paper 02.pdf", "Paper 01.pdf"), "paper 3", "Paper 03.pdf"),
        (
            REPORTS_NO_1,
            "report number 1|report 1|report #1|report number one|report no. 1",
            "Report No. 1 final.pdf",
        ),
        (("Notes.pdf", "Paper (1).pdf"), "paper 1|paper no. 1", "Paper (1).pdf"),
        (("Paper 3 - Ito.pdf", "Paper Two - Lee.pdf"), "paper 2|paper two", "Paper Two - Lee.pdf"),
        (("2nd report.pdf", "1st report.pdf"), "the 1st report", "1st report.pdf"),
    ],
)
def test_a_number_can_be_written_in_another_way_than_in_the_name(
    shown: tuple[str, ...], answers: str, expected: str, in_order: bool
):
    documents = ready(*(reversed(shown) if in_order else shown))
    said = answers.split("|")
    assert {a: names(a, documents) for a in said} == {a: [expected] for a in said}
    for answer in ONLY_THE_NUMBER:
        assert names(answer, documents) == [documents[0].filename]


@pytest.mark.parametrize(
    ("shown", "answer"),
    [
        ("03_paper_lee.pdf|02_paper_smith.pdf|01_paper_jones.pdf", "paper 1"),
        ("03_paper_lee.pdf|02_paper_smith.pdf|01_paper_jones.pdf", "paper 01"),
        ("Paper v3.pdf|Paper v2.pdf|Paper v1.pdf", "paper 1"),
        ("Paper Three.pdf|Paper Two.pdf|Paper One.pdf", "paper 1"),
        ("Paper III.pdf|Paper II.pdf|Paper I.pdf", "paper 1"),
        ("Paper 3.pdf|Paper 2.pdf|Paper 1.pdf", "the first paper"),
        ("3.pdf|2.pdf|1.pdf", "1"),  # a whole name, and a place in the list
        ("03.pdf|02.pdf|01.pdf", "document 1"),
    ],
)
def test_a_number_that_can_be_a_place_or_belong_to_a_name_is_asked_about(shown: str, answer: str):
    """The one with the number in its name comes first then, so the same answer means it."""
    third, second, first = shown.split("|")
    assert names(answer, ready(third, second, first)) == [first, third]
    assert names(answer, ready(first, third)) == [first]
    assert names(answer, ready(first, second, third)) == [first]


def test_digits_of_other_scripts():
    """Some of them, as the Ethiopic one here, are no digits for Python's ``int``."""
    documents = ready("Paper \u1369.pdf", "Paper \u0661.pdf", "Garden.pdf")
    assert names("1", documents) == ["Paper \u1369.pdf"]
    assert names("paper \u1369", documents) == ["Paper \u1369.pdf"]
    assert names("paper 1", documents) == ["Paper \u0661.pdf", "Paper \u1369.pdf"]


def test_a_number_with_a_word_for_a_document_is_a_place_when_no_name_has_it():
    for place, name in enumerate(WITHOUT_NUMBERS, start=1):
        for word in ("document", "file", "paper", "the report number"):
            assert names(f"{word} {place}", ready(*WITHOUT_NUMBERS)) == [name]
    assert names("the second document", ready(*WITHOUT_NUMBERS)) == ["Garden.pdf"]
    for answer in ONLY_THE_NUMBER:
        assert names(answer, ready(*WITHOUT_NUMBERS)) == ["Budget.pdf"]


def test_the_ending_of_a_name_is_no_word_for_a_document_in_it():
    documents = ready("Budget.pdf", "Garden.pdf", "Chapter 2.pdf")
    for answer in ("the 2nd pdf", "the second pdf", "pdf 2"):
        assert names(answer, documents) == ["Chapter 2.pdf", "Garden.pdf"]
    assert names("the chapter 2 pdf", documents) == ["Chapter 2.pdf"]


def test_a_name_that_is_only_a_number_can_be_meant_too():
    documents = ready("garden.md", "3.pdf", "Paper 3 - Lee.pdf")
    assert names("paper 3", documents) == ["Paper 3 - Lee.pdf", "3.pdf"]
    assert names("3.pdf", documents) == names("the file 3.pdf", documents) == ["3.pdf"]


def test_only_a_name_that_can_be_meant_makes_a_place_unclear():
    """Not one that was left out of the list when the person was asked again. But a long list does
    not show all."""
    now = ready("Birds 2021.pdf", "Birds 2022.pdf", "1_chapter.pdf")
    assert names("document 1", now[:2], now) == ["Birds 2021.pdf"]
    papers = ready(*(f"{number}_paper.pdf" for number in range(14, 0, -1)))
    assert names("paper 1", papers) == ["1_paper.pdf", "14_paper.pdf"]


WAYS_TO_WRITE_A_NUMBER = [
    *("{word} {n}", "{word} 0{n}", "{word} 00{n}", "{word} No. {n}", "{word} Nr {n}"),
    *("{word} v{n}", "{word} ({n})", "{word}_{n}_", "{word}-{n}", "{n}_{word}", "0{n}_{word}"),
]


@pytest.mark.parametrize(
    ("word", "around"),
    [("Paper", "{}.pdf"), ("paper", "My {} - Lee.docx"), ("Report", "Annual {} final.pdf")],
)
def test_the_program_never_takes_a_document_with_another_number(word: str, around: str):
    """It takes the one that has the number in its name, or the one at this place when no other has
    the number, or it asks again."""
    ways = [around.replace("{}", way) for way in WAYS_TO_WRITE_A_NUMBER]
    with_a_word = [f"{word} {{}}", f"{word} number {{}}", f"{word} no. {{}}", f"{word} #{{}}"]
    with_a_word += [f"the {word} 0{{}}", f"I mean {word} {{}}, please", "document {}", "file 0{}"]
    ordinals = {1: "first", 2: "second", 3: "third"}
    for way, other_way in product(ways, ways):
        numbered = {(way if n % 2 else other_way).format(word=word, n=n): n for n in ordinals}
        for order in (list(numbered), list(numbered)[::-1]):
            documents = ready(*order)
            for n, name in enumerate(order, start=1):
                for answer in ("{}", "number {}", "no. {}", "#{}", f"the {ordinals[n]} one"):
                    assert names(answer.format(n), documents) == [name], (answer, order)
                for answer in (*with_a_word, f"the {ordinals[n]} {word}"):
                    found = names(answer.format(n), documents)
                    assert found and (len(found) > 1 or numbered[found[0]] == n), (answer, order)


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


@pytest.mark.parametrize(
    ("answer", "shown"),
    [
        ("the garden", "The garden party.pdf|garden plan.pdf"),
        ("The garden.", "garden plan.pdf|The garden party.pdf"),
        ("the report", "Notes on the report.pdf|Annual report.pdf"),
        ("my report", "Notes on my report.pdf|Annual report.pdf"),
        ("the garden", "The garden.pdf|garden.md"),
        ("\u201cthe garden\u201d", "The garden party.pdf|garden plan.pdf"),
        ("`the garden`", "The garden.pdf|garden.md"),
    ],
)
def test_an_article_does_not_decide(answer: str, shown: str):
    documents = ready("budget.md", *shown.split("|"))
    assert names(answer, documents) == shown.split("|")


def test_the_whole_name_with_its_article_does():
    documents = ready("The garden party.pdf", "garden plan.pdf", "The garden.pdf", "garden.md")
    for answer in ("The garden party", "the garden party, please", "The garden party.pdf"):
        assert names(answer, documents) == ["The garden party.pdf"]
    assert names("The garden.pdf", documents) == ["The garden.pdf"]
    assert names("the garden plan", documents) == ["garden plan.pdf"]


def test_the_first_and_the_last_are_places_and_no_words_of_a_name():
    documents = ready("garden.md", "The first supper.pdf", "The last supper.pdf", "budget.md")
    assert names("the first", documents) == names("the first one", documents) == ["garden.md"]
    assert names("the last", documents) == names("the last document", documents) == ["budget.md"]
    assert names("the last supper", documents) == ["The last supper.pdf"]


def test_a_name_that_a_long_list_does_not_show_can_be_meant_as_well():
    birds = ready("Birds 2022.pdf", *(f"{letter}.md" for letter in "abcdefghijk"), "Birds 2021.pdf")
    assert names("the birds", birds) == ["Birds 2022.pdf", "Birds 2021.pdf"]
    # In a list that shows all, it was left out before, or is a new one.
    assert names("the birds", birds[:3], birds) == ["Birds 2022.pdf"]


@pytest.mark.parametrize("answer", ["one", "One.", "One, please"])
def test_one_alone_is_a_place(answer: str):
    assert names(answer, THREE) == ["garden.md"]
    assert names(answer, ready("garden.md", "One.pdf")) == ["One.pdf", "garden.md"]


@pytest.mark.parametrize("answer", ["no one", "one document", "one of them", "one more", "a one"])
def test_one_beside_another_word_is_none(answer: str):
    assert names(answer, THREE) is None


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
    ("answer", "filename"),
    [
        ("PostgreSQL", "postgresql-manual-17.pdf"),
        ("the PostgreSQL manual", "postgresql-manual-17.pdf"),
        ("the JavaScript file", "javascript_intro_2024.pdf"),
        ("LibraryHandbook", "library-handbook.pdf"),
    ],
)
def test_capitals_inside_a_word_do_not_hide_a_name(answer: str, filename: str):
    assert names(answer, ready("other.pdf", filename)) == [filename]


@pytest.mark.parametrize(
    "answer", ["the article", "to me", "for the", "my text", "on top", "us", "her"]
)
def test_pieces_of_words_are_not_put_together(answer: str):
    documents = ready(
        "particles.pdf", "customer.pdf", "fort hero.md", "context.md", "Python topics.md"
    )
    assert names(answer, documents) is None


def test_a_word_for_a_document_is_not_the_beginning_of_another_word():
    for answer in ("text", "the text"):
        assert names(answer, ready("The textbook.pdf", "notes.md")) is None
        assert names(answer, ready("textbook.pdf", "A text on birds.md")) == ["A text on birds.md"]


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


def test_one_of_those_that_can_be_meant_has_gone_since():
    """The one that is left does not have to be the one they mean."""
    shown = ready("Birds 2021.pdf", "Birds 2022.pdf", "garden.md")
    assert names("the birds", shown, shown[1:]) == []
    assert names("2022", shown, shown[1:]) == ["Birds 2022.pdf"]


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
