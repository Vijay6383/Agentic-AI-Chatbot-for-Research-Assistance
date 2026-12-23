from uuid import uuid4

import pytest

from research_assistant.agent.prompts import STILL_PROCESSING, system_prompt
from research_assistant.agent.which_document import (
    TOO_MANY,
    WHICH_ONE,
    WHICH_ONES,
    Named,
    choose,
    names_to_tell,
    shown_name,
    which_one,
)
from research_assistant.summaries.replies import DOCUMENT_DELETED


def ready(*names: str) -> list[Named]:
    return [Named(uuid4(), name, True) for name in names]


def processed(name: str) -> Named:
    return Named(uuid4(), name, False)


THREE = ready("Birds 2021.pdf", "Birds 2022.PDF", "Handbook.md")


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["Birds 2021.pdf"], ["Birds 2021.pdf"]),
        (["  birds2021.PDF "], ["Birds 2021.pdf"]),  # without regard to case and spaces
        (["birds 2022"], ["Birds 2022.PDF"]),  # nor to the ending
        (["handbook.docx"], ["Handbook.md"]),
        (["2021"], ["Birds 2021.pdf"]),  # contained in exactly one
        (["HAND"], ["Handbook.md"]),
        (["2022", "hand"], ["Birds 2022.PDF", "Handbook.md"]),
        (["2021", "birds 2021", "hand"], ["Birds 2021.pdf", "Handbook.md"]),  # one is named twice
    ],
)
def test_a_name_that_fits_one_document_means_it(names: list[str], expected: list[str]):
    chosen = choose(THREE, names)
    assert not isinstance(chosen, str) and [d.filename for d in chosen] == expected


def test_the_very_name_wins_over_names_that_contain_it():
    documents = ready("notes.txt", "notes.md", "my notes.md")
    for name in ("notes.txt", "notes.md"):
        chosen = choose(documents, [name])
        assert not isinstance(chosen, str) and [d.filename for d in chosen] == [name]
    assert choose(documents, ["notes"]) == f"{WHICH_ONE}\n\n1. `notes.txt`\n2. `notes.md`"


@pytest.mark.parametrize(
    ("said", "filename"),
    [
        ("STRASSE", "straße.md"),
        ("отчёт", "ОТЧЁТ.docx"),
        ("论文", "论文 2024.pdf"),
        (
            "Résumé",
            "Re\u0301sume\u0301.pdf",
        ),  # as a Mac writes it: the accent is a letter of its own
        ("Re\u0301sume\u0301.pdf", "Résumé.pdf"),
        ("paper - final", "paper – final.pdf"),  # nobody types the long dash
        ("library handbook", "library-handbook_2024.pdf"),
        ("Bridge report (final)", "bridge_report-final.pdf"),
    ],
)
def test_letters_of_every_kind_are_recognized(said: str, filename: str):
    documents = ready("other.pdf", filename)
    assert choose(documents, [said]) == documents[1:]


BEGINNING = "Report about the salinity of the northern harbour and its buoys"
assert len(BEGINNING) > 60


@pytest.mark.parametrize(
    "names",
    [
        [f"{BEGINNING} 2021.pdf", f"{BEGINNING} 2022.pdf"],
        [f"{BEGINNING} 2021.pdf", f"My copy of {BEGINNING.lower()} 2021.pdf", "notes.txt"],
        ["paper [1].pdf", "paper [2].pdf", "PAPER [2].pdf"],  # it reads "(ref. 1)"
        [f"{BEGINNING[:57]} [12] a.pdf", "a < b.pdf", "<|x|> [1](y).pdf"],
    ],
)
def test_each_name_that_the_model_is_told_means_one_document(names: list[str]):
    documents = ready(*names)
    prompt = system_prompt("ready", web=False, key="k" * 12, names=names_to_tell(documents))
    listed = prompt.split(f"<source {'k' * 12}>\n")[1].split("\n</source")[0].splitlines()
    assert [choose(documents, [name]) for name in listed] == [[d] for d in documents]


def test_a_long_name_is_told_in_short_when_that_is_enough():
    documents = ready(f"{BEGINNING}.pdf", "notes.txt")
    assert names_to_tell(documents) == [BEGINNING[:60], "notes.txt"]


def test_a_name_that_fits_nothing_means_the_only_document():
    [only] = documents = ready("Handbook.md")
    for names in (["thesis"], [], ["", " "]):
        assert choose(documents, names) == [only]
    # Of two that are named one is not there, so a comparison is not what the person wants.
    assert choose(documents, ["handbook", "thesis"]) == f"{WHICH_ONES}\n\n1. `Handbook.md`"


def test_ten_names_are_listed_and_how_many_more_there_are():
    said = choose(ready(*(f"{n}.pdf" for n in range(14))), [])
    assert isinstance(said, str)
    assert said.splitlines()[2:] == [
        *(f"{place}. `{place - 1}.pdf`" for place in range(1, 11)),
        "",  # without it the line would belong to the tenth name
        "... and 4 more. You can also write the name.",
    ]
    ten = choose(ready(*(f"{n}.pdf" for n in range(10))), [])
    assert isinstance(ten, str) and ten.endswith("\n10. `9.pdf`")


@pytest.mark.parametrize(
    ("part", "filename"),
    [
        ("later", "collateral.pdf"),
        ("fine", "refinement notes.md"),
        ("right", "copyright.pdf"),
        ("book", "handbook.md"),
        ("report 1", "report 10.pdf"),
        ("202", "costs 2021.pdf"),
        ("to me", "customer.pdf"),
        ("for the", "fort hero.md"),
    ],
)
def test_a_part_of_a_name_begins_a_word_and_a_number_is_a_whole_one(part: str, filename: str):
    documents = ready("other.pdf", filename)
    assert choose(documents, [part]) == which_one(documents)


@pytest.mark.parametrize(
    ("part", "filename"),
    [
        ("handbook", "LibraryHandbook.pdf"),
        ("Report", "PDFReport.docx"),
        ("news", "The newspaper archive.pdf"),
        ("2021", "birds2021_final.pdf"),
        ("birds 2021", "MyBirds2021final.pdf"),
        ("论文", "我的论文2024.pdf"),  # it has no spaces between its words
        (
            "\u0438\u0441\u0442\u043e\u0440",
            "\u041c\u043e\u044f\u0418\u0441\u0442\u043e\u0440\u0438\u044f.docx",
        ),
    ],
)
def test_words_of_a_name_are_found_without_spaces_between_them(part: str, filename: str):
    documents = ready("other.pdf", filename)
    assert choose(documents, [part]) == documents[1:]


@pytest.mark.parametrize(
    ("part", "filename"),
    [
        ("PostgreSQL", "postgresql-manual-17.pdf"),
        ("the PostgreSQL manual", "The postgresql_manual.pdf"),
        ("JavaScript", "javascript_intro_2024.pdf"),
        ("ChatGPT", "chatgpt survey 2024.pdf"),
        ("iPhone", "iphone-manual-v2.pdf"),
        ("GitHub", "github-guide.md"),
        ("LaTeX", "LATEX-notes.pdf"),
        ("postgresql", "PostgreSQL manual.pdf"),
        ("LibraryHandbook", "library-handbook.pdf"),
        ("LibraryHandbook", "My LibraryHandbook.pdf"),
        ("library handbook", "LibraryHandbook.pdf"),
        ("handbook", "LibraryHandbook.pdf"),
    ],
)
def test_capitals_inside_a_word_make_words_only_in_the_name_of_a_file(part: str, filename: str):
    documents = ready("other.pdf", filename)
    assert choose(documents, [part]) == documents[1:]


@pytest.mark.parametrize(
    ("part", "filename"),
    [
        ("Paper 1", "Paper 01 - Jones.pdf"),
        ("paper 01", "Paper (1).pdf"),
        ("report number 1", "Report No. 1 final.pdf"),
        ("report number one", "Report No. 1 final.pdf"),
        ("report 1", "Report number one, final.pdf"),
        ("chapter 2", "Chapter Two.pdf"),
        ("report 12", "Report 12.md"),
        ("paper 0", "Paper 00.pdf"),
        ("9" * 5000, "9" * 180 + ".pdf"),  # a number can be of any length
    ],
)
def test_a_number_is_the_same_however_it_is_written(part: str, filename: str):
    documents = ready("paper 11.pdf", "Report 2.1 draft 1.2.pdf", "Paper 2024-01-02.pdf", filename)
    fits = part[:180] == part
    assert choose(documents, [part]) == (documents[3:] if fits else which_one(documents))


def test_an_article_does_not_decide_which_document_a_request_names():
    documents = ready("The garden party.pdf", "garden plan.pdf", "budget.md")
    assert choose(documents, ["the garden"]) == which_one(documents[:2])
    assert choose(documents, ["The garden party"]) == documents[:1]


def test_more_than_three_are_too_many():
    assert choose(THREE, ["a", "b", "c", "d"]) == TOO_MANY
    assert choose(ready("a.pdf", "b.pdf", "c.pdf"), ["a", "b", "c", "a"]) != TOO_MANY


def test_a_whole_name_wins_over_a_part_of_another_also_without_its_dashes():
    documents = ready("library-handbook_old.md", "library-handbook.md")
    for name in ("Library Handbook", "library handbook.md "):
        assert choose(documents, [name]) == documents[1:]


@pytest.mark.parametrize("pair", [("The notes.csv", "notes.csv"), ("The garden", "garden.pdf")])
def test_a_name_that_is_the_same_letter_for_letter_means_no_other(pair: tuple[str, str]):
    """Else the answer "1" to "Which document do you mean?" would lead to the same question."""
    documents = ready(*pair)
    assert [choose(documents, [name]) for name in pair] == [[document] for document in documents]


def test_capitals_in_the_ending_and_spaces_after_it_do_not_matter():
    documents = ready("new-library-handbook.md", "Library-Handbook.MD")
    for name in ("Library Handbook", "library handbook.md  "):
        assert choose(documents, [name]) == documents[1:]


@pytest.mark.parametrize("names", [[], ["thesis"]])
def test_the_only_ready_document_is_not_taken_for_one_that_is_still_processed(names: list[str]):
    """Whoever has just added a document most likely means that one."""
    documents = [processed("new.pdf"), *ready("old.pdf")]
    assert choose(documents, names) == (
        f"{WHICH_ONE}\n\n1. `new.pdf` (still being processed)\n2. `old.pdf`"
    )
    assert choose(documents, ["old"]) == documents[1:]
    assert choose(documents, ["new"]) == STILL_PROCESSING
    assert choose(documents[:1], names) == STILL_PROCESSING


def test_a_name_that_fits_a_ready_document_and_one_still_processed_is_not_clear():
    documents = [processed("Report 2024.pdf"), *ready("Report 2023.pdf", "notes.md")]
    assert choose(documents, ["report"]) == (
        f"{WHICH_ONE}\n\n1. `Report 2024.pdf` (still being processed)\n2. `Report 2023.pdf`"
    )
    assert choose(documents, ["report 2023"]) == documents[1:2]


def test_a_short_name_that_the_model_is_told_does_not_mean_one_still_processed_too():
    [known] = ready(f"{BEGINNING} 2021.pdf")
    documents = [processed(f"{BEGINNING} 2022.pdf"), known]
    assert names_to_tell(documents) == [known.filename]
    assert choose(documents, names_to_tell(documents)) == [known]


def test_documents_that_went_away_meanwhile():
    assert choose([], ["paper"]) == DOCUMENT_DELETED


def test_a_name_is_shown_as_code():
    assert shown_name("a `b`\n**c**.pdf") == "`a 'b' **c**.pdf`"
