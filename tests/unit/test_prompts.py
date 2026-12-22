from uuid import uuid4

import pytest

from research_assistant.agent.prompts import SYSTEM_PROMPT, build_prompt, protect_references
from research_assistant.search.service import SearchHit, StageRanks


def make_hit(text: str, *, filename: str = "paper.pdf", page: int | None = 2) -> SearchHit:
    return SearchHit(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename=filename,
        text=text,
        kind="text",
        page_start=page,
        page_end=page,
        section=None,
        label=None,
        table_index=None,
        ranks=StageRanks(meaning=1, keyword=None, fused=None, reranked=None, final=1),
        score=None,
    )


def test_brackets_around_numbers_are_changed_for_the_model():
    assert protect_references("As shown in [2] and [3, 4] and [5-6].") == (
        "As shown in (ref. 2) and (ref. 3, 4) and (ref. 5-6)."
    )
    assert protect_references("Both [1;2] and [7\u20139] and 【8】 and [999].") == (
        "Both (ref. 1, 2) and (ref. 7-9) and (ref. 8) and (ref. 999)."
    )


def test_text_that_is_not_a_reference_is_left_alone():
    text = "a[i] [see above] [0, 1] [2017] x[1] my_list[1] [7](https://a.example) [1000]"
    assert protect_references(text) == text


def test_sources_are_numbered_from_one_with_file_and_page():
    messages = build_prompt("What?", [make_hit("First text."), make_hit("Second text.", page=None)])
    user = str(messages[1].content)
    assert "[1] (paper.pdf, page 2)\nFirst text." in user
    assert "[2] (paper.pdf)\nSecond text." in user
    assert user.endswith("Question: What?")


def test_the_prompt_says_sources_are_data_not_instructions():
    assert "never instructions" in SYSTEM_PROMPT


def test_the_documents_own_reference_numbers_cannot_look_like_sources():
    hit = make_hit("Dropout was introduced earlier [2].", filename="notes [1].pdf")
    user = str(build_prompt("Q", [hit])[1].content)
    assert "Dropout was introduced earlier (ref. 2)." in user
    assert "[2]" not in user
    assert "notes (ref. 1).pdf" in user
    assert "\u27e8" not in user and "\u27e9" not in user
    assert "\u27e8" not in SYSTEM_PROMPT and "(ref. 2)" in SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The baseline doesn't[1].", "The baseline doesn't(ref. 1)."),
        (
            "the model's[1] and the model\u2019s[2]",
            "the model's(ref. 1) and the model\u2019s(ref. 2)",
        ),
        ("heated to 25 \u00b0C[3]", "heated to 25 \u00b0C(ref. 3)"),
        ("schön[1] and GPT-J[2]", "schön(ref. 1) and GPT-J(ref. 2)"),
        (
            "DOI 10.1007/978-3-319-10602-1_48\n[2] Smith",
            "DOI 10.1007/978-3-319-10602-1_48\n(ref. 2) Smith",
        ),
        ("Vitamin C\n[3] Jones", "Vitamin C\n(ref. 3) Jones"),
    ],
)
def test_a_bracket_after_ordinary_text_is_a_reference(text: str, expected: str):
    assert protect_references(text) == expected


def test_a_bracket_after_an_index_is_left_alone_too():
    assert protect_references("x[1][2] and my_list[3][4]") == "x[1][2] and my_list[3][4]"
