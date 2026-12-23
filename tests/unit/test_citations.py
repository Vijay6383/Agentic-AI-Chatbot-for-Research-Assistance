import pytest

from research_assistant.agent.citations import CheckedAnswer, check_citations


def test_invalid_markers_are_removed():
    assert check_citations("Rate is 0.1 [1]. Also [7].", {1, 2}) == CheckedAnswer(
        "Rate is 0.1 [1]. Also.", [1]
    )


def test_grouped_markers_are_split_and_checked():
    assert check_citations("Yes [1, 9].", {1}).text == "Yes [1]."


def test_grouped_valid_markers_become_separate_markers():
    checked = check_citations("Both agree [1, 2].", {1, 2})
    assert checked == CheckedAnswer("Both agree [1][2].", [1, 2])


def test_used_lists_each_source_once_in_order_of_first_use():
    assert check_citations("B [2]. A [1]. B again [2].", {1, 2}).used == [2, 1]


def test_fullwidth_forms_become_plain_markers():
    text = "The rate is 0.1【1】 and the batch is 32【2†L5-L9】."
    assert check_citations(text, {1, 2}) == CheckedAnswer(
        "The rate is 0.1[1] and the batch is 32[2].", [1, 2]
    )


def test_invalid_fullwidth_marker_is_removed_too():
    assert check_citations("Yes 【9†source】.", {1}) == CheckedAnswer("Yes.", [])


def test_inline_code_and_code_blocks_are_left_alone():
    text = "Use `xs[7]` here [7].\n```python\nvalue = table[3]  # [1, 9]\n```\nDone [1]."
    checked = check_citations(text, {1})
    assert (
        checked.text == "Use `xs[7]` here.\n```python\nvalue = table[3]  # [1, 9]\n```\nDone [1]."
    )
    assert checked.used == [1]


def test_unclosed_code_block_is_left_alone_to_the_end():
    text = "Fine [1].\n```\nlist[5] [8]"
    assert check_citations(text, {1}).text == text


def test_text_without_markers_is_unchanged():
    assert check_citations("No sources here.", {1}) == CheckedAnswer("No sources here.", [])


def test_a_removed_marker_keeps_the_line_break_before_it():
    assert (
        check_citations("First line.\n[9] Second line.", {1}).text == "First line.\n Second line."
    )


# ---- text that only looks like a citation ----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The value lies in [0, 1].",
        "Pixel values are in [0, 255].",
        "x[1] is the second item and x[0] the first.",
        "my_list[1] holds the count.",
        "Vaswani et al. [2017] say so.",
        "See [7](https://a.example/x) for more.",
        "Use ``a[7] `b` [8]`` here.",
        "A range [1-100] is not a citation.",
        "Backwards [3-1] is not either.",
    ],
)
def test_text_that_is_not_a_citation_is_left_exactly_as_it_is(text: str):
    assert check_citations(text, {1, 2, 3}) == CheckedAnswer(text, [])


def test_the_other_citations_in_a_sentence_still_work_next_to_left_alone_text():
    text = "Vaswani et al. [2017] say so [1], and x[1] is an item."
    assert check_citations(text, {1}) == CheckedAnswer(text, [1])


@pytest.mark.parametrize("dash", ["-", "\u2013"])
def test_ranges_become_separate_markers_keeping_valid_numbers_only(dash: str):
    assert check_citations(f"Rates vary [1{dash}3].", {1, 2, 3}) == CheckedAnswer(
        "Rates vary [1][2][3].", [1, 2, 3]
    )
    assert check_citations(f"Partly [2{dash}4].", {1, 2, 3}) == CheckedAnswer(
        "Partly [2][3].", [2, 3]
    )
    assert check_citations(f"Bogus [7{dash}9].", {1}) == CheckedAnswer("Bogus.", [])


@pytest.mark.parametrize(
    "text", ["It used[1] here.", "A rate of 0.1[1] here.", "Both (see)[1] here."]
)
def test_a_marker_without_a_space_after_a_normal_word_digit_or_bracket_still_counts(text: str):
    assert check_citations(text, {1}).used == [1]


def test_adjacent_markers_all_count():
    assert check_citations("Yes[1][2] and no[9].", {1, 2}) == CheckedAnswer(
        "Yes[1][2] and no.", [1, 2]
    )


def test_code_with_any_number_of_backticks_is_left_alone():
    text = "Run ``x[7]`` and ```y[8]```:\n````\nz [9]\n```\n [8]\n````\nThen [1]."
    assert check_citations(text, {1}) == CheckedAnswer(text, [1])


def test_a_block_of_code_is_what_the_sanitizer_calls_one():
    text = "1. So:\n      ~~~py\n      a [7]\n      ~~~\nThen [1]."
    assert check_citations(text, {1}) == CheckedAnswer(text, [1])
    assert check_citations("So ```\na [7]\nb [1]", {1}) == CheckedAnswer("So ```\na\nb [1]", [1])


# ---- what counts as "an index after a name" ----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The baseline doesn't[1].",
        "The score is the model's[1].",
        "The score is the model\u2019s[1].",
        "It is heated to 25 \u00b0C[1].",
        "A schön[1] example.",
        "Compared with GPT-J[1] here.",
        "See 10.1007/978-3-319-10602-1_48[1] here.",
        "A line ending in C\n[1] Smith, J. Vitamin C",
        "See 10.1007/978-3-319-10602-1_48\n[1] Smith, J.",
    ],
)
def test_a_bracket_after_ordinary_text_is_still_a_citation(text: str):
    assert check_citations(text, {1}) == CheckedAnswer(text, [1])


def test_a_bracket_after_an_index_that_was_left_alone_is_left_alone_too():
    for text in ["x[1][2] holds both.", "my_list[1][2] too.", "x[i][1][2] too."]:
        assert check_citations(text, {1, 2}) == CheckedAnswer(text, [])


def test_a_number_the_program_wrote_for_the_model_is_removed_outside_code():
    code = "\n\n```\nx (ref. 4-6)\n```\n"
    text = f"It was 0.1 (ref. 2) [1], as shown(ref. 1, 3).{code}(ref. 7) `(ref. 8)`"
    assert check_citations(text, {1}).text == f"It was 0.1 [1], as shown.{code} `(ref. 8)`"
    assert check_citations("(ref. x) and (refs. 2) stay", {1}).text == "(ref. x) and (refs. 2) stay"
