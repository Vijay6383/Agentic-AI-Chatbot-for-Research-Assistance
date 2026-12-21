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
