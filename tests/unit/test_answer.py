"""From the model's words to the answer: the label, the fixed sentence, and what is streamed."""

import pytest
from test_sanitize import only_allowed

from research_assistant.agent.answer import AnswerStream, clean, finish
from research_assistant.agent.events import Source
from research_assistant.agent.prompts import NOT_FOUND

PAGE = "https://good.example/page"
DOCUMENT = Source(1, "document", None, "paper.pdf", None, "The rate was 0.1.")
WEB = Source(2, "web", None, "A page", PAGE, "Dropout is a method.")
BOTH = {1: DOCUMENT, 2: WEB}


# ---- label --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "label", "markers"),
    [
        ("It was 0.1 [1].", "documents", [1]),
        ("It is a method [2].", "web", [2]),
        ("It is a method [2]. It was 0.1 [1].", "mixed", [1, 2]),
        ("Hello!", "general", []),
        ("It was 0.1 [7].", "general", []),
        ("It was `x [1]`.", "general", []),
    ],
)
def test_the_label_comes_from_the_sources_that_are_cited(text: str, label: str, markers: list[int]):
    answer = finish(text, BOTH, {PAGE}, only_weak=False)
    assert answer.label == label
    assert [source.marker for source in answer.sources] == markers


@pytest.mark.parametrize(
    "text",
    [
        NOT_FOUND,
        "your documents don\u2019t cover this question",
        ' "Your  documents do not cover this question!" ',
        "**Your documents don't cover this question.**",
        "Your documents don't cover this question. [1]",
        "Your documents don't cover this question [1].",
        "Your documents don't cover this question. In general, dropout is 0.5.",
        "I'm sorry. Your documents don't cover this question.",
    ],
)
def test_the_sentence_for_not_found_is_recognized(text: str):
    answer = finish(text, BOTH, set(), only_weak=False)
    assert (answer.text, answer.label, answer.sources) == (NOT_FOUND, "not_found", [])


def test_a_real_answer_is_not_taken_for_the_sentence():
    text = "Your documents cover this question: it was 0.1 [1]."
    assert finish(text, BOTH, set(), only_weak=False).text == text


def test_after_weak_searches_only_a_web_source_counts():
    general = finish("Dropout is usually 0.5.", {}, set(), only_weak=True)
    assert (general.text, general.label) == (NOT_FOUND, "not_found")
    for text in ("It is a method [2].", f"{NOT_FOUND} It is a method [2]."):
        web = finish(text, {2: WEB}, {PAGE}, only_weak=True)
        assert web.text == f"{NOT_FOUND}\n\nIt is a method [2]."
        assert web.label == "web" and web.sources == [WEB]


def test_the_sentence_is_kept_before_an_answer_from_the_web():
    answer = finish(f"{NOT_FOUND}\nIt is a method [2].", BOTH, {PAGE}, only_weak=False)
    assert answer.text == f"{NOT_FOUND}\n\nIt is a method [2]." and answer.label == "web"


# ---- the final text -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "![x](https://evil.test/?q=1) It was 0.1 [1].",
        "It was 0.1 [1]. ![7][x](https://good.example/page)",
        "!<b></b>[7][x](https://good.example/page) [1]",
        "It was 0.1 [<b>1</b>]. See https:[7]//evil.test",
        "ht[7]tps://evil.test [1]",
        "h(ref. 2)ttps://evil.test [1]",
        "!(ref. 2)[x](https://good.example/page) [1]",
    ],
)
def test_what_a_removal_joins_is_checked_again(text: str):
    checked = clean(text, {1}, {PAGE})
    assert only_allowed(checked.text), checked.text
    assert "[7]" not in checked.text
    assert set(checked.used) <= {1} and all(f"[{n}]" in checked.text for n in checked.used)


# ---- the stream ---------------------------------------------------------------------------------


def streamed(
    text: str, *, only_weak: bool = False, follows: bool = False, size: int = 3
) -> list[str]:
    sent: list[str] = []
    numbers = {2} if only_weak else {1, 2}
    stream = AnswerStream(sent.append, numbers, {PAGE}, only_weak=only_weak, follows=follows)
    for position in range(0, len(text), size):
        stream.feed(text[position : position + size])
    stream.close()
    assert all(sent)  # nothing empty
    return sent


def test_an_answer_is_sent_in_pieces():
    sent = streamed("The rate was 0.1 [1], after a short search.")
    assert len(sent) > 5 and "".join(sent) == "The rate was 0.1 [1], after a short search."


@pytest.mark.parametrize("size", [1, 3, 1000])  # 1000: all of it in the words sent first
def test_an_image_is_never_sent(size: int):
    text = "Yes ![x](https://evil.test/?q=1) no"
    assert "".join(streamed(text, size=size)) == "Yes  no"
    after_weak = "".join(streamed(f"It is so [2] {text}", only_weak=True, size=size))
    assert after_weak == f"{NOT_FOUND}\n\nIt is so [2] Yes  no"


@pytest.mark.parametrize("text", [NOT_FOUND, "Your documents don\u2019t cover this question. Bye."])
def test_a_text_that_becomes_the_fixed_sentence_is_not_sent(text: str):
    assert streamed(text) == []


def test_an_answer_that_begins_like_the_sentence_is_sent():
    text = "Your documents say 0.1 [1]."
    assert "".join(streamed(text)) == text


def test_after_weak_searches_nothing_is_sent_before_a_web_source_is_cited():
    assert streamed("Dropout is usually 0.5, as [1] says.", only_weak=True) == []
    sent = streamed(f"{NOT_FOUND} It is a method [2]. It helps.", only_weak=True)
    assert "".join(sent) == f"{NOT_FOUND}\n\nIt is a method [2]. It helps."


def test_words_after_earlier_words_begin_a_new_paragraph():
    assert "".join(streamed("Now I know.", follows=True)) == "\n\nNow I know."
