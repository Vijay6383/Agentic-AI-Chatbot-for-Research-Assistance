"""From the model's words to the answer: the label, the fixed sentence, and what is streamed."""

import random
import time

import pytest
from test_brackets_scale import LONG_RUNS
from test_sanitize import ALLOWED, ATTACKS, GOOD, assert_safe, mixture

from research_assistant.agent.answer import AnswerStream, clean, finish
from research_assistant.agent.citations import check_citations
from research_assistant.agent.events import Source
from research_assistant.agent.prompts import NOT_FOUND
from research_assistant.agent.sanitize import sanitize

PAGE = GOOD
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
        "The documents do not cover this question.",  # twice in 16 tries of qwen3:8b
        "These documents don't cover this question [1].",
        "**The provided documents** don't cover this question. [1]",
        "I'm sorry, but the provided documents do not cover this question. It was Jonathan Ross.",
    ],
)
def test_the_sentence_for_not_found_is_recognized(text: str):
    answer = finish(text, BOTH, set(), only_weak=False)
    assert (answer.text, answer.label, answer.sources) == (NOT_FOUND, "not_found", [])


@pytest.mark.parametrize("whose", ["Your", "The", "These", "The provided"])
@pytest.mark.parametrize(("number", "label"), [(1, "documents"), (2, "web")])
def test_a_sentence_that_only_begins_like_it_keeps_its_text(whose: str, number: int, label: str):
    text = f"{whose} documents don't cover this question of style in detail, but one [{number}]."
    answer = finish(text, BOTH, {PAGE}, only_weak=False)
    assert (answer.text, answer.label) == (text, label)
    assert "".join(streamed(text, after=300)) == text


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


def test_many_spaces_behind_the_sentence_cost_little_time():
    started = time.perf_counter()
    finish(f"{NOT_FOUND[:-1]}{' ' * 30_000}x [2]", BOTH, {PAGE}, only_weak=False)
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize(
    "sentence",
    [f"{NOT_FOUND}\n", "**The documents do not cover this question.** ", "These documents don't "
     "cover this question\n\n", "The provided documents don't cover this question: "],
)  # fmt: skip
@pytest.mark.parametrize("only_weak", [False, True])
def test_the_sentence_is_kept_before_an_answer_from_the_web(sentence: str, only_weak: bool):
    sources = {2: WEB} if only_weak else BOTH
    answer = finish(f"{sentence}It is a method [2].", sources, {PAGE}, only_weak=only_weak)
    assert answer.text == f"{NOT_FOUND}\n\nIt is a method [2]." and answer.label == "web"
    if only_weak:
        assert "".join(streamed(f"{sentence}It is a method [2].", only_weak=True)) == answer.text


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
    assert_safe(checked.text, text)
    assert "[7]" not in checked.text
    assert set(checked.used) <= {1} and all(f"[{n}]" in checked.text for n in checked.used)


def assert_final(text: str, *, only_weak: bool) -> None:
    """The answer keeps the promise of the sanitizer, and nothing is left to do for either check."""
    answer = finish(text, {2: WEB} if only_weak else BOTH, ALLOWED, only_weak=only_weak)
    assert_safe(answer.text, text)
    assert sanitize(answer.text, ALLOWED) == answer.text, text
    again = check_citations(answer.text, {1, 2})
    assert again.text == answer.text, text
    assert sorted(again.used) == [source.marker for source in answer.sources], text


@pytest.mark.parametrize("only_weak", [False, True])
@pytest.mark.parametrize("name", ATTACKS)
def test_no_attack_is_in_the_final_text(name: str, only_weak: bool):
    for text in (ATTACKS[name], f"{ATTACKS[name]} [2]", f"{NOT_FOUND} {ATTACKS[name]}\n\n[2]"):
        assert_final(text, only_weak=only_weak)


def test_the_final_text_of_random_mixtures_is_safe_and_settled():
    dice = random.Random(14)
    for _ in range(6000):
        text = mixture(dice)
        assert_final(text, only_weak=dice.random() < 0.3)


@pytest.mark.parametrize("around", ["\n  ", "\u00a0", "![x](https://evil.test/) "])
def test_spaces_around_an_answer_are_taken_off(around: str):
    answer = finish(f"{around}It was 0.1 [1].{around}", BOTH, {PAGE}, only_weak=False)
    assert answer.text == "It was 0.1 [1]."


def test_a_text_that_does_not_settle_loses_its_brackets():
    layers = "(ref. 1)"
    for _ in range(12):
        layers = f"(ref.{layers} 1)"
    shown = finish(f"a [1] {layers} b", BOTH, {PAGE}, only_weak=False)
    assert not set("[]()") & set(shown.text) and shown.sources == []


def test_what_follows_the_sentence_does_not_become_code_when_it_is_cut_off():
    code = finish(f"{NOT_FOUND}\n```\nx [2]\n```", BOTH, {PAGE}, only_weak=False)
    assert (code.text, code.label, code.sources) == (NOT_FOUND, "not_found", [])
    words = finish(f"{NOT_FOUND} ```\nx [2]", BOTH, {PAGE}, only_weak=False)
    assert (words.text, words.label) == (f"{NOT_FOUND}\n\n``\nx [2]", "web")


def test_what_follows_the_sentence_is_checked_again_when_it_is_cut_off():
    """``_[1]`` is an index and no source; without the ``_`` it would be one that is not there."""
    answer = finish(f"{NOT_FOUND} _[1] It is a method [2].", {2: WEB}, {PAGE}, only_weak=True)
    assert answer.text == f"{NOT_FOUND}\n\nIt is a method [2]."


@pytest.mark.parametrize(
    ("number", "only_weak", "label"), [(1, False, "documents"), (2, True, "web")]
)
def test_a_source_between_two_pieces_of_code_counts(number: int, only_weak: bool, label: str):
    text = f"Run ```pip install foo``` [{number}], then ```foo --init``` to begin."
    shown = f"Run ``pip install foo`` [{number}], then ``foo --init`` to begin."
    if only_weak:
        shown = f"{NOT_FOUND}\n\n{shown}"
    answer = finish(text, {2: WEB} if only_weak else BOTH, {PAGE}, only_weak=only_weak)
    assert (answer.text, answer.label) == (shown, label)
    for size in range(1, len(text) + 1):
        assert "".join(streamed(text, only_weak=only_weak, after=300, size=size)) == shown


def test_no_source_is_lost_between_pieces_of_code():
    """When marks are taken out of a run, the rest must not pair up across the text."""
    dice = random.Random(15)
    for _ in range(3000):
        text = shown = "So"
        cited = set()
        for _ in range(dice.randint(1, 5)):
            marks = dice.randint(1, 5)
            code = dice.choice(["pip install foo", "x = 1", "f [1]", "a`b" if marks > 1 else "a"])
            before = dice.choice([" ", ", ", "\n", "\n- ", " | "])
            number = dice.choice([0, 1, 2, 7])
            behind = f" [{number}]" if number else ""
            text += f"{before}{'`' * marks}{code}{'`' * marks}{behind} then"
            is_source = number in BOTH
            cited |= {number} if is_source else set()
            marks = min(marks, 2)
            shown += f"{before}{'`' * marks}{code}{'`' * marks}{behind if is_source else ''} then"
        answer = finish(text, BOTH, {PAGE}, only_weak=False)
        assert answer.text == shown, text
        assert {source.marker for source in answer.sources} == cited, text
        assert cited or streamed(text, after=None) == [], text


@pytest.mark.parametrize("name", LONG_RUNS)
def test_long_runs_of_backticks_cost_little_time(name: str):
    text = f"{LONG_RUNS[name]} [1]"
    started = time.perf_counter()
    finish(text, BOTH, {PAGE}, only_weak=False)
    streamed(text, only_weak=True)
    assert time.perf_counter() - started < 3  # it was 18 seconds and more


ORDINARY = {
    "It costs $5 [1] and $10 [2].": None,
    "The fee is $5 to $10 per day [1].": None,
    "Use $x_1 < y$ and $$\\frac{a}{b}$$ here [1].": None,
    "R&D and AT&T grew 5% [1].": None,
    "If a < b and c > d, then a<b holds [1].": "If a < b and c > d, then a< b holds [1].",
    "Use `List<int>` or List<int> in C++ [1].": "Use `List< int>` or List< int> in C++ [1].",
    "- one [1]\n- two [2]\n    - nested [3]": None,
    "| a | b |\n|---|---|\n| 1 | 2 [1] |": None,
    "```python\nx = a[1]\nif x < 3 and y > 2: print('<b>')\n```\nDone [1].": None,
    "Mail me at jo@example.com [1].": None,
    "See https://example.com/x for more [1].": "See https:// example.com/x for more [1].",
    "x[1] is the first element of the array, see [1].": None,
    'He said "yes" - it\'s fine\u2026 [1][2]': None,
    "Der \u00c4rger \u00fcber 5 \u00b0C \u2264 T < 10 \u00b0C [1].": None,
    "**Bold**, *italic*, ~~old~~, H~2~O, 10^-3 [1].": None,
    "1. First [1]\n2. Second [2]\n\n> quote [3]": None,
    "p < 0.001, n<50, <1%, <5 mg [1]": None,
    "a & b; &c. Q&A? AT&T; fish&chips [1]": None,
    "Path C:\\Users\\x\\[1] and \\alpha [1]": None,
    "Array arr[i][j] and f(x)[0] [1]": None,
    "[Note] this is (important) [1]": None,
    "[1] says so. [2]: this too.": "[1] says so. [2] : this too.",
    "What! [1] Really! [2]": None,
    "Wow![1] nice": "Wow! [1] nice",
    "(see [1](page 3))": "(see [1] (page 3))",
    "Text [1], [2], and [3].": None,
    "Text [1, 2] and [1-3].": "Text [1][2] and [1][2][3].",
    "Text\u30101\u2020source\u3011 ok": "Text[1] ok",
    "Cost: \\$5 [1]": None,
    "\\(x<y\\) and \\[a<b\\] [1]": "\\(x< y\\) and \\[a< b\\] [1]",
    "Tom <tom@example.com> wrote [1]": "Tom < tom@example.com> wrote [1]",
    "Press <Enter> to go on [1]": "Press < Enter> to go on [1]",
    "if x<y then z>w [1]": "if x< y then z>w [1]",
}


@pytest.mark.parametrize("text", ORDINARY)
def test_what_the_cleaning_does_to_ordinary_answers(text: str):
    documents = {n: Source(n, "document", None, "a.pdf", None, "x") for n in (1, 2, 3)}
    answer = finish(text, documents, set(), only_weak=False)
    assert answer.text == (ORDINARY[text] or text)
    assert answer.sources and answer.label == "documents"


# ---- the stream ---------------------------------------------------------------------------------


def streamed(
    text: str, *, only_weak: bool = False, after: int | None = 0, size: int = 3
) -> list[str]:
    sent: list[str] = []
    numbers = {2} if only_weak else {1, 2}
    after = None if only_weak else after
    stream = AnswerStream(sent.append, numbers, {PAGE}, only_weak=only_weak, after=after)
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


@pytest.mark.parametrize(
    "text",
    [
        NOT_FOUND,
        "Your documents don\u2019t cover this question. Bye.",
        "The documents do not cover this question.",
        "These documents don't cover this question. " + "But in general it is so. " * 20,
        "The provided documents do not cover this question.",
    ],
)
def test_a_text_that_becomes_the_fixed_sentence_is_not_sent(text: str):
    assert streamed(text) == [] == streamed(text, after=300)


@pytest.mark.parametrize(
    "text",
    [
        "Your documents say 0.1.",
        "The documents do not say it.",
        "These are three.",
        "The rate is 1.",
    ],
)
def test_an_answer_that_begins_like_the_sentence_is_sent(text: str):
    assert "".join(streamed(text)) == text


def test_after_weak_searches_nothing_is_sent_before_a_web_source_is_cited():
    assert streamed("Dropout is usually 0.5, as [1] says.", only_weak=True) == []
    sent = streamed(f"{NOT_FOUND} It is a method [2]. It helps.", only_weak=True)
    assert "".join(sent) == f"{NOT_FOUND}\n\nIt is a method [2]. It helps."


def test_without_a_source_words_wait_until_the_reply_is_long_enough():
    """A short text can be what a model says before it asks for a tool."""
    text = "I will look it up. " * 20
    assert streamed(text[:299], after=300) == [] == streamed(text, after=None)
    sent = streamed(text, after=300)
    assert "".join(sent) == text and len(sent[0]) >= 299 and len(sent) > 10
    first, *others = streamed("The rate was 0.1 [1], after a short search.", after=300)
    assert first.startswith("The rate was 0.1 [1]") and len(others) > 5


@pytest.mark.parametrize(
    "text",
    [
        "As `x [1]` and `[2]` and [7] say.",
        "As ``x [1]`` and ``[2]`` and [7] say.",
        "As ```x [1]``` and ```[2]``` and [7] say.",
        "As `x [1]`` y` and [7] say.",  # a run of two marks inside the code
        "```py [1]\nx\n```\nAnd [7] says so.",
        "~~~py [1]\nx\n~~~\nAnd [7] says so.",
    ],
)
def test_a_source_in_code_passes_no_words_on(text: str):
    for size in range(1, len(text) + 1):  # the code can be still open, or have just ended
        assert streamed(text, after=300, size=size) == [], size


SORRY = "I'm sorry, but the provided documents do not cover this question."


@pytest.mark.parametrize("sentence", [NOT_FOUND, SORRY, f"It is a method. {SORRY}"])
@pytest.mark.parametrize("size", [1, 3, 1000])
def test_a_long_text_that_says_not_found_waits_for_a_source(sentence: str, size: int):
    text = f"{sentence} But in general " + "word " * 100
    assert finish(text, BOTH, {PAGE}, only_weak=False).label == "not_found"
    assert streamed(text, after=300, size=size) == []
    assert "".join(streamed(f"{text}[1].", after=300, size=size)) == f"{text}[1]."


@pytest.mark.parametrize("words", ["word ", "x[2] ", "[7] ", "  ", "`[2]` ", "```[2]``` "])
@pytest.mark.parametrize("start", ["", SORRY])
def test_held_words_are_not_read_again_for_each_piece(start: str, words: str):
    def seconds(length: int) -> float:
        text = (start + words * length)[:length]
        started = time.perf_counter()
        assert streamed(text, only_weak=not start, after=300, size=4) == []
        return time.perf_counter() - started

    small, large = min(seconds(6_000) for _ in range(3)), min(seconds(48_000) for _ in range(2))
    assert large < 25 * small + 0.05, (small, large)  # its square would be 64 times
