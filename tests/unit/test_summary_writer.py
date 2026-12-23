"""One summary of the texts about all parts of a document, up to the longest one, also with a
model that does not do what it is asked."""

import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any

import pytest
from langchain_core.messages import AIMessageChunk, BaseMessage

from research_assistant.agent.evidence import make_counter
from research_assistant.agent.llm import ScriptedLLM
from research_assistant.agent.model_call import Patience
from research_assistant.agent.prompts import SHORTEN
from research_assistant.chunking.structural import chunk_structural
from research_assistant.config import Settings
from research_assistant.parsing.model import Block, ParsedDocument
from research_assistant.summaries.service import PART_TOKENS, split_for_summary
from research_assistant.summaries.statements import Passage, Written
from research_assistant.summaries.writer import Writer, tokens_for_part

LONGEST = Settings.model_json_schema()["properties"]["max_summary_tokens"]["maximum"]
FIRST = (
    "The repair of the northern pier after the storm of 1987 cost 153,000 crowns, and the town "
    "paid a third of it with a loan"
)
SECOND = "The bridge was closed for 212 days, and 1,480 people a day took the ferry"


count = make_counter(lambda text: len(re.findall(r"\w+|[^\w\s]", text)))


def writer(llm: ScriptedLLM) -> Writer:
    patience = Patience(threading.Event(), lambda seconds: None)
    return Writer(llm, "history.pdf", count, patience, lambda: None)


TEXT_OF_PART = re.compile(r"^Part (\d+):\n(.*?)(?=\n\n|\n</source)", re.MULTILINE | re.DOTALL)


def prompts(llm: ScriptedLLM) -> list[str]:
    return [str(messages[-1].content) for messages in llm.calls]


def texts_of_parts(llm: ScriptedLLM) -> dict[int, str]:
    """The text about each part, as the model reads it to sum them up."""
    return {int(n): text for prompt in prompts(llm) for n, text in TEXT_OF_PART.findall(prompt)}


@pytest.mark.parametrize(
    "words", [40, 20, 8], ids=["short sections", "slides", "a heading for each sentence"]
)
def test_every_part_of_the_longest_document_keeps_a_statement_with_its_source(words: int):
    """Many short sections make the most parts, because each source has its marks around it."""
    blocks: list[Block] = []
    for number in range(1, LONGEST // words + 100):
        page = number // 8 + 1
        blocks.append(Block("heading", f"The year {number}", page, level=1))
        blocks.append(Block("paragraph", "Rain fell on boats. " * (words // 4), page))
    chunks, tokens = [], 0
    for chunk in chunk_structural(ParsedDocument("", blocks, None, "docling"), count):
        tokens += chunk.token_count
        if tokens > LONGEST:
            break
        chunks.append(chunk)
    assert tokens > LONGEST

    llm = ScriptedLLM([f"- {FIRST} [1].\n- {SECOND} [2]."])
    writes = writer(llm)
    passages = {
        c.ordinal: Passage(
            str(c.ordinal), c.kind, c.display_text, c.page_start, None, c.section, None
        )
        for c in chunks
    }
    measured = [replace(c, token_count=writes.tokens(passages[c.ordinal])) for c in chunks]
    parts = split_for_summary(measured, PART_TOKENS)
    written = [
        writes.about_part([passages[c.ordinal] for c in part], number, len(parts))
        for number, part in enumerate(parts, start=1)
    ]
    writes.combined(written)
    texts = texts_of_parts(llm)
    assert list(texts) == list(range(1, len(parts) + 1)) and len(parts) > 50
    for text in texts.values():
        assert re.match(rf"- {FIRST} \[\d+\]\.", text)


def test_what_is_too_long_about_a_part_is_cut_between_its_statements():
    """A torn number would be a wrong one: of "153,000 crowns", qwen3:8b made "15"."""
    llm = ScriptedLLM(["All of it [1]."])
    passages = [Passage(str(n), "text", "Rain.", n, n, None, None) for n in (1, 2)]
    lines = [f"- {FIRST} [1].", f"- {SECOND} [2]."]
    for parts in (2, 60, 70, 80):
        writer(llm).combined([Written("\n".join(lines), passages)] * parts)
        for text in texts_of_parts(llm).values():
            whole = [re.sub(r" \[\d+\]", "", line) for line in text.split("\n")]
            assert whole in ([f"- {FIRST}."], [f"- {FIRST}.", f"- {SECOND}."])


# ---- a summary covers the whole document, and is a summary ---------------------------------------


class Model(ScriptedLLM):
    """A model whose answer depends on what it reads."""

    reply: Callable[[str], str | AIMessageChunk] | None = None

    def _pieces(self, messages: list[BaseMessage], tools: Any) -> Iterator[AIMessageChunk]:
        self.calls.append(list(messages))
        assert self.reply is not None
        said = self.reply(str(messages[-1].content))
        yield said if isinstance(said, AIMessageChunk) else AIMessageChunk(said)


def model(reply: Callable[[str], str | AIMessageChunk]) -> Model:
    llm = Model()
    llm.reply = reply
    return llm


def cut_off(text: str) -> AIMessageChunk:
    return AIMessageChunk(text, response_metadata={"done_reason": "length"})


def document(parts: int, statements: int = 9) -> list[Written]:
    """What was written about the parts. The passage 3-2 is the source of the second statement
    about the third part."""
    numbers = range(1, statements + 1)
    return [
        Written(
            "\n".join(f"- In {part} the statement {n} was made [{n}]." for n in numbers),
            [Passage(f"{part}-{n}", "text", "Rain.", part, part, None, None) for n in numbers],
        )
        for part in range(1, parts + 1)
    ]


def copied(prompt: str) -> str:
    """Everything between the marks of the sources, without the headings of the parts."""
    text = prompt.split(">\n", 1)[1].split("\n</source", 1)[0]
    return re.sub(r"^Part \d+:\n|\n(?=\n)", "", text, flags=re.MULTILINE)


def check(summary: Written, parts: int) -> list[str]:
    """It has the form of a summary, from the beginning, the middle and the end in this order."""
    lines = [line for line in summary.text.splitlines() if line.strip()]
    statements = [line for line in lines if line.startswith("- ")]
    assert 3 <= len(lines) <= 21 and "cut off" not in summary.text
    assert all(re.search(r"\[\d+\]\.$", line) for line in statements)
    numbers = [int(n) for n in re.findall(r"\[(\d+)\]", summary.text)]
    assert sorted(set(numbers)) == list(range(1, len(summary.cited) + 1))
    pages = [summary.cited[number - 1].page_start or 0 for number in numbers]
    assert pages == sorted(pages)
    assert {3 * (page - 1) // parts for page in pages} == ({0, 1} if parts == 2 else {0, 1, 2})
    return statements


def test_the_beginning_the_middle_and_the_end_are_summed_up_one_by_one():
    def reply(prompt: str) -> str:
        if "in one sentence" in prompt:
            return "- The document is about statements [1]."
        numbers = re.findall(r"\[(\d+)\]", prompt.split("</source")[0])
        return f"- Much was said [{numbers[0]}].\n- And more [{numbers[-1]}]."

    llm = model(reply)
    summary = writer(llm).combined(document(11))
    read = [[int(n) for n, _ in TEXT_OF_PART.findall(prompt)] for prompt in prompts(llm)]
    assert read == [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 11], []]
    assert summary.text == (
        "The document is about statements.\n\n"
        "- Much was said [1].\n- And more [2].\n"
        "- Much was said [3].\n- And more [4].\n"
        "- Much was said [5].\n- And more [6]."
    )
    assert [passage.chunk_id for passage in summary.cited] == "1-1 4-9 5-1 7-9 8-1 11-9".split()
    check(summary, 11)


@pytest.mark.parametrize("parts", [2, 3, 4, 11, 26, 81])
def test_a_model_that_copies_everything(parts: int):
    """It is asked once more, with less to copy."""
    llm = model(copied)
    summary = writer(llm).combined(document(parts))
    check(summary, parts)
    read = [len(re.findall(r"^- In", prompt, re.MULTILINE)) for prompt in prompts(llm)[:-1]]
    thirds = min(parts, 3)
    assert len(read) <= 2 * thirds and all(more <= 20 // thirds for more in read[1::2])


@pytest.mark.parametrize("parts", [2, 3, 4, 11, 26, 81])
@pytest.mark.parametrize(
    "reply",
    [
        lambda prompt: cut_off(copied(prompt)),
        lambda prompt: "\n".join(
            f"{line[:-1]}, said {time}."
            for time in range(5)
            for line in copied(prompt).splitlines()
        ),
        lambda prompt: copied(prompt).replace("\n", " ") * 5,
        lambda prompt: re.sub(r" \[\d+\]", "", copied(prompt)),
        lambda prompt: " ",
    ],
    ids=["cut off", "many lines", "one long line", "no sources", "empty"],
)
def test_a_model_that_does_it_again_the_second_time(
    parts: int, reply: Callable[[str], str | AIMessageChunk]
):
    """Then the program puts the summary together: the first statements about the parts."""
    llm = model(reply)
    statements = check(writer(llm).combined(document(parts)), parts)
    assert len(statements) == len(set(statements)) == (14 if parts == 2 else 15)
    assert all(re.fullmatch(r"- In \d+ the statement \d was made \[\d+\]\.", s) for s in statements)
    of = [int(re.findall(r"\d+", statement)[0]) for statement in statements]
    assert (of[0], of[-1]) == (1, parts) and len(set(of)) == min(parts, 15)
    assert len(llm.calls) <= 7


def test_a_statement_is_found_in_running_text_too():
    text = "It rained [1]. The harbour, built in 1912, was closed [2]. Nobody came [3]."
    passages = document(1, 3)[0].cited
    summary = writer(model(lambda prompt: " ")).combined([Written(text, passages)] * 6)
    assert summary.text.splitlines()[:4] == [
        "- It rained [1].",
        "- The harbour, built in 1912, was closed [2].",
        "- Nobody came [3].",
        "- It rained [4].",
    ]


@pytest.mark.parametrize("passages", [1, 2, 9])
@pytest.mark.parametrize("cut", [False, True])
def test_a_document_of_one_part_that_is_copied(passages: int, cut: bool):
    """It is read once more, the beginning, the middle and the end each on its own."""

    def reply(prompt: str) -> str | AIMessageChunk:
        if prompt == SHORTEN:
            return "- This is only the beginning [1]." if cut else "- It rained [1].\n" * 40
        numbers = re.findall(r"^\[(\d+)\] <source", prompt, re.MULTILINE)
        if not numbers:
            return copied(prompt)
        text = "\n".join(
            f"- The rain of {number} was heavy [{number}]." for number in numbers for _ in range(30)
        )
        return cut_off(text) if cut else text

    sources = [Passage(f"{n}", "text", "Rain.", n, n, None, None) for n in range(1, passages + 1)]
    summary = writer(model(reply)).whole(sources)
    if passages == 9:
        check(summary, 9)
    lines = summary.text.splitlines()
    assert len(lines) <= 21 and "cut off" not in summary.text and summary.cited


def test_a_document_of_one_part_that_is_summed_up_at_once():
    text = "It is about rain [1].\n\n- It was heavy [2]."
    llm = model(lambda prompt: text)
    summary = writer(llm).whole(document(1, 3)[0].cited)
    assert summary.text == text and len(llm.calls) == 1


@pytest.mark.parametrize("parts", [1, 2, 11, 81])
def test_a_model_that_never_writes_a_number(parts: int):
    """A text without a source is better than none, also when it is put together."""
    texts = [
        Written("\n".join(f"- In {part} it rained {n} times." for n in range(1, 30)), [])
        for part in range(1, parts + 1)
    ]
    llm = model(lambda prompt: re.sub(r" \[\d+\]", "", copied(prompt)))
    lines = writer(llm).combined(texts).text.splitlines()
    assert 4 <= len(lines) <= 21
    assert "In 1 " in lines[0] and f"In {parts} " in lines[-1]


@pytest.mark.parametrize("parts", [1, 2, 11, 81])
@pytest.mark.parametrize("reply", [copied, lambda prompt: " "], ids=["copied", "empty"])
def test_a_model_that_writes_endless_lines(parts: int, reply: Callable[[str], str]):
    """They are shortened between two words, and keep the numbers of their sources."""
    endless = "- " + "It rained on 153,000 boats and " * 60 + "nobody came [1]."
    passages = document(1)[0].cited
    texts = [Written("\n".join([endless] * 5), passages) for _ in range(parts)]
    llm = model(reply)
    summary = writer(llm).combined(texts)
    lines = summary.text.splitlines()
    assert min(parts, 3) <= len(lines) <= 15 and count(summary.text) <= 1600
    whole = (
        r"- (It rained on 153,000 boats and )*(It( rained( on( 153,000( boats)?)?)?)?)? ?… \[\d+\]"
    )
    assert all(re.fullmatch(whole, line) for line in lines)
    for text in texts_of_parts(llm).values():
        assert all(re.fullmatch(whole, line) for line in text.splitlines())


def test_a_statement_without_a_source_is_left_out_when_others_have_one():
    [part] = document(1, 3)
    text = f"Here is what matters:\n{part.text}\nThis is all."
    summary = writer(model(lambda prompt: " ")).combined([replace(part, text=text)] * 6)
    lines = summary.text.splitlines()
    assert len(lines) == 15 and all(line.startswith("- In 1 the statement") for line in lines)


def test_no_source_gets_a_number_that_is_too_high():
    """Each third has numbers of its own, and a person reads them as one text."""

    def reply(prompt: str) -> str:
        numbers = re.findall(r"\[\d+\]", prompt.split("</source")[0])
        return "- It rained " + "".join(numbers[:40]) + "."

    summary = writer(model(reply)).combined(document(18, 16))
    numbers = [int(n) for n in re.findall(r"\[(\d+)\]", summary.text)]
    assert numbers == list(range(1, 100)) and len(summary.cited) == 99


def test_more_parts_than_there_should_be_still_fit_in_the_window():
    llm = model(copied)
    check(writer(llm).combined(document(400)), 400)
    assert max(map(count, prompts(llm))) < 5000


def test_a_document_of_one_part_that_is_summed_up_in_too_many_lines():
    """The model has its own text before it then, and only has to choose."""
    long = "It is about rain [1].\n\n" + "\n".join(f"- Rain {n} was heavy [2]." for n in range(25))
    short = "It is about rain [1].\n\n- It was heavy [2]."
    llm = model(lambda prompt: short if prompt == SHORTEN else long)
    summary = writer(llm).whole(document(1, 3)[0].cited)
    assert summary.text == short and len(llm.calls) == 2
    assert [str(message.content) for message in llm.calls[1][2:]] == [long, SHORTEN]


@pytest.mark.parametrize("second", ["", "It is about rain."])
def test_a_shorter_text_without_a_source_is_not_taken(second: str):
    lines = "\n".join(f"- Rain {n} was heavy [2]." for n in range(25))
    llm = model(lambda prompt: second if prompt == SHORTEN else lines)
    summary = writer(llm).whole(document(1, 9)[0].cited)
    assert summary.cited and "It is about" not in summary.text


def test_statements_without_a_space_between_them():
    """As in Chinese."""
    text = "昨天下雨了[1]。港口在1912年建成[2]。没有人来[3]。"
    summary = writer(model(lambda prompt: " ")).combined([Written(text, document(1, 3)[0].cited)])
    assert summary.text.splitlines() == [
        "- 昨天下雨了[1]。",
        "- 港口在1912年建成[2]。",
        "- 没有人来[3]。",
    ]


@pytest.mark.parametrize(
    "said",
    [
        "It is about rain, " * 60,
        "",
        "In 1 the statement 1 was made.",
        cut_off("The document is about the"),
        cut_off("The document is about rain. It says"),
        "Here is the sentence:\n\nThe document is about rain.",
        "**Here is the sentence:**",
        "Sure!\nThe document is about rain.",
        "# Summary\n\nThe document is about rain.",
        "The document is about rain.\nIt says how much there was.",
        "```\nThe document is about rain.\n```",
        "```The document is about rain.",
        "\u8fd9\u662f\u4e00\u53e5\u8bdd\uff1a",  # a colon as in Chinese
    ],
    ids=lambda said: repr(said if isinstance(said, str) else f"{said.text}, cut off")[:40],
)
def test_a_first_sentence_that_is_none_is_left_out(said: str | AIMessageChunk):
    llm = model(lambda prompt: said if "in one sentence" in prompt else copied(prompt))
    summary = writer(llm).combined(document(11))
    assert summary.text.startswith("- In 1 the statement 1 was made [1].")
    check(summary, 11)


# ---- what the model wrote stays as it is ---------------------------------------------------------

IN_FORM = "- It rained [1].\n- It snowed [2]."
# Replies that a model can give for a third, but not in the form that was asked for: there is a line
# without the number of a source, or one that says nothing.
OTHER_FORMS = [
    "Here is what matters most in this part:\n\n- It rained [1].\n- It snowed [2].",
    "The town did not agree to:\n- build a harbour [1]\n- buy a ship [2]",
    "- The harbour was built in 1912.\n- It cost 153,000 crowns.\nSources: [1][2]",
    "- The harbour was built in 1912.\nSource: [1]\n- It cost 153,000 crowns.\nSource: [2]",
    "**The harbour [1][2]**\n- It was built in 1912.\n- It cost 153,000 crowns.",
    "# The harbour\n- It was built in 1912 [1].\n- It cost 153,000 crowns [2].",
    "- The repair of the pier after the\n  storm of 1987 [1].\n- It cost 153,000 crowns [2].",
    "- It rained [1].\n- It snowed [2].\n- Nobody came.",
    "- It rained.\n- It snowed.\n[1][2]",
    "- It rained [1].\n- It snowed [2].\n[1][2]",
    "Costs:\n- They rose [1].\nPrices:\n- They rose [2].",
]


def words_of(text: str) -> str:
    """Without the numbers of the sources, and without the empty lines."""
    lines = re.sub(r" ?\[\d+\]", "", text).splitlines()
    return "\n".join(line for line in lines if line.strip())


@pytest.mark.parametrize("in_code", [False, True], ids=["", "in a block of code"])
@pytest.mark.parametrize("written", OTHER_FORMS, ids=lambda written: repr(written)[:40])
def test_a_model_that_never_writes_in_the_form_loses_no_word(written: str, in_code: bool):
    llm = model(lambda prompt: f"```markdown\n{written}\n```" if in_code else written)
    summary = writer(llm).combined(document(6))
    expected = words_of(written)
    assert words_of(summary.text) == "\n".join([expected] * 3)
    assert len(summary.cited) == 6 and len(llm.calls) == 7  # each third is asked for once more
    numbers = [int(number) for number in re.findall(r"\[(\d+)\]", summary.text)]
    assert list(dict.fromkeys(numbers)) == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("written", OTHER_FORMS, ids=lambda written: repr(written)[:40])
def test_a_reply_in_another_form_is_asked_for_again(written: str):
    said = iter([written, IN_FORM] * 3)
    llm = model(lambda prompt: "It is about rain." if "in one sentence" in prompt else next(said))
    summary = writer(llm).combined(document(6))
    assert summary.text == (
        "It is about rain.\n\n- It rained [1].\n- It snowed [2].\n- It rained [3].\n"
        "- It snowed [4].\n- It rained [5].\n- It snowed [6]."
    )
    read = [len(re.findall(r"^- In", prompt, re.MULTILINE)) for prompt in prompts(llm)]
    assert read == [18, 6, 18, 6, 18, 6, 0]


@pytest.mark.parametrize(
    "first",
    [
        cut_off("Rain:\n- It rained [1]."),
        "Rain:\n" + "- It rained [1].\n" * 9,
        "Rain:",
        " ",
        "- [1]",
    ],
    ids=["cut off", "too long", "without a source", "empty", "only a source"],
)
def test_the_second_reply_is_taken_as_it_is_when_the_first_can_not_be(first: str | AIMessageChunk):
    said = iter([first, "Snow:\n- It snowed [2]."] * 3)
    llm = model(lambda prompt: " " if "in one sentence" in prompt else next(said))
    text = writer(llm).combined(document(6)).text
    assert text == "\n".join(f"Snow:\n- It snowed [{number}]." for number in (1, 2, 3))


def test_the_first_of_two_replies_in_another_form_is_taken():
    """It was written with more statements to read."""
    said = iter(["Rain:\n- It rained [1].", "Snow:\n- It snowed [2]."] * 3)
    llm = model(lambda prompt: " " if "in one sentence" in prompt else next(said))
    text = writer(llm).combined(document(6)).text
    assert text == "\n".join(f"Rain:\n- It rained [{number}]." for number in (1, 2, 3))


@pytest.mark.parametrize(
    "written",
    [
        f"```\n{IN_FORM}\n```",
        f"```markdown\n{IN_FORM}\n```",
        f"~~~\n{IN_FORM}\n~~~",
        f"{IN_FORM}\n```",
        f"```{IN_FORM}",
        "- It rained [1].\n```\n- It snowed [2].",
        f"{IN_FORM}\n{IN_FORM}",
        "- It rained [1].\n" * 40 + "* It  rained [2].\n3. it rained [1][2].\n- It snowed [2].",
    ],
    ids=lambda written: repr(written)[-40:],
)
def test_the_marks_of_code_and_double_lines_go(written: str):
    """That is no reason to ask again."""
    llm = model(lambda prompt: written)
    summary = writer(llm).combined(document(6))
    assert words_of(summary.text) == "\n".join(["- It rained.\n- It snowed."] * 3)
    assert len(summary.cited) == 6 and len(llm.calls) == 4


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Prices rose by 1.5 percent", "Prices rose by 15 percent"),
        ("+5 degrees at noon", "-5 degrees at noon"),
        ("- +5 degrees at noon", "- -5 degrees at noon"),
        ("It cost < 5 crowns", "It cost > 5 crowns"),
        ("1912. The harbour burned", "1913. The harbour burned"),
        ("Is it safe?", "It is safe."),
    ],
)
def test_two_statements_that_differ_in_a_sign_are_two(one: str, other: str):
    said = f"{one} [1].\n{other} [2]."
    summary = writer(model(lambda prompt: said)).combined(document(3))
    assert words_of(summary.text) == "\n".join([words_of(said)] * 3)
    # Also in the text about a part, when the model fails.
    [part] = document(1, 2)
    summary = writer(model(lambda prompt: " ")).combined([replace(part, text=said)] * 3)
    bare = [re.sub(r"^- ", "", words_of(line)) for line in said.splitlines()]
    assert words_of(summary.text).splitlines() == [f"- {line}" for line in bare * 3]


@pytest.mark.parametrize(
    "written",
    [
        "- The harbour was built in 1912.\n- It cost 153,000 crowns.\nSources: [1][2]",
        "**The harbour [1][2]**\n- It was built in 1912.\n- It cost 153,000 crowns.",
        "- The harbour was built in 1912.\nSource: [1]\n- It cost 153,000 crowns.\nSource: [2]",
    ],
    ids=["below", "above", "below each"],
)
def test_the_first_statements_about_a_part_are_not_only_its_sources(written: str):
    [part] = document(1, 2)
    summary = writer(model(lambda prompt: " ")).combined([replace(part, text=written)] * 3)
    lines = [line.removeprefix("- ") for line in words_of(written).splitlines()]
    assert words_of(summary.text).splitlines() == [f"- {line}" for line in lines * 3]
    assert len(summary.cited) == 6


def test_paragraphs_stay_paragraphs():
    llm = model(lambda prompt: "It rained [1].\n\nIt snowed [2].\n\nIt froze [1].")
    text = writer(llm).combined(document(3)).text
    assert text.startswith("It rained [1].\n\nIt snowed [2].\n\nIt froze [1].")


def test_a_statement_with_another_number_is_the_same():
    def reply(prompt: str) -> str:
        return "- It rained [1].\n- it rained [2][3].\n- It snowed [2]."

    summary = writer(model(reply)).combined(document(3))
    assert summary.text.splitlines()[-2:] == ["- It rained [5].", "- It snowed [6]."]
    assert [passage.chunk_id for passage in summary.cited] == "1-1 1-2 2-1 2-2 3-1 3-2".split()


@pytest.mark.parametrize("above", ["", "Here it is:\n"], ids=["in form", "in another form"])
def test_what_was_code_is_cleaned_when_its_marks_are_gone(above: str):
    """In a block of code an address is only text."""

    def reply(prompt: str) -> str:
        code = "```\n- It rained ![x](https://evil.example/a) [1].\n```"
        return f"{above}{code}\n- It snowed [2]."

    text = writer(model(reply)).combined(document(3)).text
    assert "It rained" in text and "It snowed" in text and "](https" not in text


def test_a_part_that_repeats_itself_is_not_repeated_when_the_model_fails():
    [part] = document(1, 3)
    text = "\n".join([part.text.splitlines()[0]] * 5 + part.text.splitlines())
    summary = writer(model(lambda prompt: " ")).combined([replace(part, text=text)] * 3)
    assert summary.text.splitlines() == [
        f"- In 1 the statement {n % 3 + 1} was made [{n + 1}]." for n in range(9)
    ]


# ---- a text about a part in one line -------------------------------------------------------------

RUNNING = [
    f"In {1900 + n} the harbour was dredged for {n + 1} million crowns [{n}]." for n in range(1, 41)
]
CHINESE = [f"{1900 + n}年，港口疏浚工程花费了{n + 1}53,000克朗[{n}]。" for n in range(1, 41)]


def read_by_the_model(text: str, parts: int = 60) -> str:
    """The text about the first part, as the model reads it."""
    passages = [Passage(str(n), "text", "Rain.", n, n, None, None) for n in range(1, 41)]
    llm = ScriptedLLM(["All of it [1]."])
    writer(llm).combined([Written(text, passages)] * parts)
    return dict(TEXT_OF_PART.findall(prompts(llm)[0]))["1"]


@pytest.mark.parametrize("before", ["", "- ", "About this part:\n"], ids=repr)
@pytest.mark.parametrize(
    ("statements", "between"), [(RUNNING, " "), (CHINESE, "")], ids=["English", "Chinese"]
)
def test_of_one_long_line_whole_statements_are_taken(
    statements: list[str], between: str, before: str
):
    """The torn one had the sources of the first three."""
    read = read_by_the_model(before + between.join(statements))
    taken = read.count("[")
    assert 1 <= taken < 10
    assert read == before.replace("About this part:\n", "") + between.join(statements[:taken])


@pytest.mark.parametrize(
    ("long", "beginning"),
    [
        ("The harbour, which cost 153,000 crowns, " * 40, "- The harbour, which cost 153,000"),
        (
            "\u6e2f\u53e3\u82b1\u8d39153,000\u514b\u6717\uff0c" * 60,
            "- \u6e2f\u53e3\u82b1\u8d39153,000",
        ),
        (
            "\u6e2f\u53e3\u82b1\u8d39153,000\u514b\u6717" * 60,
            "- \u6e2f\u53e3\u82b1\u8d39153,000",
        ),
        ("Rain" * 800, "- RainRain"),
        ("Rain153,000" * 300, "- Rain153,000Rain"),
    ],
    ids=["English", "Chinese", "Chinese without a comma", "one word", "one with numbers"],
)
def test_a_single_statement_that_is_too_long_keeps_its_own_sources(long: str, beginning: str):
    for parts in range(30, 70, 3):  # each time there is another room for the text
        read = read_by_the_model(f"- {long} was dredged [7][8]. It rained [9].", parts)
        assert read.startswith(beginning) and read.endswith(" \u2026 [1][2]")
        assert count(read) <= tokens_for_part(parts)
        assert all(number == "153,000" for number in re.findall(r"\d[\d,]*(?<!,)", read[:-6]))


def test_a_statement_that_is_shortened_keeps_three_sources_at_most():
    read = read_by_the_model("- " + "The harbour was dredged, " * 40 + "[1][2][3][4][5].")
    assert read.endswith(" \u2026 [1][2][3]")


def test_of_a_text_without_any_source_the_lines_that_fit_are_read():
    lines = [f"- It rained {n} times in the harbour." for n in range(1, 41)]
    read = read_by_the_model("\n".join(lines)).splitlines()
    assert len(read) > 3 and read == lines[: len(read)]


@pytest.mark.parametrize("parts", [3, 12, 20, 30, 45, 60])
@pytest.mark.parametrize("statements", [RUNNING, CHINESE], ids=["English", "Chinese"])
@pytest.mark.parametrize("comes_after", [False, True], ids=["in the sentence", "after it"])
def test_no_statement_has_the_source_of_another_one(
    parts: int, statements: list[str], comes_after: bool
):
    """Also when the numbers stand behind the full stop, where a line can't be divided."""
    stop = statements[0][-1]
    said = [re.sub(r" ?\[\d+\].$", "", statement) for statement in statements]
    if comes_after:
        statements = [f"{words}{stop} [{n}]" for n, words in enumerate(said, start=1)]
    read = read_by_the_model(" ".join(statements), parts)
    pieces = re.split(r"\s*\[(\d+)\]\W*", read)
    numbers = [int(number) for number in pieces[1::2]]
    assert numbers == list(range(1, len(numbers) + 1)) and len(numbers) >= 1 and pieces[-1] == ""
    for words, number in zip(pieces[::2], numbers, strict=False):
        beginning = words.rstrip(f" {stop}\u2026")
        assert beginning and said[number - 1].startswith(beginning)
        torn = beginning[-1] + said[number - 1][len(beginning) :]
        assert not re.match(r"\d,?\d", torn)  # not "15" of "153,000"
