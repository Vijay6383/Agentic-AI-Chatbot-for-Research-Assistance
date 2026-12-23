"""What the language model does for a summary: it reads a document part by part and writes a text
about each, and then makes one text of these.

The window of a local model holds a prompt and its answer in 8,192 tokens, and Ollama cuts a
longer prompt without a word. So a part has a fixed size, and the more parts there are, the
shorter the text about each has to be.

A summary covers the whole document, whatever the model does: the beginning, the middle and the
end are summed up one by one, and a reply that is a copy of what the model read is not taken.
"""

import secrets
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from research_assistant.agent.answer import (
    EMPTY_ANSWER_MESSAGE,
    clean,
    was_cut_off,
)
from research_assistant.agent.citations import (
    MAX_SOURCE_NUMBER,
    CheckedAnswer,
    check_citations,
)
from research_assistant.agent.evidence import Counter, document_place
from research_assistant.agent.model_call import Patience
from research_assistant.agent.prompts import (
    CITE_AGAIN,
    SHORTEN,
    combine_summaries,
    cut_to_tokens,
    say_what_it_is_about,
    source_block,
    summarize_sources,
    summarizing_prompt,
)
from research_assistant.errors import UserFacingError
from research_assistant.summaries.statements import (
    Passage,
    Written,
    each_once,
    first_statements,
    is_in_form,
    numbered_anew,
    what_it_says,
    whole_statements,
    with_numbers_from,
    without_bullets,
    without_code_marks,
)

SUMMARY_WORDS = 300
SUMMARY_LINES = 15  # after the first sentence
LONGEST_SUMMARY = 20  # lines; what is longer is a copy
_TOKENS_OF_A_LINE = 50
COMBINED_TOKENS = 4500  # of the texts about all parts together, when they are combined
PART_TEXT_TOKENS = 450  # of the text about one part, when there are few,
_LEAST_PART_TEXT_TOKENS = 60  # and when there are many: one statement
_WORDS_FOR_A_TOKEN = 0.6  # source numbers count too
_PART_HEADING_TOKENS = 10


@dataclass(frozen=True)
class _Reply:
    """What the model said, cleaned. The numbers in it are those that the model read."""

    checked: CheckedAnswer
    was_cut_off: bool


def tokens_for_part(parts: int) -> int:
    """The longest text about one of so many parts."""
    room = COMBINED_TOKENS // parts - _PART_HEADING_TOKENS
    return max(_LEAST_PART_TEXT_TOKENS, min(PART_TEXT_TOKENS, room))


class Writer:
    def __init__(
        self,
        llm: BaseChatModel,
        filename: str,
        count: Counter,
        patience: Patience,
        check: Callable[[], None],
    ) -> None:
        """``check`` is called again and again while the model writes, and ends that by raising."""
        self._llm, self._filename, self._count = llm, filename, count
        self._patience, self._check = patience, check
        self._key = secrets.token_hex(6)

    def tokens(self, passage: Passage) -> int:
        """Of the passage as the model reads it."""
        return self._count(self._source(MAX_SOURCE_NUMBER, passage))

    def fitting(self, passage: Passage, room: int) -> Passage:
        """The passage, cut when the model would read more than ``room`` tokens: one row of a
        table can be longer than a whole part."""
        too_many = self.tokens(passage) - room
        if too_many <= 0:
            return passage
        text = cut_to_tokens(passage.text, self._count(passage.text) - too_many, self._count)
        return replace(passage, text=text)

    def whole(self, passages: list[Passage]) -> Written:
        """The summary of a document of one part. When that ends in a copy, the document is read
        in three parts."""
        reply, numbered = self._read_sources(passages, 1, 1)
        if not self._is_too_long(reply, LONGEST_SUMMARY):
            return numbered_anew(reply.checked, numbered)
        thirds = _in_thirds(passages)
        return self.combined(
            [
                self.about_part(third, part, len(thirds))
                for part, third in enumerate(thirds, start=1)
            ]
        )

    def about_part(self, passages: list[Passage], part: int, parts: int) -> Written:
        """A text about one part of the document."""
        reply, numbered = self._read_sources(passages, part, parts)
        return numbered_anew(reply.checked, numbered)

    def combined(self, parts: list[Written]) -> Written:
        """One summary of the texts about all parts. From all of them at once qwen3:8b often wrote
        about the first few only, or copied them line by line until it was cut off."""
        thirds = _in_thirds(list(enumerate(parts, start=1)))
        texts, cited = [], list[Passage]()
        for third in thirds:
            written = self._about_third(dict(third), len(parts), len(thirds))
            texts.append(with_numbers_from(len(cited) + 1, written))
            cited += written.cited
        statements = "\n".join(texts)
        about = self._what_it_is_about(statements)
        return Written(f"{about}\n\n{statements}" if about else statements, cited)

    def _about_third(self, texts: dict[int, Written], parts: int, thirds: int) -> Written:
        """What matters most in the texts about these parts. A copy of them is not taken: the
        model is asked once more, with so few statements that a copy is short enough too. It is
        asked again as well when a line has no source, because without this line another one can
        say something else. When that fails too, the reply is taken as it is, or the first
        statements about each part have to do."""
        lines, most = SUMMARY_LINES // thirds, LONGEST_SUMMARY // thirds
        in_another_form = []
        for to_read in (texts, self._first(texts, most)):
            read, numbered = self._numbered(to_read, parts)
            reply = self._ask(combine_summaries(read, parts, lines, self._key), numbered)
            reply = _tidied(reply, set(numbered))
            says_nothing = not reply.checked.used or not what_it_says(reply.checked.text)
            if says_nothing or self._is_too_long(reply, most):
                continue
            if is_in_form(reply.checked.text, set(numbered)):
                break
            in_another_form.append((reply, numbered))
        else:
            if in_another_form:
                reply, numbered = in_another_form[0]
            else:
                read, numbered = self._numbered(self._first(texts, lines), parts)
                reply = _Reply(clean("\n".join(read.values()), set(numbered), set()), False)
        # Together the thirds have no number that is too high for a source.
        return numbered_anew(reply.checked, numbered, MAX_SOURCE_NUMBER // thirds)

    def _first(self, texts: dict[int, Written], most: int) -> dict[int, Written]:
        return first_statements(texts, most, 2 * _TOKENS_OF_A_LINE, self._count)

    def _numbered(
        self, texts: dict[int, Written], parts: int
    ) -> tuple[dict[int, str], dict[int, Passage]]:
        """The texts about some of the ``parts`` as the model reads them, and the sources by their
        numbers, which are different ones in each text."""
        room = min(tokens_for_part(parts), COMBINED_TOKENS // len(texts) - _PART_HEADING_TOKENS)
        most = max(1, MAX_SOURCE_NUMBER // len(texts))
        numbered: dict[int, Passage] = {}
        read = {}
        for part, written in texts.items():
            text = whole_statements(written.text, room, self._count)  # it may be longer than asked
            used = check_citations(text, set(range(1, len(written.cited) + 1))).used
            kept = used[: min(most, MAX_SOURCE_NUMBER - len(numbered))]
            new = {old: number for number, old in enumerate(kept, start=len(numbered) + 1)}
            read[part] = check_citations(text, set(kept), new).text
            numbered |= {new[old]: written.cited[old - 1] for old in kept}
        return read, numbered

    def _what_it_is_about(self, statements: str) -> str:
        """The first sentence of the summary, without a source. Empty when the model gives none."""
        without_numbers = check_citations(statements, set()).text
        reply = self._ask(say_what_it_is_about(without_numbers, self._key), {})
        sentence = without_bullets(reply.checked.text).strip()
        is_copied = sentence in without_bullets(without_numbers)
        is_too_long = reply.was_cut_off or self._count(sentence) > 2 * _TOKENS_OF_A_LINE
        has_more = "\n" in sentence or sentence != without_code_marks(sentence)  # such as "Sure!"
        is_heading = sentence.rstrip("*_ ").endswith((":", "\uff1a"))  # "Here is the sentence:"
        return "" if is_copied or is_too_long or has_more or is_heading else sentence

    def _is_too_long(self, reply: _Reply, most: int) -> bool:
        """Whether it has more than ``most`` lines, or as many tokens, or never came to its end."""
        text = reply.checked.text
        lines = sum(bool(line.strip()) for line in text.splitlines())
        too_long = lines > most or self._count(text) > most * _TOKENS_OF_A_LINE
        return reply.was_cut_off or too_long

    def _source(self, number: int, passage: Passage) -> str:
        place = document_place(
            self._filename, passage.page_start, passage.page_end, passage.section
        )
        return source_block(number, place, passage.text, self._key)

    def _read_sources(
        self, passages: list[Passage], part: int, parts: int
    ) -> tuple[_Reply, dict[int, Passage]]:
        """What the model writes about these passages, and the passages by their numbers. A text
        that cites nothing is asked for once more, and so is a whole summary with too many lines;
        the last that is not empty is then taken as it is."""
        words = SUMMARY_WORDS if parts == 1 else int(tokens_for_part(parts) * _WORDS_FOR_A_TOKEN)
        numbered = dict(enumerate(passages, start=1))
        sources = "\n\n".join(self._source(number, p) for number, p in numbered.items())
        task = summarize_sources(sources, words, part, parts)
        reply = self._ask(task, numbered)
        if not reply.checked.used:
            said = reply.checked.text
            again = [AIMessage(said), HumanMessage(CITE_AGAIN)] if said else []
            second = self._ask(task, numbered, *again)
            reply = second if second.checked.text else reply
        if not reply.checked.text:
            raise UserFacingError(EMPTY_ANSWER_MESSAGE, status=502)
        # One that was cut off is about the beginning of the document only.
        if parts == 1 and not reply.was_cut_off and self._is_too_long(reply, LONGEST_SUMMARY):
            again = [AIMessage(reply.checked.text), HumanMessage(SHORTEN)]
            shorter = self._ask(task, numbered, *again)
            reply = shorter if shorter.checked.used else reply
        return reply, numbered

    def _ask(self, task: str, numbered: dict[int, Passage], *more: BaseMessage) -> _Reply:
        messages = [SystemMessage(summarizing_prompt(self._key)), HumanMessage(task), *more]
        reply = self._patience.ask(partial(self._read, messages))
        return _Reply(clean(reply.text, set(numbered), set()), was_cut_off(reply))

    def _read(self, messages: list[BaseMessage]) -> AIMessageChunk:
        self._check()
        whole: AIMessageChunk | None = None
        # Closing it ends the connection to the model, so that it does not write on for nobody.
        with closing(self._llm.stream(messages)) as pieces:  # type: ignore[type-var]
            for piece in pieces:
                self._check()
                assert isinstance(piece, AIMessageChunk)
                whole = piece if whole is None else whole + piece
        assert whole is not None  # a model that says nothing at all raises an error
        return whole


def _tidied(reply: _Reply, numbers: set[int]) -> _Reply:
    """The reply without the marks of a block of code and, when each line is a statement, without
    double ones. No other words go. The text is cleaned again, because without its marks a block
    of code is none any more."""
    checked = clean(without_code_marks(reply.checked.text), numbers, set())
    if is_in_form(checked.text, numbers):
        checked = clean("\n".join(each_once(checked.text.splitlines())), numbers, set())
    return replace(reply, checked=checked)


def _in_thirds[T](items: list[T]) -> list[list[T]]:
    """The beginning, the middle and the end. Of two or one, each on its own."""
    count = min(3, len(items))
    at = [round(number * len(items) / count) for number in range(count + 1)]
    return [items[start:end] for start, end in pairwise(at)]
