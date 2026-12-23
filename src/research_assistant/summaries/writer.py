"""What the language model does for a summary: it reads a document part by part and writes a text
about each, and then makes one text of these.

The window of a local model holds a prompt and its answer in 8,192 tokens, and Ollama cuts a
longer prompt without a word. So a part has a fixed size, and the more parts there are, the
shorter the text about each has to be.
"""

import secrets
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from research_assistant.agent.answer import (
    CUT_OFF_NOTE,
    EMPTY_ANSWER_MESSAGE,
    clean,
    was_cut_off,
)
from research_assistant.agent.citations import MAX_SOURCE_NUMBER, check_citations
from research_assistant.agent.evidence import Counter, document_place
from research_assistant.agent.model_call import Patience
from research_assistant.agent.prompts import (
    CITE_AGAIN,
    combine_summaries,
    cut_to_tokens,
    source_block,
    summarize_sources,
    summarizing_prompt,
)
from research_assistant.errors import UserFacingError

SUMMARY_WORDS = 300
COMBINED_TOKENS = 4500  # of the texts about all parts together, when they are combined
PART_TEXT_TOKENS = 450  # of the text about one part, when there are few
_WORDS_FOR_A_TOKEN = 0.6  # source numbers count too
_PART_HEADING_TOKENS = 10


@dataclass(frozen=True)
class Passage:
    """A piece of the document that a summary can cite."""

    chunk_id: str
    kind: str
    text: str
    page_start: int | None
    page_end: int | None
    section: str | None
    label: str | None


@dataclass(frozen=True)
class Written:
    text: str
    cited: list[Passage]  # the first one is [1] in the text


def tokens_for_part(parts: int) -> int:
    """The longest text about one of so many parts."""
    return min(PART_TEXT_TOKENS, COMBINED_TOKENS // parts - _PART_HEADING_TOKENS)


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

    def about_part(self, passages: list[Passage], part: int, parts: int) -> Written:
        """A text about one part of the document; when it is the only one, the whole summary."""
        words = SUMMARY_WORDS if parts == 1 else int(tokens_for_part(parts) * _WORDS_FOR_A_TOKEN)
        numbered = dict(enumerate(passages, start=1))
        sources = "\n\n".join(self._source(number, p) for number, p in numbered.items())
        task = summarize_sources(sources, words, part, parts)
        return self._write(task, numbered, is_whole=parts == 1)

    def combined(self, parts: list[Written]) -> Written:
        """One summary of the texts about all parts."""
        room, most = tokens_for_part(len(parts)), max(1, MAX_SOURCE_NUMBER // len(parts))
        numbered: dict[int, Passage] = {}
        texts = []
        for part in parts:
            text = self._whole_lines(part.text, room)  # it may be longer than asked
            used = check_citations(text, set(range(1, len(part.cited) + 1))).used
            kept = used[: min(most, MAX_SOURCE_NUMBER - len(numbered))]
            new = {old: number for number, old in enumerate(kept, start=len(numbered) + 1)}
            texts.append(check_citations(text, set(kept), new).text)
            numbered |= {new[old]: part.cited[old - 1] for old in kept}
        task = combine_summaries(texts, SUMMARY_WORDS, self._key)
        return self._write(task, numbered, is_whole=True)

    def _whole_lines(self, text: str, room: int) -> str:
        """The statements that fit, each on its line. A torn one can be wrong: "15 …" is not the
        "153,000 crowns" that it was."""
        cut = cut_to_tokens(text, room, self._count)
        return cut if cut == text else cut.rpartition("\n")[0] or cut

    def _source(self, number: int, passage: Passage) -> str:
        place = document_place(
            self._filename, passage.page_start, passage.page_end, passage.section
        )
        return source_block(number, place, passage.text, self._key)

    def _write(self, task: str, numbered: dict[int, Passage], *, is_whole: bool) -> Written:
        """The model's text, cleaned, with its source numbers from 1 in the order in which they
        appear. One that cites nothing is asked for once more; the last that is not empty is then
        taken as it is."""
        messages: list[BaseMessage] = [
            SystemMessage(summarizing_prompt(self._key)),
            HumanMessage(task),
        ]
        usable = None
        for _ in range(2):
            reply = self._patience.ask(partial(self._read, messages))
            checked = clean(reply.text, set(numbered), set())
            if checked.text:
                usable = checked, was_cut_off(reply)
                messages = [*messages, AIMessage(checked.text), HumanMessage(CITE_AGAIN)]
            if checked.used or (checked.text and not numbered):
                break
        if usable is None:
            raise UserFacingError(EMPTY_ANSWER_MESSAGE, status=502)
        checked, cut_off = usable
        new = {old: number for number, old in enumerate(checked.used, start=1)}
        text = check_citations(checked.text, set(numbered), new).text
        if is_whole and cut_off:
            text += CUT_OFF_NOTE
        return Written(text, [numbered[old] for old in checked.used])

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
