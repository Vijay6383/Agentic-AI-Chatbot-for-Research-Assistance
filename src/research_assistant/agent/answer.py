"""From the model's words to the answer: what is shown while it writes, and what is saved."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.messages import AIMessage

from research_assistant.agent.citations import CheckedAnswer, check_citations
from research_assistant.agent.events import Label, Source
from research_assistant.agent.prompts import NOT_FOUND
from research_assistant.agent.sanitize import StreamSanitizer, sanitize

# ``NOT_FOUND`` as a model writes it: with other quotes, spaces, letters or marks around it, and
# with another word for "your".
_WHOSE = ("your", "the", "these", "the provided")
_MARKS = r"[\s\"'“”„«»*_.!:-]"
_SENTENCE = re.compile(
    rf"(?:{'|'.join(_WHOSE)}) documents (?:don\W?t|do not) cover this question".replace(
        " ", r"\s+"
    ),
    re.IGNORECASE,
)
# Only where it ends there: "... this question of style in detail, but ..." is another sentence.
_AT_THE_START = re.compile(
    rf"{_MARKS}*{_SENTENCE.pattern}(?=(?:[^\S\n]|[\"'“”„«»*_])*+(?:[.!:\n-]|\Z)){_MARKS}*",
    re.IGNORECASE,
)
_MARKER = re.compile(r"\[\d+\]")

EMPTY_ANSWER_MESSAGE = (
    "The language model gave an empty answer. Ask again, or rephrase the question."
)
CUT_OFF_NOTE = "\n\n(The answer was cut off here because it became too long.)"


def _only_letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _letters(text: str) -> str:
    return _only_letters(text).replace("dont", "donot")


_LETTERS = tuple(_letters(NOT_FOUND.replace("Your", whose)) for whose in _WHOSE)
_MOST_LETTERS = max(map(len, _LETTERS))


def says_not_found(text: str) -> bool:
    return _SENTENCE.search(text) is not None


def was_cut_off(reply: AIMessage) -> bool:
    """Whether the reply ended because it reached the longest length."""
    details = reply.response_metadata
    return (details.get("finish_reason") or details.get("done_reason")) == "length"


@dataclass(frozen=True)
class Answer:
    text: str
    label: Label
    sources: list[Source]


# An ordinary answer settles in one or two rounds.
_ROUNDS = 5
_ANY_BRACKET = re.compile(r"[\[\]\u3010\u3011()]")


def clean(text: str, numbers: set[int], addresses: set[str]) -> CheckedAnswer:
    """The text as it may be shown, with no source number that is not one of ``numbers``.

    What comes back is always the sanitizer's own text, with nothing changed after it: it is
    given back once the citation check leaves it as it is. A text that does not get there in a
    few rounds was built to be put together by the checks, and loses all its brackets.
    """
    text = sanitize(text, addresses)
    for _ in range(_ROUNDS):
        checked = check_citations(text.strip(), numbers)
        if checked.text == text:
            return checked
        text = sanitize(checked.text, addresses)
    return CheckedAnswer(sanitize(_ANY_BRACKET.sub("", text).strip(), set()), [])


def finish(
    text: str, sources: dict[int, Source], addresses: set[str], *, only_weak: bool
) -> Answer:
    """The answer to show and save. ``sources`` are those the model could read, by number, and
    ``addresses`` those of the web pages. ``only_weak``: the documents were searched and hold
    nothing that fits, so only a web page can be the source of an answer."""
    checked = clean(text, set(sources), addresses)
    shown = checked.text
    start = _AT_THE_START.match(shown)
    from_the_web = {sources[number].kind for number in checked.used} == {"web"}
    if from_the_web and (only_weak or start):
        # Without the sentence in front it is another text, so it is cleaned again.
        checked = clean(shown[start.end() :] if start else shown, set(sources), addresses)
        shown = f"{NOT_FOUND}\n\n{checked.text}"
    cited = [sources[number] for number in sorted(checked.used)]
    is_sentence = _letters(_MARKER.sub("", shown)) in _LETTERS
    if is_sentence or (not cited and (only_weak or says_not_found(shown))):
        return Answer(NOT_FOUND, "not_found", [])
    kinds = {source.kind for source in cited}
    if kinds == {"document"}:
        return Answer(shown, "documents", cited)
    if kinds == {"web"}:
        return Answer(shown, "web", cited)
    return Answer(shown, "mixed" if kinds else "general", cited)


class AnswerStream:
    """Passes the words of one reply on while they arrive, cleaned, once it is known, as far as
    it can be, that they are the answer. Words that are still held back when the reply ends come
    with the result, or never."""

    def __init__(
        self,
        send: Callable[[str], None],
        numbers: set[int],
        addresses: set[str],
        *,
        only_weak: bool,
        after: int | None,
    ) -> None:
        """The words are passed on once they cite one of ``numbers``, or when ``after`` characters
        have come that neither begin like the fixed sentence nor hold it. With None only a source
        counts. ``only_weak``: as in ``finish``."""
        self._send = send
        self._numbers = numbers
        self._only_weak = only_weak
        self._after = after
        self._sanitizer = StreamSanitizer(addresses)
        self._held: list[str] | None = []  # None once words are passed on
        self._length = 0
        self._start = ""  # the letters at the beginning, enough to know the fixed sentence
        self._is_new_bracket = False  # one has ended since the held words were last read
        self._read_at = 0  # the length from which on they may be read again

    def feed(self, text: str) -> None:
        if self._held is None:
            self._pass_on(self._sanitizer.feed(text))
            return
        self._held.append(text)
        self._length += len(text)
        if len(self._start) < _MOST_LETTERS:
            self._start += _only_letters(text)
        if not self._is_long_enough(self._held) and not self._cites(self._held, text):
            return
        words, self._held = "".join(self._held), None
        if self._only_weak:
            self._send(f"{NOT_FOUND}\n\n")
            start = _AT_THE_START.match(words)
            words = words[start.end() :] if start else words
        self._pass_on(self._sanitizer.feed(words))

    def close(self) -> None:
        """The reply has ended, and it is the answer."""
        if self._held is None:
            self._pass_on(self._sanitizer.close())

    def _is_long_enough(self, held: list[str]) -> bool:
        if self._after is None or self._length < self._after:
            return False
        start = self._start.replace("dont", "donot")
        if any(s.startswith(start) or start.startswith(s) for s in _LETTERS):
            return False
        # All held words are read here, but only once: they are passed on now, or never for this.
        if says_not_found("".join(held)):
            self._after = None
        return self._after is not None

    def _cites(self, held: list[str], new: str) -> bool:
        """Whether a source is cited. All held words are read for that, since what is code can
        depend on their beginning, but only when they are a quarter longer than the last time."""
        self._is_new_bracket |= "]" in new or "\u3011" in new
        if not self._is_new_bracket or self._length < self._read_at:
            return False
        self._is_new_bracket = False
        self._read_at = self._length * 5 // 4
        # The source may stand in code that is still open, in the first line of a block or inline.
        # So it has to count in the words as they are, and also when inline code ends here. As
        # they are shown, its marks are one or two backticks. The space keeps them apart from
        # those that have just ended a piece of code.
        words = "".join(held)
        shown = (sanitize(words + end, ()) for end in ("", " `", " ``"))
        return all(check_citations(text, self._numbers).used for text in shown)

    def _pass_on(self, words: str) -> None:
        if words:
            self._send(words)
