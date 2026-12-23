"""From the model's words to the answer: what is shown while it writes, and what is saved."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from research_assistant.agent.citations import CheckedAnswer, check_citations
from research_assistant.agent.events import Label, Source
from research_assistant.agent.prompts import NOT_FOUND
from research_assistant.agent.sanitize import StreamSanitizer, sanitize

# ``NOT_FOUND`` as a model writes it: with other quotes, spaces, letters or marks around it.
_MARKS = r"[\s\"'“”„«»*_.!:-]"
_SENTENCE = re.compile(
    r"your\s+documents\s+(?:don\W?t|do\s+not)\s+cover\s+this\s+question", re.IGNORECASE
)
_AT_THE_START = re.compile(rf"{_MARKS}*{_SENTENCE.pattern}{_MARKS}*", re.IGNORECASE)
_MARKER = re.compile(r"\[\d+\]")


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold()).replace("dont", "donot")


_LETTERS = _letters(NOT_FOUND)


def says_not_found(text: str) -> bool:
    return _SENTENCE.search(text) is not None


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
    is_sentence = _letters(_MARKER.sub("", shown)) == _LETTERS
    if is_sentence or (not cited and (only_weak or says_not_found(shown))):
        return Answer(NOT_FOUND, "not_found", [])
    kinds = {source.kind for source in cited}
    if kinds == {"document"}:
        return Answer(shown, "documents", cited)
    if kinds == {"web"}:
        return Answer(shown, "web", cited)
    return Answer(shown, "mixed" if kinds else "general", cited)


class AnswerStream:
    """Passes the model's words on while they arrive, cleaned, and holds back what may still be
    replaced by the fixed sentence: see ``finish``."""

    def __init__(
        self,
        send: Callable[[str], None],
        numbers: set[int],
        addresses: set[str],
        *,
        only_weak: bool,
        follows: bool,
    ) -> None:
        """``follows``: words of an earlier reply were sent already, so these begin a new
        paragraph."""
        self._send = send
        self._numbers = numbers
        self._only_weak = only_weak
        self._sanitizer = StreamSanitizer(addresses)
        self._held: str | None = ""  # None once words are passed on
        self._before = "\n\n" if follows else ""

    def feed(self, text: str) -> None:
        if self._held is None:
            self._pass_on(self._sanitizer.feed(text))
            return
        self._held += text
        if not self._is_certain(self._held):
            return
        words, self._held = self._held, None
        if self._only_weak:
            self._before += f"{NOT_FOUND}\n\n"
            start = _AT_THE_START.match(words)
            words = words[start.end() :] if start else words
        self._pass_on(self._sanitizer.feed(words))

    def close(self) -> None:
        """Send the rest. Words that are still held back come with the result, or never."""
        if self._held is None:
            self._pass_on(self._sanitizer.close())

    def _is_certain(self, words: str) -> bool:
        if not self._only_weak:
            letters = _letters(words)
            if not _LETTERS.startswith(letters) and not letters.startswith(_LETTERS):
                return True
        return bool(check_citations(words, self._numbers).used)

    def _pass_on(self, words: str) -> None:
        if words:
            self._send(self._before + words)
            self._before = ""
