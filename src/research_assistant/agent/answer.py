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


def clean(text: str, numbers: set[int], addresses: set[str]) -> CheckedAnswer:
    """Take out what must not be shown and every number that is not one of ``numbers``.

    Each of the two can put together something that the other has to see, so they take turns
    until nothing changes.
    """
    for _ in range(10):
        before = text
        text = check_citations(sanitize(text, addresses), numbers).text
        if text == before:
            break
    else:
        text = sanitize(text, addresses)
    return check_citations(text, numbers)


def finish(
    text: str, sources: dict[int, Source], addresses: set[str], *, only_weak: bool
) -> Answer:
    """The answer to show and save. ``sources`` are those the model could read, by number, and
    ``addresses`` those of the web pages. ``only_weak``: the documents were searched and hold
    nothing that fits, so only a web page can be the source of an answer."""
    checked = clean(text, set(sources), addresses)
    shown = checked.text.strip()
    cited = [sources[number] for number in sorted(checked.used)]
    is_sentence = _letters(_MARKER.sub("", shown)) == _LETTERS
    if is_sentence or (not cited and (only_weak or says_not_found(shown))):
        return Answer(NOT_FOUND, "not_found", [])
    kinds = {source.kind for source in cited}
    if kinds == {"web"}:
        start = _AT_THE_START.match(shown)
        if only_weak or start:
            shown = f"{NOT_FOUND}\n\n{shown[start.end() :] if start else shown}"
        return Answer(shown, "web", cited)
    if kinds == {"document"}:
        return Answer(shown, "documents", cited)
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
