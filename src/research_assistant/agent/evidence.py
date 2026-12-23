"""The sources of one question: which of them the model reads in a call, and with which numbers."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import zip_longest

from research_assistant.agent.events import Source
from research_assistant.agent.prompts import cut_to_tokens, source_block
from research_assistant.agent.web import WebResult
from research_assistant.search.service import SearchHit

WEB_PAGE_TOKENS = 450  # of the text of one web page, so that five of them fit

Counter = Callable[[str], int]
_IN_PIECES = re.compile(r"\d|[^\W\d]{50}")


def make_counter(count: Counter) -> Counter:
    """Counts tokens with the tokenizer of the embedding model, which is near enough to those of
    the language models but for two things: a word it does not know is one token, however long,
    and so are most numbers, which Qwen reads digit by digit. So digits and long words are taken
    apart first, and six bytes count as a token at least."""

    def count_tokens(text: str) -> int:
        return max(count(_IN_PIECES.sub(r"\g<0> ", text)), len(text.encode()) // 6)

    return count_tokens


@dataclass
class _Found:
    """One source. A table that is found in several pieces is one source."""

    kind: str
    title: str
    url: str | None
    hits: list[SearchHit]
    text: str
    whole: str | None = None  # the whole table; None before it was asked for
    marker: int | None = None  # given when the model first reads it, and never changed


@dataclass(frozen=True)
class Selection:
    text: str
    sources: dict[int, Source] = field(default_factory=dict)


class Evidence:
    def __init__(self, key: str, count: Counter, whole: Callable[[SearchHit], SearchHit]) -> None:
        """``key`` is the random word in the delimiters, and ``whole`` gives a piece of a table
        the text of the whole table when that is not too long."""
        self._key, self._count, self._whole = key, count, whole
        self._found: dict[object, _Found] = {}
        self._searches: list[list[_Found]] = []  # best first
        self._numbers = 0

    @property
    def web_addresses(self) -> set[str]:
        return {found.url for found in self._found.values() if found.url is not None}

    def add_documents(self, hits: list[SearchHit]) -> None:
        search: list[_Found] = []
        for hit in hits:
            is_table = hit.table_index is not None
            key = (hit.document_id, hit.table_index) if is_table else hit.chunk_id
            found = self._found.get(key)
            if found is None:
                found = self._found[key] = _Found("document", hit.filename, None, [hit], hit.text)
            elif all(hit.chunk_id != other.chunk_id for other in found.hits):
                found.hits.append(hit)
                found.text += f"\n\n{hit.text}"
            if found not in search:
                search.append(found)
        self._searches.append(search)

    def add_web(self, results: list[WebResult]) -> None:
        search = []
        for result in results:
            text = cut_to_tokens(result.text, WEB_PAGE_TOKENS, self._count)
            new = _Found("web", result.title, result.url, [], text)
            search.append(self._found.setdefault(result.url, new))
        self._searches.append(search)

    def select(self, room: int) -> Selection:
        """What the model reads in one call, in at most ``room`` tokens: the best source of each
        search, the newest search first, then the second best of each, and so on. One that does
        not fit is left out."""
        chosen: dict[int, tuple[str, Source]] = {}
        for rank in zip_longest(*reversed(self._searches)):
            for found in rank:
                if found is None or found.marker in chosen:
                    continue
                marker = found.marker or self._numbers + 1
                for text in self._versions(found):
                    block = source_block(marker, _place(found), text, self._key)
                    tokens = self._count(block)
                    if tokens <= room:
                        room -= tokens
                        hit = found.hits[0] if found.hits else None
                        source = Source(
                            marker, "web" if found.url else "document", hit, found.title,
                            found.url, text,
                        )  # fmt: skip
                        chosen[marker] = block, source
                        found.marker = marker
                        self._numbers = max(self._numbers, marker)
                        break
        ordered = sorted(chosen.items())
        return Selection(
            "\n\n".join(block for _, (block, _) in ordered),
            {marker: source for marker, (_, source) in ordered},
        )

    def _versions(self, found: _Found) -> list[str]:
        """The texts it can be given with, the best first."""
        if not found.hits or found.hits[0].table_index is None:
            return [found.text]
        if found.whole is None:
            found.whole = self._whole(found.hits[0]).text
        if found.whole != found.hits[0].text:
            return [found.whole, found.text, found.hits[0].text]
        return [found.text, found.hits[0].text]


def _place(found: _Found) -> str:
    """Where a source comes from, in one line."""
    if found.url is not None:
        return f"web page: {found.title}, {found.url}"
    hit = found.hits[0]
    return document_place(found.title, hit.page_start, hit.page_end, hit.section)


def document_place(
    filename: str, page_start: int | None, page_end: int | None, section: str | None
) -> str:
    parts = [filename]
    if page_start is not None:
        several = page_end is not None and page_end != page_start
        parts.append(f"pages {page_start}-{page_end}" if several else f"page {page_start}")
    if section:
        parts.append(section)
    return f"document: {', '.join(parts)}"
