"""What the agent tells while it works on a question, and what it gives in the end."""

from dataclasses import dataclass
from typing import Literal

from research_assistant.search.service import SearchHit

Label = Literal["documents", "web", "general", "mixed", "not_found"]


@dataclass(frozen=True)
class Source:
    """A source that the model read. ``marker`` is its number in the answer."""

    marker: int
    kind: Literal["document", "web"]
    hit: SearchHit | None  # for a document
    title: str  # the file name, or the title of the web page
    url: str | None  # for a web page
    excerpt: str  # the text the model read, as it is in the source


@dataclass(frozen=True)
class AgentResult:
    text: str
    label: Label
    sources: list[Source]  # those the text cites, by number
    images: list[bytes]
    timings_ms: dict[str, int]


@dataclass(frozen=True)
class ToolEvent:
    name: str
    state: Literal["started", "finished"]


@dataclass(frozen=True)
class TokenEvent:
    """Words of the answer, safe to show. ``ResultEvent`` replaces all of them."""

    text: str


@dataclass(frozen=True)
class ProgressEvent:
    percent: int
    note: str


@dataclass(frozen=True)
class WaitingEvent:
    """The model's limit is reached, and the agent waits this long before it goes on."""

    seconds: int


@dataclass(frozen=True)
class ResultEvent:
    result: AgentResult


Event = ToolEvent | TokenEvent | ProgressEvent | WaitingEvent | ResultEvent
