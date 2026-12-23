"""The tools the model can ask for. A new one goes into ``TOOLS`` at the end of this file.

No tool takes the ID of a user or of a document: whose documents are searched, and which of them,
comes from the request alone, whatever the model writes.
"""

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, NamedTuple, TypedDict
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.config import get_stream_writer

from research_assistant.agent.answer import Answer
from research_assistant.agent.events import Source
from research_assistant.agent.evidence import Counter, Evidence
from research_assistant.agent.model_call import BrokenToolCall, Patience, pause
from research_assistant.agent.prompts import STILL_PROCESSING, Readiness
from research_assistant.agent.summaries import comparison, room_to_compare, wait_for
from research_assistant.agent.web import WebSearch, WebSearchFailed, write_web_query
from research_assistant.agent.which_document import (
    Named,
    choose,
    documents_to_choose,
    shown_name,
)
from research_assistant.documents.service import readiness
from research_assistant.search.service import SearchService
from research_assistant.summaries.replies import link
from research_assistant.summaries.service import SummaryService, TooLongToSummarize

MAX_SEARCHES = 3  # one, and two with other words
MAX_QUERY_CHARS = 500


@dataclass(frozen=True)
class AgentRequest:
    user_id: UUID
    question: str
    history: list[BaseMessage]  # the earlier messages of the chat, oldest first
    document_ids: list[UUID] | None  # only these, or all of the user's documents
    web_enabled: bool
    reply_id: UUID | None = None  # the pending reply, which the worker can fill in


@dataclass(frozen=True)
class Turn:
    """What the work on one question needs."""

    request: AgentRequest
    llm: BaseChatModel
    search: SearchService
    web: WebSearch | None
    summaries: SummaryService
    threshold: float  # the lowest score of the reranking model that counts as a find
    key: str  # the random word in the delimiters around sources
    count: Counter  # of tokens
    evidence: Evidence
    patience: Patience
    stopped: threading.Event  # nobody waits for the answer any more
    spoke: threading.Event = field(default_factory=threading.Event)  # words were passed on
    started: float = field(default_factory=time.perf_counter)
    timings: dict[str, int] = field(default_factory=dict)  # milliseconds for each stage


@contextmanager
def timed(timings: dict[str, int], stage: str) -> Iterator[None]:
    """Add the milliseconds the block takes to ``timings[stage]``."""
    started = time.perf_counter()
    try:
        yield
    finally:
        taken = round(1000 * (time.perf_counter() - started))
        timings[stage] = timings.get(stage, 0) + taken


class WantedCall(NamedTuple):
    """A tool the model asks for. ``arguments`` is None when they could not be read."""

    name: str
    arguments: dict[str, Any] | None


class State(TypedDict):
    """How far the work on a question is."""

    documents: Readiness
    choices: list[Named]  # the documents that can be meant; none before the first one is ready
    names: list[str]  # of those that can be summarized, as the model is told them
    steps: list[BaseMessage]  # the calls of tools so far, each followed by what came back
    calls: int  # of tools, failed ones included
    searches: list[bool]  # for each search in the documents, whether it found anything
    web_searched: bool
    web_failed: bool  # it was tried, and gave no answer
    wanted: list[WantedCall]  # by the last reply, and not run yet
    broken: bool  # a reply could not be used; the next such reply ends the question
    sources: dict[int, Source]  # those the model could read for its last reply
    reply: str | None  # the model's last words, when they are its answer
    cut_off: bool  # the answer reached the length limit
    # What the model reads for its answer, in place of the usual prompt, with the sources in it.
    prompt: tuple[list[BaseMessage], dict[int, Source]] | None
    uncited: AIMessage | None  # its first answer to that, which named no source
    fixed: Answer | None  # an answer that is there without asking the model


def found_nothing(state: State) -> bool:
    """The documents were searched, and hold nothing that fits."""
    return bool(state["searches"]) and not any(state["searches"])


@dataclass(frozen=True)
class Argument:
    description: str  # what the model is told about it
    is_list: bool = False  # a list of texts, which may be empty; otherwise a text

    @property
    def spec(self) -> dict[str, Any]:
        if self.is_list:
            kind: dict[str, Any] = {"type": "array", "items": {"type": "string"}}
        else:
            kind = {"type": "string"}
        return {**kind, "description": self.description}

    def fits(self, value: object) -> bool:
        if self.is_list:
            return isinstance(value, list) and all(isinstance(item, str) for item in value)
        return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: dict[str, Argument]
    is_offered: Callable[[State, Turn], bool]
    # Gives what the model is told, and what changes in the state.
    run: Callable[[State, Turn, dict[str, Any]], tuple[str, dict[str, Any]]]

    @property
    def spec(self) -> dict[str, Any]:
        """The tool as the model sees it."""
        parameters = {
            "type": "object",
            "properties": {name: argument.spec for name, argument in self.arguments.items()},
            "required": list(self.arguments),
        }
        function = {"name": self.name, "description": self.description, "parameters": parameters}
        return {"type": "function", "function": function}

    def fits(self, arguments: dict[str, Any] | None) -> bool:
        return (
            arguments is not None
            and arguments.keys() == self.arguments.keys()
            and all(self.arguments[name].fits(value) for name, value in arguments.items())
        )


# ---- search_documents ----------------------------------------------------------------------------


def _can_search(state: State, turn: Turn) -> bool:
    return state["documents"] != "none" and len(state["searches"]) < MAX_SEARCHES


def _search_documents(
    state: State, turn: Turn, arguments: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    request = turn.request
    if state["documents"] == "waiting":  # it may have become ready since, or failed
        documents = readiness(request.user_id, request.document_ids)
        if documents == "waiting":
            note = "The document is still being processed."
            return note, {"fixed": Answer(STILL_PROCESSING, "not_found", [])}
        if documents == "none":
            return "Failed: there is no document to search.", {"documents": "none"}
    strong = _look_up(turn, arguments["query"], request.document_ids)
    found = "The search found sources." if strong else "This search found nothing that fits."
    return found, {"searches": [*state["searches"], strong], "documents": "ready"}


def _look_up(turn: Turn, query: str, document_ids: list[UUID] | None) -> bool:
    """Search, and keep what was found for the model to read. False when nothing fits."""
    query = " ".join(query.split())[:MAX_QUERY_CHARS]
    result = turn.search.search(turn.request.user_id, query, document_ids=document_ids)
    for stage, milliseconds in result.timings_ms.items():
        if stage != "total":
            turn.timings[stage] = turn.timings.get(stage, 0) + milliseconds
    # The hits are not in the order of this score, so the best one can stand anywhere.
    scores = [hit.score for hit in result.hits if hit.score is not None]
    strong = bool(scores) and max(scores) >= turn.threshold
    if strong:
        turn.evidence.add_documents(result.hits)
    return strong


# ---- summarize_documents -------------------------------------------------------------------------


def _can_summarize(state: State, turn: Turn) -> bool:
    # Only together with the search: after the last one there is nothing left but the answer.
    return bool(state["names"]) and _can_search(state, turn)


def _summarize_documents(
    state: State, turn: Turn, arguments: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """One document: its summary is the answer. Several: the model compares them, with their
    summaries and with what a search for the question finds in each."""
    request = turn.request
    chosen = choose(documents_to_choose(request.user_id, request.document_ids), arguments["names"])
    if isinstance(chosen, str):
        return "It is not clear what to summarize.", {"fixed": Answer(chosen, "not_found", [])}
    try:
        asked = turn.summaries.request_all(request.user_id, [document.id for document in chosen])
    except TooLongToSummarize as error:
        which = ""
        if len(chosen) > 1:
            which = next(shown_name(d.filename) for d in chosen if d.id == error.document_id) + ": "
        fixed = Answer(which + error.message, "not_found", [])
        return "The document is too long.", {"fixed": fixed}
    wanted = [(document, summary.id) for document, summary in zip(chosen, asked, strict=True)]
    if len(wanted) == 1 and request.reply_id is not None:
        link(request.reply_id, wanted[0][1])  # from here on the worker finishes the reply
    with timed(turn.timings, "summary"):
        summaries = wait_for(
            wanted,
            get_stream_writer(),
            lambda seconds: pause(seconds, turn.stopped),
            request.reply_id,
        )
    if len(summaries) == 1:
        [only] = summaries
        fixed = Answer(only.text, "documents", list(only.sources.values()))
        return "The summary is the answer.", {"fixed": fixed}
    for document in chosen:
        _look_up(turn, request.question, [document.id])
    room = room_to_compare(request.question, turn.key, turn.count)
    passages = turn.evidence.select(room // 3)
    prompt = comparison(
        request.question, request.history, summaries, passages, room, turn.key, turn.count
    )
    return "The documents can be compared.", {
        "prompt": prompt,
        "searches": [*state["searches"], True],
    }


# ---- web_search ----------------------------------------------------------------------------------


def _can_search_the_web(state: State, turn: Turn) -> bool:
    return turn.request.web_enabled and turn.web is not None and not state["web_searched"]


def _web_search(state: State, turn: Turn, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    assert turn.web is not None
    request, llm, web = turn.request, turn.llm, turn.web
    # Only what the person typed: an earlier answer can quote a document.
    typed = [message.text for message in request.history if isinstance(message, HumanMessage)]
    done: dict[str, Any] = {"web_searched": True}
    try:
        with timed(turn.timings, "web"):
            query = turn.patience.ask(lambda: write_web_query(llm, [*typed, request.question]))
            results = web.search(query)
    except (WebSearchFailed, BrokenToolCall):
        failed = "Failed: the web search failed. The person should know that."
        return failed, {**done, "web_failed": True}
    if not results:
        return "The web search found nothing.", done
    turn.evidence.add_web(results)
    return "The web search found sources.", done


# ---- all of them ---------------------------------------------------------------------------------

TOOLS = [
    Tool(
        "search_documents",
        "Search the person's documents. Gives numbered passages and tables to cite.",
        {
            "query": Argument(
                "What to look for, as a question or phrase that can be understood alone."
            )
        },
        _can_search,
        _search_documents,
    ),
    Tool(
        "summarize_documents",
        "Summarize one whole document, or compare two or three. Only for what a document is "
        "about as a whole, an overview, or a comparison of documents. Never for a question about "
        "something in a document: search_documents answers that.",
        {
            "names": Argument(
                "The names of the documents. Empty when the person does not say which one.",
                is_list=True,
            )
        },
        _can_summarize,
        _summarize_documents,
    ),
    Tool(
        "web_search",
        "Search the web for the person's question. Takes no arguments: the query is written for "
        "you, so call it with {}.",
        {},
        _can_search_the_web,
        _web_search,
    ),
]
