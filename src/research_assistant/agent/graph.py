"""The agent: a graph in which the model decides what to look up, and then answers.

    decide -> run_tools -> decide -> ... -> finish

``decide`` asks the model, which wants tools or writes the answer; ``run_tools`` runs them;
``finish`` checks the answer. What the model may do is in ``tools.py``, what it is told in
``prompts.py``, what it reads in ``evidence.py``, and what becomes of its words in ``answer.py``.
"""

import json
import re
import secrets
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from functools import partial
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from research_assistant.agent.answer import (
    CUT_OFF_NOTE,
    EMPTY_ANSWER_MESSAGE,
    Answer,
    AnswerStream,
    clean,
    finish,
    says_not_found,
    was_cut_off,
)
from research_assistant.agent.events import (
    AgentResult,
    Event,
    ResultEvent,
    Source,
    TokenEvent,
    ToolEvent,
    WaitingEvent,
)
from research_assistant.agent.evidence import Evidence, make_counter
from research_assistant.agent.llm import (
    FORMAT_TOKENS,
    OLLAMA_ANSWER_TOKENS,
    OLLAMA_CONTEXT_TOKENS,
    no_model_message,
)
from research_assistant.agent.model_call import BrokenToolCall, Patience, Stopped
from research_assistant.agent.prompts import (
    NOT_FOUND,
    QUESTION_NOW,
    STILL_PROCESSING,
    WEB_FAILED,
    fit_history,
    next_step,
    question_text,
    system_prompt,
    without_roles,
)
from research_assistant.agent.summaries import ask_for_sources
from research_assistant.agent.tools import (
    MAX_QUERY_CHARS,
    MAX_SEARCHES,
    TOOLS,
    AgentRequest,
    State,
    Tool,
    Turn,
    WantedCall,
    found_nothing,
    timed,
)
from research_assistant.agent.web import WebSearch
from research_assistant.agent.which_document import (
    WHICH_ONE,
    documents_to_choose,
    meant_by,
    names_to_tell,
    which_one,
)
from research_assistant.agent.whole_document import asks_about_unnamed
from research_assistant.config import get_settings
from research_assistant.documents.service import readiness
from research_assistant.errors import UserFacingError
from research_assistant.search.service import SearchService
from research_assistant.summaries.service import SummaryService

__all__ = ["Agent", "AgentRequest"]

MAX_QUESTION_CHARS = 4000
MAX_TOOL_CALLS = 6
HISTORY_TOKENS = 1500
EVIDENCE_TOKENS = 3000
# What a model writes before it asks for a tool is short. A longer text is taken for its answer.
SHORT_REPLY_CHARS = 300

BROKEN_REPLY_MESSAGE = (
    "The language model asked for something that could not be understood, twice. Ask again, or "
    "rephrase the question."
)
ONLY_SEARCHES_MESSAGE = (
    "The language model kept asking for more searches instead of answering. Ask again, or "
    "rephrase the question."
)
_BY_NAME = {tool.name: tool for tool in TOOLS}


class Agent:
    def __init__(
        self,
        search: SearchService,
        llm: BaseChatModel | None,
        web: WebSearch | None,
        evidence_threshold: float,
        summaries: SummaryService,
    ) -> None:
        """``web`` is None when no key for the web search is set, ``llm`` when no model is."""
        self._search, self._llm, self._web, self._summaries = search, llm, web, summaries
        self._threshold = evidence_threshold

    def run(self, request: AgentRequest, stopped: threading.Event | None = None) -> Iterator[Event]:
        """Work on a question and tell what happens; the last event is the ``ResultEvent``.

        Closing the iterator stops the work: nothing new is begun, and no more is read from the
        model. A generator can't be closed while another thread runs it, so that other threads
        set ``stopped`` instead, and ``Stopped`` is raised here: at once in a wait for the
        model's limit, and at the next piece while the model writes. While the model still reads
        the prompt nothing comes from it, so that ends only when it begins to write; it could
        only be ended sooner by tearing its connection down from the other thread.

        Raises ``UserFacingError`` when there can be no answer.
        """
        if len(request.question) > MAX_QUESTION_CHARS:
            message = f"A question can have at most {MAX_QUESTION_CHARS:,} characters."
            raise UserFacingError(message, status=422)
        if self._llm is None:
            raise UserFacingError(no_model_message(get_settings()), status=503)
        stopped = stopped or threading.Event()
        turn = self._turn(request, self._llm, stopped)
        events = _GRAPH.stream(
            _first_state(request), {"recursion_limit": 50}, context=turn, stream_mode="custom"
        )
        try:
            # Not "yield from": that would close the graph, which waits for the step that is
            # running, before the step is told to stop.
            for event in events:  # noqa: UP028
                yield event
        finally:
            stopped.set()
            events.close()

    def _turn(self, request: AgentRequest, llm: BaseChatModel, stopped: threading.Event) -> Turn:
        key = secrets.token_hex(6)
        count = make_counter(self._search.count_tokens)
        return Turn(
            request=request,
            llm=llm,
            search=self._search,
            web=self._web,
            summaries=self._summaries,
            threshold=self._threshold,
            key=key,
            count=count,
            evidence=Evidence(
                key, count, lambda hit: self._search.expand_table(request.user_id, hit)
            ),
            patience=Patience(stopped, lambda seconds: get_stream_writer()(WaitingEvent(seconds))),
            stopped=stopped,
        )


def _first_state(request: AgentRequest) -> State:
    documents = readiness(request.user_id, request.document_ids)
    choices = []
    if documents == "ready":
        choices = documents_to_choose(request.user_id, request.document_ids)
    return State(
        documents=documents,
        choices=choices,
        names=names_to_tell(choices),
        steps=[],
        calls=0,
        searches=[],
        web_searched=False,
        web_failed=False,
        wanted=[],
        broken=False,
        sources={},
        reply=None,
        cut_off=False,
        prompt=None,
        uncited=None,
        fixed=None,
    )


# ---- decide --------------------------------------------------------------------------------------


def _decide(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
    """Ask the model: it wants tools, or writes the answer."""
    turn = runtime.context
    tools = _offered(state, turn)
    if found_nothing(state) and not tools and not turn.evidence.web_addresses:
        # Whatever the model wrote, it would have no source.
        return {"fixed": Answer(NOT_FOUND, "not_found", [])}
    unnamed = _summary_of_unnamed(state, turn)
    if unnamed and not _may_know_which_one(state, turn):
        return {"wanted": [unnamed]}
    if not unnamed and (answered := _answer_to_which_one(state, turn)):
        return answered
    messages, sources = state["prompt"] or _prompt(state, turn, tools)
    try:
        with timed(turn.timings, "model"):
            reply = turn.patience.ask(lambda: _stream(state, runtime, tools, messages, sources))
    except (BrokenToolCall, UserFacingError) as error:
        if state["uncited"] is not None and not turn.spoke.is_set():
            reply = state["uncited"]  # it is there, and better than an error
        elif isinstance(error, UserFacingError):
            raise
        else:
            return {"wanted": [unnamed]} if unnamed else _broken(state, {"wanted": []})
    wanted = [WantedCall(call["name"], call["args"]) for call in reply.tool_calls]
    if unnamed:  # the model may know from the chat which document is meant, and nothing else
        return {"wanted": wanted if _names_one_document(wanted) else [unnamed]}
    wanted += [WantedCall(call["name"] or "", None) for call in reply.invalid_tool_calls]
    if wanted and (state["calls"] == MAX_TOOL_CALLS or state["prompt"] is not None):
        return _broken(state, {"wanted": []})
    if any(call.arguments is None or call.name not in _BY_NAME for call in wanted):
        return _broken(state, {"wanted": wanted})
    names = [tool.name for tool in tools]
    if not wanted and not state["searches"] and "search_documents" in names:
        if says_not_found(reply.text):  # it can't know: nobody has looked yet
            query = _question_with_the_last_one(turn.request)
            wanted = [WantedCall("search_documents", {"query": query})]
    update: dict[str, Any] = {"wanted": wanted}
    if _is_first_comparison(state) and not turn.spoke.is_set():
        checked = clean(reply.text, set(sources), set())
        if not checked.used:
            prompt = ask_for_sources(messages, checked.text, turn.count)
            return {**update, "uncited": reply, "prompt": (prompt, sources)}
    if state["uncited"] is not None and not reply.text.strip():
        reply = state["uncited"]
    if not wanted:
        update |= {"reply": reply.text, "sources": sources, "cut_off": was_cut_off(reply)}
    return update


def _summary_of_unnamed(state: State, turn: Turn) -> WantedCall | None:
    """What to do when the whole question is a request about one document, without its name: the
    tool finds the only document there is, or asks which one is meant."""
    if state["steps"] or not state["names"]:
        return None
    if not asks_about_unnamed(turn.request.question, is_first=not _was_answered(turn)):
        return None
    return WantedCall("summarize_documents", {"names": []})


def _was_answered(turn: Turn) -> bool:
    """Whether anything has been answered in the chat. A reply can have failed, and to ask back is
    no answer."""
    return any(
        isinstance(message, AIMessage)
        and message.text != STILL_PROCESSING
        and not message.text.startswith(WHICH_ONE)
        for message in turn.request.history
    )


def _answer_to_which_one(state: State, turn: Turn) -> dict[str, Any] | None:
    """What to do when the person was asked which document they mean, and says it: go on as if the
    name had been in their request. When it fits several of them, or one that has gone since, they
    are asked again. They can say it once more when the document was still processed."""
    said = [message.text for message in turn.request.history if isinstance(message, AIMessage)]
    said = [text for text in said if text != STILL_PROCESSING]
    if state["steps"] or not said:
        return None
    choices = state["choices"]
    meant = meant_by(turn.request.question, said[-1], choices) if choices else None
    if meant is None:
        return None
    if len(meant) == 1:
        return {"wanted": [WantedCall("summarize_documents", {"names": [meant[0].filename]})]}
    return {"fixed": Answer(which_one(meant or choices), "not_found", [])}


def _may_know_which_one(state: State, turn: Turn) -> bool:
    """Whether the model may know from the chat which document is meant. It hears only of those
    that are ready, so it would take one of them for one that is still processed."""
    choices = state["choices"]
    are_ready = all(document.is_ready for document in choices)
    return _was_answered(turn) and len(choices) > 1 and are_ready


def _names_one_document(wanted: list[WantedCall]) -> bool:
    if [call.name for call in wanted] != ["summarize_documents"]:
        return False
    arguments = wanted[0].arguments
    if arguments is None or not _BY_NAME["summarize_documents"].fits(arguments):
        return False
    return len([name for name in arguments["names"] if name.strip()]) == 1


def _is_first_comparison(state: State) -> bool:
    return state["prompt"] is not None and state["uncited"] is None


def _offered(state: State, turn: Turn) -> list[Tool]:
    if state["calls"] == MAX_TOOL_CALLS or state["prompt"] is not None:
        return []
    return [tool for tool in TOOLS if tool.is_offered(state, turn)]


def _broken(state: State, update: dict[str, Any]) -> dict[str, Any]:
    """A reply that can't be used. The model gets one more try for a question, not two."""
    if state["broken"]:
        no_tool_left = state["calls"] == MAX_TOOL_CALLS
        message = ONLY_SEARCHES_MESSAGE if no_tool_left else BROKEN_REPLY_MESSAGE
        raise UserFacingError(message, status=502)
    return {**update, "broken": True}


def _question_with_the_last_one(request: AgentRequest) -> str:
    """What to search for when the model did not say it: "And at F4?" means nothing alone."""
    typed = [message.text for message in request.history if isinstance(message, HumanMessage)]
    last = " ".join(typed[-1].split())[: MAX_QUERY_CHARS // 2] if typed else ""
    return f"{last} {request.question}".strip()


def _prompt(
    state: State, turn: Turn, tools: list[Tool]
) -> tuple[list[BaseMessage], dict[int, Source]]:
    """What the model reads, and the sources in it by number. Everything together, with the
    answer, fits the window of a local model: Ollama would cut a longer prompt without a word."""
    request, count = turn.request, turn.count
    web = request.web_enabled and turn.web is not None
    names = state["names"]
    system = SystemMessage(system_prompt(state["documents"], web=web, key=turn.key, names=names))
    ask = partial(question_text, request.question, state["documents"], can_summarize=bool(names))
    steps = state["steps"]

    room = OLLAMA_CONTEXT_TOKENS - OLLAMA_ANSWER_TOKENS - FORMAT_TOKENS - count(ask())
    room -= sum(_tokens(message, turn) for message in (system, *steps))
    room -= count(json.dumps([tool.spec for tool in tools]))
    history_room = max(0, min(HISTORY_TOKENS, room - EVIDENCE_TOKENS))
    if earlier := fit_history(request.history, history_room, count, turn.key):
        room -= count(earlier + QUESTION_NOW)
    question = HumanMessage(ask(earlier=earlier))
    if not steps:
        return [system, question], {}
    # All sources stand once, in the newest result, so that no call reads any of them twice.
    selection = turn.evidence.select(min(EVIDENCE_TOKENS, room))
    offered = [tool.name for tool in tools]
    step = next_step(
        sources=bool(selection.sources),
        searched=bool(state["searches"]),
        searches_left=MAX_SEARCHES - len(state["searches"]) if "search_documents" in offered else 0,
        web="web_search" in offered,
    )
    *before, last = steps
    text = "\n\n".join(part for part in (last.text, selection.text, step) if part)
    last = last.model_copy(update={"content": text})
    return [system, question, *before, last], selection.sources


def _tokens(message: BaseMessage, turn: Turn) -> int:
    calls = message.tool_calls if isinstance(message, AIMessage) else []
    return turn.count(message.text) + (turn.count(json.dumps(calls)) if calls else 0)


def _stream(
    state: State,
    runtime: Runtime[Turn],
    tools: list[Tool],
    messages: list[BaseMessage],
    sources: dict[int, Source],
) -> AIMessage:
    """Read one reply of the model and pass its words on while they come."""
    turn = runtime.context
    model = turn.llm.bind_tools([tool.spec for tool in tools]) if tools else turn.llm
    words = _words(state, runtime, tools, sources)
    whole: AIMessageChunk | None = None
    # Closing it ends the connection to the model, so that it does not write on for nobody.
    with closing(model.stream(messages)) as chunks:  # type: ignore[type-var]
        for chunk in chunks:
            if turn.stopped.is_set():
                raise Stopped
            assert isinstance(chunk, AIMessageChunk)
            whole = chunk if whole is None else whole + chunk
            if whole.tool_call_chunks:
                words = None  # it is not the answer
            if words is not None:
                words.feed(chunk.text)
    if words is not None:
        words.close()
    assert whole is not None  # a model that says nothing at all raises an error
    return whole


def _words(
    state: State, runtime: Runtime[Turn], tools: list[Tool], sources: dict[int, Source]
) -> AnswerStream | None:
    """Where the words of the next reply go while it is written. None: they only come with the
    result, because nobody has looked into the documents yet, or because words of another reply
    were passed on. Two replies in one text could change what each other means as Markdown.

    The words of a comparison wait for the first source: without one it is asked for again."""
    turn = runtime.context
    can_search = any(tool.name == "search_documents" for tool in tools)
    if turn.spoke.is_set() or (can_search and not state["searches"]):
        return None

    def pass_on(text: str) -> None:
        turn.spoke.set()
        _send(runtime, TokenEvent(text))

    only_weak = found_nothing(state)
    needs_source = only_weak or _is_first_comparison(state)
    after = None if needs_source else SHORT_REPLY_CHARS if tools else 0
    addresses = turn.evidence.web_addresses
    return AnswerStream(pass_on, set(sources), addresses, only_weak=only_weak, after=after)


def _send(runtime: Runtime[Turn], event: Event) -> None:
    runtime.stream_writer(event)


# ---- run_tools -----------------------------------------------------------------------------------


def _run_tools(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
    """Run what the model asked for, one after the other, up to the limit for a question."""
    turn = runtime.context
    after = State(**state)
    for wanted in state["wanted"]:
        if turn.stopped.is_set():
            raise Stopped
        if after["calls"] == MAX_TOOL_CALLS or after["fixed"] or after["prompt"]:
            break
        note, changes = _run(after, runtime, wanted)
        after["steps"] = [*after["steps"], *_step(after["calls"], wanted, note)]
        after["calls"] += 1
        after.update(changes)  # type: ignore[typeddict-item]
    after["wanted"] = []
    return dict(after)


def _run(state: State, runtime: Runtime[Turn], wanted: WantedCall) -> tuple[str, dict[str, Any]]:
    """What the model is told, and what changes in the state. A call that can't be run is an
    answer to the model like any other."""
    turn = runtime.context
    tool = _BY_NAME.get(wanted.name)
    if tool is None or not tool.is_offered(state, turn):
        return "Failed: this tool is not available.", {}
    if not tool.fits(wanted.arguments):
        names = ", ".join(tool.arguments) or "none"
        return f"Failed: wrong arguments. This tool takes: {names}.", {}
    _send(runtime, ToolEvent(tool.name, "started"))
    outcome = tool.run(state, turn, wanted.arguments or {})
    _send(runtime, ToolEvent(tool.name, "finished"))
    return outcome


def _step(number: int, wanted: WantedCall, note: str) -> list[BaseMessage]:
    """The call and its result, for the next prompt. What the model wrote is kept short."""
    name = re.sub(r"\W", "", wanted.name)[:40] or "unknown"
    arguments = {
        re.sub(r"\W", "", key)[:40]: without_roles(str(value))[:300]
        for key, value in list((wanted.arguments or {}).items())[:3]
    }
    identity = f"call_{number + 1}"
    return [
        AIMessage("", tool_calls=[{"name": name, "args": arguments, "id": identity}]),
        ToolMessage(note, tool_call_id=identity, name=name),
    ]


# ---- finish --------------------------------------------------------------------------------------


def _finish(state: State, runtime: Runtime[Turn]) -> dict[str, Any]:
    """Check the answer and send it with its sources and its label."""
    turn = runtime.context
    turn.timings["total"] = round(1000 * (time.perf_counter() - turn.started))
    if state["fixed"] is not None:
        answer = state["fixed"]
    else:
        answer = finish(
            state["reply"] or "",
            state["sources"],
            turn.evidence.web_addresses,
            only_weak=found_nothing(state),
        )
        if not answer.text:
            raise UserFacingError(EMPTY_ANSWER_MESSAGE, status=502)
    text = answer.text
    label = answer.label
    if state["prompt"] is not None and label == "general":
        label = "documents"  # a comparison is made from them alone, also when it names no source
    if state["cut_off"] and answer.label != "not_found":
        text += CUT_OFF_NOTE
    if state["web_failed"] and text == NOT_FOUND:
        text += f"\n\n{WEB_FAILED}"
    result = AgentResult(text, label, answer.sources, [], turn.timings)
    _send(runtime, ResultEvent(result))
    return {}


# ---- the graph -----------------------------------------------------------------------------------


def _after_decide(state: State) -> str:
    if state["fixed"] is not None or state["reply"] is not None:
        return "finish"
    return "run_tools" if state["wanted"] else "decide"  # again: the reply could not be read


def _after_tools(state: State) -> str:
    return "decide" if state["fixed"] is None else "finish"


def _build() -> Any:
    graph = StateGraph(State, context_schema=Turn)
    graph.add_node("decide", _decide)
    graph.add_node("run_tools", _run_tools)
    graph.add_node("finish", _finish)
    graph.add_edge(START, "decide")
    graph.add_conditional_edges("decide", _after_decide, ["decide", "run_tools", "finish"])
    graph.add_conditional_edges("run_tools", _after_tools, ["decide", "finish"])
    graph.add_edge("finish", END)
    return graph.compile()


_GRAPH = _build()
