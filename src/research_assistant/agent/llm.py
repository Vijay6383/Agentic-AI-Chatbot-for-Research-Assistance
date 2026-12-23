"""The chat language model: Groq or a local Ollama, plus a scripted stand-in for tests."""

import base64
import hashlib
import http.client
import json
import logging
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from typing import Any
from urllib.parse import unquote, urlsplit

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from pydantic import ConfigDict, Field, PrivateAttr

from research_assistant.agent.prompts import QUESTION_NOW, SEARCH_FIRST, SEARCH_OR_SUMMARIZE
from research_assistant.config import Settings, get_settings, redact_url

logger = logging.getLogger(__name__)

# The first question after a start can be slow: loading a local model from disk took over a
# minute on a plain disk, and the first answer another half minute.
OLLAMA_TIMEOUT_SECONDS = 180
GROQ_TIMEOUT_SECONDS = 60
OLLAMA_CHECK_SECONDS = 2
# Ollama's own default window can silently cut a long prompt; this one holds six sources.
OLLAMA_CONTEXT_TOKENS = 8192
# What a model's own format adds around the messages and the tools, and the last instruction.
FORMAT_TOKENS = 350
OLLAMA_KEEP_ALIVE = "24h"
# The longest answer. Part of Ollama's window is kept free for it. What a Groq model thinks before
# it answers counts too, so it gets more.
OLLAMA_ANSWER_TOKENS = 1000
GROQ_ANSWER_TOKENS = 1500


def model_name(settings: Settings) -> str:
    """The name of the configured model, whether it works or not."""
    provider = settings.resolved_provider()
    names = {"groq": settings.groq_model, "ollama": settings.ollama_model}
    return names.get(provider, provider)


def no_model_message(settings: Settings) -> str:
    """What to do when no model works, naming only what ``LLM_PROVIDER`` allows."""
    intro = "No language model is set up, so questions can't be answered yet. "
    groq = "Put a GROQ_API_KEY in the .env file and restart the app."
    ollama = (
        f"Start Ollama and run `ollama pull {settings.ollama_model}` "
        f"(Ollama must answer at {redact_url(settings.ollama_base_url)}); no restart is needed."
    )
    if settings.llm_provider == "groq":
        return intro + "LLM_PROVIDER is 'groq'. " + groq
    if settings.llm_provider == "ollama":
        return intro + "LLM_PROVIDER is 'ollama'. " + ollama
    return intro + f"Either: {groq} Or: {ollama}"


DEFAULT_SCRIPTED_ANSWER = "The documents answer this question [1]."


class ScriptedLLM(BaseChatModel):
    """A model that gives the answers it was given, in order, for tests and the Docker smoke test.

    An answer is a text, a message (which can ask for tools), a list of pieces for a stream, or
    an exception, which is raised; it can also be one of the pieces. The last answer repeats when
    they run out. With no answers it says one sentence that cites [1].

    With ``search_first`` (always when it was given no answers) it first asks for a search with
    the question, when it is offered one and has no result yet.

    Every prompt is kept in ``calls``, and the names of the tools it was offered in ``offered``.
    Refused unless ``app_env`` is "test".
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    responses: list[Any]
    search_first: bool = False
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    offered: list[list[str]] = Field(default_factory=list)
    _position: int = PrivateAttr(default=0)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def __init__(self, responses: list[Any] | None = None, search_first: bool = False) -> None:
        if get_settings().app_env != "test":
            raise RuntimeError("ScriptedLLM can only be used when APP_ENV is 'test'")
        super().__init__(
            responses=list(responses or [DEFAULT_SCRIPTED_ANSWER]),
            search_first=search_first or not responses,
        )

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        whole = AIMessageChunk(content="")
        for piece in self._pieces(messages, kwargs.get("tools") or []):
            whole += piece
        message = AIMessage(
            whole.content,
            tool_calls=whole.tool_calls,
            invalid_tool_calls=whole.invalid_tool_calls,
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for piece in self._pieces(messages, kwargs.get("tools") or []):
            yield ChatGenerationChunk(message=piece)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[LanguageModelInput, Any]:
        return self.bind(tools=tools, **kwargs)

    def _pieces(
        self, messages: list[BaseMessage], tools: list[dict[str, Any]]
    ) -> Iterator[AIMessageChunk]:
        """The next answer, in pieces."""
        offered = [tool["function"]["name"] for tool in tools]
        with self._lock:
            self.calls.append(list(messages))
            self.offered.append(offered)
            response: Any = self._search(messages) if "search_documents" in offered else None
            if response is None:
                response = self.responses[min(self._position, len(self.responses) - 1)]
                self._position += 1
        if isinstance(response, str):
            response = re.findall(r"\S*\s*", response)[:-1] or [response]
        for piece in response if isinstance(response, list) else [response]:
            if isinstance(piece, BaseException):
                raise piece
            yield AIMessageChunk(content=piece) if isinstance(piece, str) else _as_chunk(piece)

    def _search(self, messages: list[BaseMessage]) -> AIMessage | None:
        if not self.search_first or any(isinstance(m, ToolMessage) for m in messages):
            return None
        last = [m for m in messages if isinstance(m, HumanMessage)][-1]
        question = str(last.content).split(QUESTION_NOW)[-1]
        question = question.removesuffix(SEARCH_FIRST).removesuffix(SEARCH_OR_SUMMARIZE)
        search = {"name": "search_documents", "args": {"query": question}, "id": "search-1"}
        return AIMessage("", tool_calls=[search])


def _as_chunk(message: AIMessage) -> AIMessageChunk:
    """The message as a model streams it: the arguments of a tool are still a text."""
    calls = [{**call, "args": json.dumps(call["args"])} for call in message.tool_calls]
    calls += [dict(call) for call in message.invalid_tool_calls]
    chunks = [
        {"name": call["name"], "args": call["args"], "id": call["id"], "index": index}
        for index, call in enumerate(calls)
    ]
    return AIMessageChunk(
        content=message.content,
        tool_call_chunks=chunks,
        response_metadata=message.response_metadata,
    )


_working_ollama: dict[tuple[str, str], BaseChatModel] = {}
_ollama_lock = threading.Lock()
# One Groq client per model and key. The key itself is not stored as a dictionary key (or shown
# anywhere); only a hash of it is.
_groq_models: dict[tuple[str, str], BaseChatModel] = {}
_groq_lock = threading.Lock()


def make_llm(settings: Settings) -> BaseChatModel | None:
    """The configured model, or None when nothing is set up.

    Groq needs a key. Ollama must answer within two seconds and have the model. A working
    Ollama model is kept, a missing one is not, so fixing the setup needs no restart.
    """
    provider = settings.resolved_provider()
    if provider == "scripted":
        return ScriptedLLM()
    if provider == "groq":
        return _make_groq(settings)
    return _make_ollama(settings)


def _make_groq(settings: Settings) -> BaseChatModel | None:
    if settings.groq_api_key is None:
        return None
    key = settings.groq_api_key.get_secret_value()
    cache_key = (settings.groq_model, hashlib.sha256(key.encode()).hexdigest())
    with _groq_lock:
        if cache_key not in _groq_models:
            options: dict[str, Any] = {}
            if "gpt-oss" in settings.groq_model:  # other models may refuse the setting
                options["reasoning_effort"] = "low"
            _groq_models[cache_key] = ChatGroq(
                model=settings.groq_model,
                api_key=settings.groq_api_key,
                timeout=GROQ_TIMEOUT_SECONDS,
                max_retries=0,  # the agent waits itself, and tells the person
                max_tokens=GROQ_ANSWER_TOKENS,
                **options,
            )
        return _groq_models[cache_key]


def _make_ollama(settings: Settings) -> BaseChatModel | None:
    key = (settings.ollama_base_url, settings.ollama_model)
    with _ollama_lock:
        if key in _working_ollama:
            return _working_ollama[key]
        if not _ollama_has_model(settings.ollama_base_url, settings.ollama_model):
            return None
        model = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            reasoning=False,
            num_ctx=OLLAMA_CONTEXT_TOKENS,
            num_predict=OLLAMA_ANSWER_TOKENS,
            keep_alive=OLLAMA_KEEP_ALIVE,
            client_kwargs={"timeout": OLLAMA_TIMEOUT_SECONDS},
        )
        _working_ollama[key] = model
        return model


def _ollama_has_model(base_url: str, model: str) -> bool:
    """Whether Ollama answers (within two seconds) and has the model.

    Any reply that is not a list of models, such as ``{"models": null}``, means no model.
    """
    try:
        # urllib does not take a login from the address: send it as a header instead.
        request = urllib.request.Request(redact_url(base_url).rstrip("/") + "/api/tags")
        parts = urlsplit(base_url)
        if parts.username is not None:
            login = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
            request.add_header(
                "Authorization", "Basic " + base64.b64encode(login.encode()).decode()
            )
        with urllib.request.urlopen(request, timeout=OLLAMA_CHECK_SECONDS) as response:
            listed = json.load(response)
    except (OSError, ValueError, urllib.error.URLError, http.client.HTTPException):
        return False
    entries = listed.get("models") if isinstance(listed, dict) else None
    if not isinstance(entries, list):
        return False
    names = {
        name
        for entry in entries
        if isinstance(entry, dict) and isinstance(name := entry.get("name"), str)
    }
    return model in names or (":" not in model and f"{model}:latest" in names)


def model_still_available(settings: Settings) -> bool:
    """Ask the provider now, for the health check. With Ollama, a model that was working but
    is gone (Ollama stopped, or the model removed) is forgotten, so the next question asks again.
    Groq and the scripted model have nothing to ask: they are as available as they were made."""
    if settings.resolved_provider() != "ollama":
        return True
    key = (settings.ollama_base_url, settings.ollama_model)
    available = _ollama_has_model(*key)
    if not available:
        with _ollama_lock:
            _working_ollama.pop(key, None)
    return available


def warm_up_in_background(model: BaseChatModel) -> threading.Thread:
    """Ask the model one short question on another thread, so it is loaded when needed.

    A failure is logged and changes nothing else.
    """

    def warm_up() -> None:
        try:
            model.invoke("Reply with the word ready.")
        except Exception:
            logger.warning("Warming up the language model failed", exc_info=True)

    thread = threading.Thread(target=warm_up, name="llm-warm-up", daemon=True)
    thread.start()
    return thread
