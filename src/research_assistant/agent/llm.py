"""The chat language model: Groq or a local Ollama, plus a scripted stand-in for tests."""

import base64
import hashlib
import http.client
import json
import logging
import threading
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import unquote, urlsplit

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from pydantic import ConfigDict, Field, PrivateAttr

from research_assistant.config import Settings, get_settings, redact_url

logger = logging.getLogger(__name__)

# The first question after a start can be slow: loading a local model from disk took over a
# minute on a plain disk, and the first answer another half minute.
OLLAMA_TIMEOUT_SECONDS = 180
GROQ_TIMEOUT_SECONDS = 60
OLLAMA_CHECK_SECONDS = 2
# Ollama's own default window can silently cut a long prompt; this one holds six sources.
OLLAMA_CONTEXT_TOKENS = 8192
OLLAMA_KEEP_ALIVE = "24h"

DEFAULT_SCRIPTED_ANSWER = "The documents answer this question [1]."


class ScriptedLLM(BaseChatModel):
    """A model that gives the answers it was given, in order, for tests and the Docker smoke test.

    The last answer repeats when they run out; an answer that is an exception is raised.
    With no answers it says one sentence that cites [1]. Every prompt is kept in ``calls``.
    Refused unless ``app_env`` is "test".
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    responses: list[Any]
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    _position: int = PrivateAttr(default=0)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def __init__(self, responses: list[str | BaseException] | None = None, **kwargs: Any) -> None:
        if get_settings().app_env != "test":
            raise RuntimeError("ScriptedLLM can only be used when APP_ENV is 'test'")
        super().__init__(responses=list(responses or [DEFAULT_SCRIPTED_ANSWER]), **kwargs)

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
        with self._lock:
            self.calls.append(list(messages))
            response = self.responses[min(self._position, len(self.responses) - 1)]
            self._position += 1
        if isinstance(response, BaseException):
            raise response
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response))])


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
