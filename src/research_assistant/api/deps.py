"""Things the routes need. Slow ones are made once per process; tests replace them with
``app.dependency_overrides``."""

import logging
import threading
from collections.abc import Callable
from functools import lru_cache, partial
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.language_models import BaseChatModel
from qdrant_client import QdrantClient

from research_assistant.agent.graph import Agent
from research_assistant.agent.llm import make_llm
from research_assistant.agent.web import WebSearch
from research_assistant.api.database import database_ready
from research_assistant.auth.tokens import InvalidToken, read_token
from research_assistant.config import get_settings
from research_assistant.db.models import User
from research_assistant.db.session import session_scope
from research_assistant.documents.service import DocumentService
from research_assistant.documents.storage import FileStore
from research_assistant.errors import safe_reason, unauthorized
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex
from research_assistant.search.qdrant import make_qdrant_client
from research_assistant.search.reranker import Reranker
from research_assistant.search.service import SearchService
from research_assistant.summaries.service import SummaryService

logger = logging.getLogger(__name__)


@lru_cache
def get_qdrant() -> QdrantClient:
    return make_qdrant_client(get_settings().qdrant_url)


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    return Embedder(settings.embed_model, settings.models_dir)


class AttemptFailed(Exception):
    """Making something failed in the attempt this request waited for. Each waiting request
    raises its own error, with the attempt's error as ``cause``: one exception object raised in
    several threads at once would have its traceback overwritten by each."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(type(cause).__name__)
        self.cause = cause


class _Attempt:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: BaseException | None = None


class _Shared[Made]:
    """Something made once per process, on first use. A failed attempt is not remembered: the
    next call tries again.

    Requests that arrive while an attempt runs wait for that attempt and share its result: with
    a service failing slowly, they do not queue up to try one after the other.
    """

    def __init__(self, make: Callable[[], Made], failing: str, back: str) -> None:
        self._make = make
        self._failing, self._back = failing, back  # what the log says
        self._guard = threading.Lock()
        self._made: Made | None = None
        self._attempt: _Attempt | None = None
        self._reported: str | None = None  # what the log last said about it being unavailable

    def _report(self, error: BaseException | None) -> None:
        """Say in the log, once, why it cannot be made, and when it can again."""
        reason = None if error is None else safe_reason(error)
        if reason == self._reported:
            return
        self._reported = reason
        if reason is None:
            logger.warning(self._back)
        else:
            logger.warning("%s: %s", self._failing, reason)

    def get(self) -> Made:
        with self._guard:
            if self._made is not None:
                return self._made
            attempt = self._attempt
            leader = attempt is None
            if attempt is None:
                attempt = self._attempt = _Attempt()
        if leader:
            try:
                made = self._make()
                with self._guard:
                    self._made = made
                self._report(None)
            except BaseException as error:
                attempt.error = error
                self._report(error)
            finally:
                with self._guard:
                    self._attempt = None
                attempt.done.set()
        else:
            attempt.done.wait()
        if attempt.error is not None:
            if leader:
                raise attempt.error
            raise AttemptFailed(attempt.error) from attempt.error
        with self._guard:
            current = self._made
        if current is None:  # reset() ran between the attempt and here
            raise AttemptFailed(RuntimeError("it was reset"))
        return current

    def reset(self) -> None:
        with self._guard:
            self._made, self._reported = None, None


def _make_index() -> ChunkIndex:
    made = ChunkIndex(get_qdrant(), get_embedder(), get_settings().chunker)
    made.ensure()
    return made


def _make_reranker() -> Reranker:
    settings = get_settings()
    return Reranker(settings.rerank_model, settings.models_dir)


_index = _Shared(
    _make_index, "The search index cannot be set up", "The search index is available again"
)
_reranker = _Shared(
    _make_reranker,
    "The reranking model cannot be loaded",
    "The reranking model is available again",
)


def get_index() -> ChunkIndex:
    """The chunk index. It is set up on first use, so the API can start while Qdrant is down
    and still work once Qdrant is back. Raises while Qdrant cannot be reached."""
    return _index.get()


def get_reranker() -> Reranker:
    """The reranking model, loaded on first use. Raises while it is missing and cannot be
    downloaded."""
    return _reranker.get()


class _RerankerWhenNeeded:
    """Loads the model at the first scoring, so that a search that needs none works without."""

    def __init__(self, load: Callable[[], Reranker]) -> None:
        self._load = load

    def score(self, query: str, texts: list[str]) -> list[float]:
        return self._load().score(query, texts)


def get_llm() -> BaseChatModel | None:
    """The chat model, or None when none is set up. Asked again each time until one works."""
    return make_llm(get_settings())


def get_web_search() -> WebSearch | None:
    """The web search, or None when no key for it is set."""
    key = get_settings().tavily_api_key
    return None if key is None else WebSearch(key)


def get_file_store() -> FileStore:
    return FileStore(get_settings().files_dir)


def get_search_service(
    request: Request, index: Annotated[ChunkIndex, Depends(get_index)]
) -> SearchService:
    load = partial(provide, request.app, get_reranker)
    return SearchService(index, _RerankerWhenNeeded(load))


def get_agent(
    search: Annotated[SearchService, Depends(get_search_service)],
    llm: Annotated[BaseChatModel | None, Depends(get_llm)],
    web: Annotated[WebSearch | None, Depends(get_web_search)],
    index: Annotated[ChunkIndex, Depends(get_index)],
) -> Agent:
    settings = get_settings()
    return Agent(search, llm, web, settings.evidence_threshold, SummaryService(index, settings))


def get_document_service(store: Annotated[FileStore, Depends(get_file_store)]) -> DocumentService:
    """Needs neither the index nor the embedder: the worker does the processing."""
    return DocumentService(store, get_settings())


_bearer = HTTPBearer(auto_error=False)


def current_user(
    _: Annotated[None, Depends(database_ready)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    """The person making the request, from the sign-in token. The user's ID comes from nowhere
    else: not from the request body, not from the model. It runs after ``database_ready``, so a
    database that is down gives 503 and not 401."""
    if credentials is None:
        raise unauthorized("Sign in to continue.")
    try:
        user_id = read_token(credentials.credentials)
    except InvalidToken:
        raise unauthorized("Your sign-in has ended. Sign in again.") from None
    with session_scope() as session:
        user = session.get(User, user_id)
    if user is None:  # the account was removed after the token was made
        raise unauthorized("Your sign-in has ended. Sign in again.")
    return user


CurrentUser = Annotated[User, Depends(current_user)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
Searcher = Annotated[SearchService, Depends(get_search_service)]
AgentDep = Annotated[Agent, Depends(get_agent)]
ChatModel = Annotated[BaseChatModel | None, Depends(get_llm)]
Qdrant = Annotated[QdrantClient, Depends(get_qdrant)]


def provide(app: FastAPI, dependency: Any) -> Any:
    """Call a dependency that takes no arguments the way a request would, honouring overrides."""
    return app.dependency_overrides.get(dependency, dependency)()


def reset() -> None:
    """Forget everything made so far. For tests."""
    get_qdrant.cache_clear()
    get_embedder.cache_clear()
    _index.reset()
    _reranker.reset()
