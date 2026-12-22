"""Things the routes need. Slow ones are made once per process; tests replace them with
``app.dependency_overrides``."""

import logging
import threading
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.language_models import BaseChatModel
from qdrant_client import QdrantClient

from research_assistant.agent.llm import make_llm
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

logger = logging.getLogger(__name__)


@lru_cache
def get_qdrant() -> QdrantClient:
    return make_qdrant_client(get_settings().qdrant_url)


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    return Embedder(settings.embed_model, settings.models_dir)


@lru_cache
def get_reranker() -> Reranker:
    settings = get_settings()
    return Reranker(settings.rerank_model, settings.models_dir)


class IndexUnavailable(Exception):
    """Setting the index up failed in the attempt this request waited for. Each waiting request
    raises its own error, with the attempt's error as ``cause``: one exception object raised in
    several threads at once would have its traceback overwritten by each."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(type(cause).__name__)
        self.cause = cause


class _Attempt:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: BaseException | None = None


_index_guard = threading.Lock()
_index: ChunkIndex | None = None
_attempt: _Attempt | None = None
_reported: str | None = None  # what the log last said about the index being unavailable


def _report(error: BaseException | None) -> None:
    """Say in the log, once, why the index cannot be set up, and when it can again."""
    global _reported
    reason = None if error is None else safe_reason(error)
    if reason == _reported:
        return
    _reported = reason
    if reason is None:
        logger.warning("The search index is available again")
    else:
        logger.warning("The search index cannot be set up: %s", reason)


def get_index() -> ChunkIndex:
    """The chunk index. It is set up on first use, so the API can start while Qdrant is down
    and still work once Qdrant is back. Raises while Qdrant cannot be reached.

    Requests that arrive while an attempt runs wait for that attempt and share its result: with
    Qdrant failing slowly, they do not queue up to try one after the other.
    """
    global _index, _attempt
    with _index_guard:
        if _index is not None:
            return _index
        attempt = _attempt
        leader = attempt is None
        if attempt is None:
            attempt = _attempt = _Attempt()
    if leader:
        try:
            made = ChunkIndex(get_qdrant(), get_embedder(), get_settings().chunker)
            made.ensure()
            with _index_guard:
                _index = made
            _report(None)
        except BaseException as error:
            attempt.error = error
            _report(error)
        finally:
            with _index_guard:
                _attempt = None
            attempt.done.set()
    else:
        attempt.done.wait()
    if attempt.error is not None:
        if leader:
            raise attempt.error
        raise IndexUnavailable(attempt.error) from attempt.error
    with _index_guard:
        current = _index
    if current is None:  # reset() ran between the attempt and here
        raise IndexUnavailable(RuntimeError("the index was reset"))
    return current


def get_llm() -> BaseChatModel | None:
    """The chat model, or None when none is set up. Asked again each time until one works."""
    return make_llm(get_settings())


def get_file_store() -> FileStore:
    return FileStore(get_settings().files_dir)


def get_search_service(
    index: Annotated[ChunkIndex, Depends(get_index)],
    reranker: Annotated[Reranker, Depends(get_reranker)],
) -> SearchService:
    return SearchService(index, reranker)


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
ChatModel = Annotated[BaseChatModel | None, Depends(get_llm)]
Qdrant = Annotated[QdrantClient, Depends(get_qdrant)]


def provide(app: FastAPI, dependency: Any) -> Any:
    """Call a dependency that takes no arguments the way a request would, honouring overrides."""
    return app.dependency_overrides.get(dependency, dependency)()


def reset() -> None:
    """Forget everything made so far. For tests."""
    global _index, _reported
    get_qdrant.cache_clear()
    get_embedder.cache_clear()
    get_reranker.cache_clear()
    with _index_guard:
        _index, _reported = None, None
