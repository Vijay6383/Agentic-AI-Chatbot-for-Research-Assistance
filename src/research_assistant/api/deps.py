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
from research_assistant.errors import unauthorized
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex
from research_assistant.search.qdrant import make_qdrant_client
from research_assistant.search.service import SearchService

logger = logging.getLogger(__name__)


@lru_cache
def get_qdrant() -> QdrantClient:
    return make_qdrant_client(get_settings().qdrant_url)


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    return Embedder(settings.embed_model, settings.models_dir)


_index_lock = threading.Lock()
_index: ChunkIndex | None = None
_index_ready = False


def get_index() -> ChunkIndex:
    """The chunk index. It is set up on first use, so the API can start while Qdrant is down
    and still work once Qdrant is back. Raises while Qdrant cannot be reached."""
    global _index, _index_ready
    with _index_lock:
        if _index is None:
            _index = ChunkIndex(get_qdrant(), get_embedder(), get_settings().chunker)
        if not _index_ready:
            _index.ensure()
            _index_ready = True
        return _index


def get_llm() -> BaseChatModel | None:
    """The chat model, or None when none is set up. Asked again each time until one works."""
    return make_llm(get_settings())


def get_file_store() -> FileStore:
    return FileStore(get_settings().files_dir)


def get_search_service(index: Annotated[ChunkIndex, Depends(get_index)]) -> SearchService:
    return SearchService(index)


def get_document_service(
    index: Annotated[ChunkIndex, Depends(get_index)],
    store: Annotated[FileStore, Depends(get_file_store)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
) -> DocumentService:
    return DocumentService(store, index, embedder, get_settings())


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
    global _index, _index_ready
    get_qdrant.cache_clear()
    get_embedder.cache_clear()
    with _index_lock:
        _index, _index_ready = None, False
