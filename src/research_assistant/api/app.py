"""The web API."""

import http
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy.exc import OperationalError
from starlette.exceptions import HTTPException as StarletteHTTPException

from research_assistant.agent.llm import warm_up_in_background
from research_assistant.api.database import DatabaseSetup, database_ready, is_connection_failure
from research_assistant.api.deps import (
    AttemptFailed,
    get_index,
    get_llm,
    get_reranker,
    provide,
)
from research_assistant.api.routes import auth, chats, documents, health, search
from research_assistant.api.schemas import ErrorOut
from research_assistant.auth.passwords import dummy_hash
from research_assistant.auth.tokens import SecretTooShort, signing_secret
from research_assistant.config import get_settings, settings_or_exit
from research_assistant.errors import UserFacingError, safe_reason

logger = logging.getLogger(__name__)

# There is no HTTPS and registration is open, so the API listens on this computer only.
HOST = "127.0.0.1"
PORT = 8000


def _start(app: FastAPI) -> None:
    dummy_hash()  # made now, so the first unknown email does not cost two hashes
    try:
        app.state.database.ensure()
    except Exception as error:
        if not is_connection_failure(error):  # a migration that really fails stops the start
            logger.exception("Setting up the database failed")
            raise
        logger.warning("The database is not usable at start. It is set up on first use.")
    try:
        provide(app, get_index)
    except Exception as error:  # Qdrant down: the index is set up when it is used
        logger.warning(
            "The search index is not available yet (%s). The API starts anyway and sets "
            "the index up when Qdrant is reachable.",
            safe_reason(error),
        )
    try:
        provide(app, get_reranker)  # loaded now, so the first question does not wait for it
    except Exception as error:  # not there and not downloadable: tried again when it is used
        logger.warning(
            "The reranking model could not be loaded (%s). The API starts anyway and loads "
            "it when it is used.",
            safe_reason(error),
        )
    if get_settings().resolved_provider() == "ollama":
        model = provide(app, get_llm)  # a local model needs a minute to load the first time
        if model is not None:
            warm_up_in_background(model)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    await run_in_threadpool(_start, app)
    yield


_QDRANT_DOWN = "The search index (Qdrant) is not reachable. Start it and try again."


def _error(message: str, status: int, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(ErrorOut(message=message).model_dump(), status, headers)


def create_app() -> FastAPI:
    settings_or_exit()  # settings that cannot work end the start with a plain message
    try:
        signing_secret()  # a secret that is too short ends the start, however it is started
    except SecretTooShort as error:
        raise SystemExit(str(error)) from None
    app = FastAPI(title="Research Assistant", lifespan=_lifespan)
    app.state.database = DatabaseSetup()

    @app.exception_handler(UserFacingError)
    async def user_facing(_: Request, error: UserFacingError) -> JSONResponse:
        headers = dict(error.headers or {})
        if error.retry_after is not None:
            headers["Retry-After"] = str(error.retry_after)
        return _error(error.message, error.status, headers or None)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        problems = [
            f"{'.'.join(str(part) for part in item['loc'][1:]) or item['loc'][0]}: {item['msg']}"
            for item in error.errors()
        ]
        return _error("The request is not valid. " + "; ".join(problems) + ".", 422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, error: StarletteHTTPException) -> JSONResponse:
        return _error(http.HTTPStatus(error.status_code).phrase + ".", error.status_code)

    @app.exception_handler(ResponseHandlingException)
    async def qdrant_down(_: Request, error: ResponseHandlingException) -> JSONResponse:
        logger.error("Qdrant did not answer", exc_info=error)
        return _error(_QDRANT_DOWN, 503)

    @app.exception_handler(UnexpectedResponse)
    async def qdrant_unexpected(_: Request, error: UnexpectedResponse) -> JSONResponse:
        """Qdrant answered, but not as it should (it is not ready, say): the same answer as for
        the requests that waited for the attempt that failed this way."""
        logger.error("Qdrant did not answer", exc_info=error)  # the error that was raised
        return _error(_QDRANT_DOWN, 503)

    @app.exception_handler(OperationalError)
    async def database_down(_: Request, error: OperationalError) -> JSONResponse:
        logger.error("The database did not answer", exc_info=error)
        return _error("The database is not reachable. Start Postgres and try again.", 503)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, error: Exception) -> JSONResponse:
        logger.error("Unexpected error", exc_info=error)
        return _error("Something went wrong on our side. Try again in a moment.", 500)

    @app.exception_handler(AttemptFailed)
    async def attempt_failed(request: Request, error: AttemptFailed) -> JSONResponse:
        """This request waited for an attempt (to set the index up, say), and it failed."""
        if isinstance(error.cause, UserFacingError):
            return await user_facing(request, error.cause)
        if isinstance(error.cause, ResponseHandlingException):
            return await qdrant_down(request, error.cause)
        if isinstance(error.cause, UnexpectedResponse):
            return await qdrant_unexpected(request, error.cause)
        return await unexpected(
            request, error.cause if isinstance(error.cause, Exception) else error
        )

    needs_database = [Depends(database_ready)]
    app.include_router(auth.router, dependencies=needs_database)
    app.include_router(documents.router, dependencies=needs_database)
    app.include_router(chats.router, dependencies=needs_database)
    app.include_router(search.router, dependencies=needs_database)
    app.include_router(health.router)
    return app


def main() -> None:
    uvicorn.run(create_app(), host=HOST, port=PORT)


if __name__ == "__main__":
    main()
