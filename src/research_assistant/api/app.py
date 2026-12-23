"""The web API."""

import http
import logging
from collections.abc import AsyncIterator, Mapping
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
from research_assistant.api.asking import Places
from research_assistant.api.database import DatabaseSetup, database_ready, is_connection_failure
from research_assistant.api.deps import (
    AttemptFailed,
    get_index,
    get_llm,
    get_reranker,
    provide,
)
from research_assistant.api.errors import plain_error
from research_assistant.api.messages import interrupt_unfinished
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


NOT_JSON = (
    "The request could not be read: its body is not valid JSON. Correct it and send it again."
)


def _error(message: str, status: int, headers: Mapping[str, str] | None = None) -> JSONResponse:
    return JSONResponse(ErrorOut(message=message).model_dump(), status, headers)


async def _failed(_: Request, error: Exception) -> JSONResponse:
    plain = plain_error(error)
    headers = dict(plain.headers or {})
    if plain.retry_after is not None:
        headers["Retry-After"] = str(plain.retry_after)
    return _error(plain.message, plain.status, headers)


async def _invalid_request(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)
    if any(item["type"] == "json_invalid" for item in error.errors()):
        return _error(NOT_JSON, 422)
    problems = [
        f"{'.'.join(str(part) for part in item['loc'][1:]) or item['loc'][0]}: {item['msg']}"
        for item in error.errors()
    ]
    return _error("The request is not valid. " + "; ".join(problems) + ".", 422)


async def _http_error(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, StarletteHTTPException)
    if error.status_code == 400:  # FastAPI's only one: a body that is not even text
        return _error(NOT_JSON, 400)
    message = http.HTTPStatus(error.status_code).phrase + "."
    return _error(message, error.status_code, error.headers)  # a 405 names what is allowed


def create_app() -> FastAPI:
    settings_or_exit()  # settings that cannot work end the start with a plain message
    try:
        signing_secret()  # a secret that is too short ends the start, however it is started
    except SecretTooShort as error:
        raise SystemExit(str(error)) from None
    app = FastAPI(title="Research Assistant", lifespan=_lifespan)
    # A reply that nobody finishes any more ends before the first question of this process.
    app.state.database = DatabaseSetup(afterwards=interrupt_unfinished)
    app.state.places = Places()

    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    # The last one alone would do, but Starlette raises an error again after the handler of
    # ``Exception`` has answered it, and these are expected.
    for kind in (
        UserFacingError,
        AttemptFailed,
        ResponseHandlingException,
        UnexpectedResponse,
        OperationalError,
        Exception,
    ):
        app.add_exception_handler(kind, _failed)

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
