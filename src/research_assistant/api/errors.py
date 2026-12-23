"""What a person is told when something goes wrong. Every answer with an error gets its words
here, also the one that comes in the middle of a stream, so that the text of an exception, which
can hold a password, a path or a piece of a document, has no way to a person."""

import logging

from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy.exc import OperationalError

from research_assistant.api.deps import AttemptFailed
from research_assistant.errors import UserFacingError

logger = logging.getLogger(__name__)


def plain_error(error: BaseException) -> UserFacingError:
    """``error`` in words for a person. One that was not written for people goes into the log
    with its traceback, and a fixed sentence takes its place."""
    if isinstance(error, AttemptFailed):  # this request waited for an attempt of another one
        error = error.cause
    if isinstance(error, UserFacingError):
        return error
    # Qdrant did not answer, or not as it should (it is not ready, say).
    if isinstance(error, ResponseHandlingException | UnexpectedResponse):
        logger.error("Qdrant did not answer", exc_info=error)
        return UserFacingError(
            "The search index (Qdrant) is not reachable. Start it and try again.", status=503
        )
    if isinstance(error, OperationalError):
        logger.error("The database did not answer", exc_info=error)
        return UserFacingError(
            "The database is not reachable. Start Postgres and try again.", status=503
        )
    logger.error("Unexpected error", exc_info=error)
    return UserFacingError("Something went wrong on our side. Try again in a moment.", status=500)
