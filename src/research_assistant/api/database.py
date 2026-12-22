"""The database in the API: a dependency that sets it up on first use (see ``db/setup.py``).

The setup itself lives in ``db/setup.py`` because the worker needs it without FastAPI; its names
are imported here, so the API's modules keep importing them from this one.
"""

from fastapi import Request

from research_assistant.db.setup import (
    UNUSABLE_MESSAGE,
    DatabaseSetup,
    SetupFailed,
    connection_failure_reason,
    is_connection_failure,
)
from research_assistant.errors import UserFacingError

__all__ = [
    "UNUSABLE_MESSAGE",
    "DatabaseSetup",
    "SetupFailed",
    "connection_failure_reason",
    "database_ready",
    "is_connection_failure",
]


def database_ready(request: Request) -> None:
    """A dependency of every route that uses the database."""
    setup: DatabaseSetup = request.app.state.database
    try:
        setup.ensure()
    except Exception as error:
        if is_connection_failure(error):
            raise UserFacingError(UNUSABLE_MESSAGE, status=503) from error
        raise
