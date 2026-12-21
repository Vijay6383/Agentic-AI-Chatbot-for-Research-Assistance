"""Setting the database up: migrate it, then fail documents that an earlier run left half done.

Like the search index, this runs at start if the database can be reached, and otherwise on
first use. It runs once per process, under a lock, before any route uses the database.
"""

import threading

from fastapi import Request

from research_assistant.db.migrate import upgrade_database_locked
from research_assistant.db.session import get_engine
from research_assistant.documents.service import fail_interrupted_documents
from research_assistant.errors import UserFacingError

NOT_REACHABLE_MESSAGE = "The database is not reachable. Start Postgres and try again."


class DatabaseSetup:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def ensure(self) -> None:
        """Do the setup if it has not worked yet. Raises what went wrong."""
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            upgrade_database_locked()
            # Safe here: this runs before this process starts any document, so every
            # "processing" row belongs to an earlier run.
            fail_interrupted_documents()
            self._ready = True


def database_unreachable() -> bool:
    """Whether a plain connection to the database fails right now."""
    try:
        with get_engine().connect():
            return False
    except Exception:
        return True


def database_ready(request: Request) -> None:
    """A dependency of every route that uses the database."""
    setup: DatabaseSetup = request.app.state.database
    try:
        setup.ensure()
    except Exception as error:
        if database_unreachable():
            raise UserFacingError(NOT_REACHABLE_MESSAGE, status=503) from error
        raise
