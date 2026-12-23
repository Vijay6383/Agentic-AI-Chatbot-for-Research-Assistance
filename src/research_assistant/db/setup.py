"""Setting the database up: migrate it. Nothing here needs FastAPI, so the worker (whose image
has none) uses it too; ``api/database.py`` adds the one dependency that does.

Like the search index, this runs at start if the database can be reached, and otherwise on
first use. It runs once per process, before any route uses the database. Requests that arrive
while an attempt is running share its result instead of starting their own.
"""

import logging
import threading
from collections.abc import Callable

from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from research_assistant.config import get_settings
from research_assistant.db.migrate import upgrade_database_locked

logger = logging.getLogger(__name__)

UNUSABLE_MESSAGE = (
    "The database can't be used right now. Check that Postgres is running and that "
    "DATABASE_URL in .env is right, then try again."
)


class SetupFailed(Exception):
    """The attempt another request was making failed, and this request had waited for it. Each
    waiting request raises its own error, with the attempt's error as ``cause``: one exception
    object raised in several threads at once would have its traceback overwritten by each."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


# No state at all, and: shut down by an administrator, crash of the server, not up yet.
_NOT_THERE = (None, "57P01", "57P02", "57P03")


def is_connection_failure(error: BaseException) -> bool:
    """Whether the database refused or did not answer the connection (Postgres also does this
    while it starts up). A failed query carries an SQL state; a failed connection does not, and
    nor do the states of a server that shuts down or starts, which count the same."""
    if isinstance(error, SetupFailed):
        error = error.cause
    return (
        isinstance(error, OperationalError) and getattr(error.orig, "sqlstate", None) in _NOT_THERE
    )


def connection_failure_reason(error: BaseException) -> str:
    """The driver's own reason ("password authentication failed for user ..."), without the
    address and without the password."""
    lines = str(getattr(error, "orig", error)).strip().splitlines()
    reason = lines[0] if lines else "the driver gave no reason"
    reason = reason.rsplit(" failed: ", 1)[-1]  # drops 'connection to server at "host", port N'
    password = make_url(get_settings().database_url).password
    if password:
        reason = reason.replace(password, "***")
    return reason


class _Attempt:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: BaseException | None = None


class DatabaseSetup:
    def __init__(self, afterwards: Callable[[], None] | None = None) -> None:
        """``afterwards`` belongs to the setup: it runs after the migration, and the database
        is not ready until it has worked."""
        self._afterwards = afterwards
        self._guard = threading.Lock()
        self._attempt: _Attempt | None = None
        self._ready = False
        self.reported_down = False  # the log has said that the database is gone

    @property
    def ready(self) -> bool:
        return self._ready

    def ensure(self) -> None:
        """Do the setup if it has not worked yet. Raises what went wrong to the request that
        made the attempt, and ``SetupFailed`` to each request that waited for it. A later
        request starts a new attempt."""
        if self._ready:
            return
        with self._guard:
            if self._ready:
                return
            attempt = self._attempt
            leader = attempt is None
            if attempt is None:
                attempt = self._attempt = _Attempt()
        if leader:
            try:
                self._run()
            except BaseException as error:
                attempt.error = error
            finally:
                with self._guard:
                    self._attempt = None
                attempt.done.set()
        else:
            attempt.done.wait()
        if attempt.error is not None:
            if leader:
                raise attempt.error
            raise SetupFailed(attempt.error) from attempt.error

    def report_down(self, error: BaseException) -> None:
        """Log that the database cannot be reached, once: not again while it stays away."""
        if not self.reported_down:
            self.reported_down = True
            logger.warning("The database is not reachable: %s", connection_failure_reason(error))

    def report_up(self) -> None:
        if self.reported_down:
            self.reported_down = False
            logger.warning("The database is back")  # same level as "gone": both show

    def _run(self) -> None:
        try:
            upgrade_database_locked()
            if self._afterwards is not None:
                self._afterwards()
        except OperationalError as error:
            if is_connection_failure(error):
                self.report_down(error)
            raise
        self._ready = True
        self.report_up()
