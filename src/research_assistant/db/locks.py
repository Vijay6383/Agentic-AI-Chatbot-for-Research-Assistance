"""Advisory locks of Postgres, for the work that programs on one database must do in turns.

A lock belongs to the Postgres session that took it, so it is released even if the program dies.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial

from sqlalchemy import Connection, text
from sqlalchemy.exc import SQLAlchemyError

from research_assistant.db.session import get_engine

# Any fixed numbers will do (``db/migrate.py`` has its own); every program must use the same ones.
# Held shared by a worker from "which splitting is searched?" until its document is ready, and
# alone by ``reindex`` while it moves the search to the new collection.
SPLITTING_LOCK = 7_302_025_002
REINDEX_LOCK = 7_302_025_003  # one reindex at a time


class LockLost(RuntimeError):
    """The connection that held a lock is gone, and the lock with it."""

    def __init__(self) -> None:
        super().__init__(
            "The database connection that held the lock was lost, so nothing was switched. "
            "Run `research-assistant reindex` again."
        )


@contextmanager
def _connection() -> Iterator[Connection]:
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        yield connection


def _require_held(connection: Connection, key: int) -> None:
    """Ask on the lock's own connection whether it still holds the lock."""
    try:
        held = connection.scalar(
            text(
                "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted "
                "AND pid = pg_backend_pid() AND objsubid = 1 "
                "AND (classid::bigint << 32) | objid::bigint = :key"
            ),
            {"key": key},
        )
    except SQLAlchemyError as error:
        raise LockLost from error
    if not held:
        raise LockLost


@contextmanager
def advisory_lock(key: int, *, shared: bool = False) -> Iterator[Callable[[], None]]:
    """Hold the lock while the block runs, waiting for it as long as it takes.

    The lock is gone when its connection is (a restart of Postgres, a network fault). The block
    gets a check that raises ``LockLost`` then, to call before the step that needs the lock.
    """
    kind = "_shared" if shared else ""
    with _connection() as connection:
        connection.execute(text(f"SELECT pg_advisory_lock{kind}(:key)"), {"key": key})
        try:
            yield partial(_require_held, connection, key)
        finally:
            try:
                connection.execute(text(f"SELECT pg_advisory_unlock{kind}(:key)"), {"key": key})
            except SQLAlchemyError:  # the connection is gone: so is the lock
                connection.invalidate()


@contextmanager
def try_advisory_lock(key: int) -> Iterator[bool]:
    """Take the lock only if it is free. The block is told whether it was."""
    with _connection() as connection:
        taken = bool(connection.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": key}))
        try:
            yield taken
        finally:
            if taken:
                connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
