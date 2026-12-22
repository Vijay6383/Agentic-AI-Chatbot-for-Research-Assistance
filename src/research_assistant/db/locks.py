"""Advisory locks of Postgres, for the work that programs on one database must do in turns.

A lock belongs to the Postgres session that took it, so it is released even if the program dies.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Connection, text

from research_assistant.db.session import get_engine

# Any fixed numbers will do (``db/migrate.py`` has its own); every program must use the same ones.
# Held shared by a worker from "which splitting is searched?" until its document is ready, and
# alone by ``reindex`` while it moves the search to the new collection.
SPLITTING_LOCK = 7_302_025_002
REINDEX_LOCK = 7_302_025_003  # one reindex at a time


@contextmanager
def _connection() -> Iterator[Connection]:
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        yield connection


@contextmanager
def advisory_lock(key: int, *, shared: bool = False) -> Iterator[None]:
    """Hold the lock while the block runs, waiting for it as long as it takes."""
    kind = "_shared" if shared else ""
    with _connection() as connection:
        connection.execute(text(f"SELECT pg_advisory_lock{kind}(:key)"), {"key": key})
        try:
            yield
        finally:
            connection.execute(text(f"SELECT pg_advisory_unlock{kind}(:key)"), {"key": key})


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
