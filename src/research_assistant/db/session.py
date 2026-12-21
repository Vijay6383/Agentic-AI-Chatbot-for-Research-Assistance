"""The database engine and the one way programs open a session."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from research_assistant.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """The engine, created once. Dead connections are replaced before they are used.

    Every connection works in UTC, so timestamps come back in UTC whatever the server's zone.
    """
    return create_engine(
        get_settings().database_url,
        pool_pre_ping=True,
        # An error text would otherwise hold the values of the statement, which can be a
        # password hash. Every engine of the program comes from here.
        hide_parameters=True,
        connect_args={"options": "-c timezone=UTC"},
    )


@contextmanager
def session_scope() -> Iterator[Session]:
    """A session that commits when the block ends, rolls back on an exception, and closes."""
    # Objects stay readable after the commit instead of being reloaded on first access.
    session = Session(get_engine(), expire_on_commit=False)
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()
