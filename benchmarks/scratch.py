"""A database and Qdrant names of a benchmark run's own, removed afterwards."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import uuid4

from qdrant_client import QdrantClient, models
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ProgrammingError

from research_assistant.config import get_settings
from research_assistant.db.migrate import upgrade_database
from research_assistant.db.session import get_engine


class NotOurs(Exception):
    """A database or collection with the run's name exists already: it is someone else's."""


@contextmanager
def scratch(client: QdrantClient, name: str | None = None) -> Iterator[str]:
    """A new, migrated database that the program uses inside the block, and the prefix of the
    Qdrant names that belong to it (yielded). Both are removed afterwards, also after an error
    or Ctrl+C. Refuses, touching nothing, when either name is taken."""
    name = name or f"bench_{uuid4().hex[:12]}"
    settings = get_settings()
    prefix = f"{settings.qdrant_prefix}{name}_"
    taken = [n for n in _qdrant_names(client) if n.startswith(prefix)]
    if taken:
        raise NotOurs(f"Qdrant already has {', '.join(sorted(taken))}")
    app_url = make_url(settings.database_url)
    database = f"{app_url.database}_{name}"
    server = create_engine(app_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        try:
            with server.connect() as connection:
                connection.execute(text(f'CREATE DATABASE "{database}"'))
        except ProgrammingError as error:
            if getattr(error.orig, "sqlstate", None) != "42P04":  # duplicate_database
                raise
            raise NotOurs(f"the database {database} exists already") from error
        # From here on the database and the prefix are this run's own, to use and to remove.
        try:
            with _database(app_url.set(database=database).render_as_string(hide_password=False)):
                upgrade_database()
                yield prefix
        finally:
            try:
                _delete_collections(client, prefix)
            finally:
                with server.connect() as connection:
                    connection.execute(text(f'DROP DATABASE "{database}" WITH (FORCE)'))
    finally:
        server.dispose()


@contextmanager
def _database(url: str) -> Iterator[None]:
    """Point the program's own settings and engine at ``url`` for the block."""
    before = os.environ.get("DATABASE_URL")

    def forget() -> None:
        if get_engine.cache_info().currsize:  # an engine that is only dropped stays connected
            get_engine().dispose()
        get_settings.cache_clear()
        get_engine.cache_clear()

    os.environ["DATABASE_URL"] = url
    forget()
    try:
        yield
    finally:
        if before is None:
            del os.environ["DATABASE_URL"]
        else:
            os.environ["DATABASE_URL"] = before
        forget()


def _qdrant_names(client: QdrantClient) -> list[str]:
    collections = [c.name for c in client.get_collections().collections]
    return collections + [a.alias_name for a in client.get_aliases().aliases]


def _delete_collections(client: QdrantClient, prefix: str) -> None:
    for alias in client.get_aliases().aliases:
        if alias.alias_name.startswith(prefix):
            delete = models.DeleteAlias(alias_name=alias.alias_name)
            client.update_collection_aliases([models.DeleteAliasOperation(delete_alias=delete)])
    for collection in client.get_collections().collections:
        if collection.name.startswith(prefix):
            client.delete_collection(collection.name)
