"""Helpers that tests share. They live here and not in conftest.py, because there are several
files of that name and ``from conftest import`` gets whichever one was imported first."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine, text

if TYPE_CHECKING:
    from fastapi import FastAPI

    from research_assistant.jobs.handlers import Services

# Every Qdrant collection and alias a test makes starts with this, so a test can never touch
# the ones the program uses. Cleanup deletes only names that start with it.
TEST_QDRANT_PREFIX = "test_"


def refuse_unless_test_database(engine: Engine) -> None:
    if not (engine.url.database or "").endswith("_test"):
        raise RuntimeError(
            f"Refusing to clean database {engine.url.database!r}: its name must end in '_test'"
        )


def empty_all_tables(engine: Engine) -> None:
    from research_assistant.db.models import Base

    refuse_unless_test_database(engine)
    names = [t.name for t in Base.metadata.sorted_tables]
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE " + ", ".join(f'"{n}"' for n in names) + " CASCADE"))


def refuse_unless_test_name(name: str) -> None:
    if not name.startswith(TEST_QDRANT_PREFIX):
        raise RuntimeError(f"Refusing to delete Qdrant name {name!r}: it is not a test name")


def delete_test_qdrant_objects(client: QdrantClient) -> None:
    """Delete the collections and aliases the tests make, and nothing else."""
    for alias in client.get_aliases().aliases:
        if alias.alias_name.startswith(TEST_QDRANT_PREFIX):
            client.update_collection_aliases(
                [
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=alias.alias_name)
                    )
                ]
            )
    for collection in client.get_collections().collections:
        if collection.name.startswith(TEST_QDRANT_PREFIX):
            refuse_unless_test_name(collection.name)
            client.delete_collection(collection.name)


class FrozenTime:
    """A clock for the job queue that only moves when a test moves it: no test waits for a
    retry pause or a lease to run out."""

    def __init__(self) -> None:
        self.moment = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, seconds: float) -> None:
        self.moment += timedelta(seconds=seconds)


def drain_jobs(app: "FastAPI") -> int:
    """Run the worker inside the test, with the index and the embedder of this app, until no job
    is due. Returns how many jobs it ran."""
    from research_assistant.api import deps
    from research_assistant.config import get_settings
    from research_assistant.documents.storage import FileStore
    from research_assistant.jobs.handlers import Services
    from research_assistant.jobs.worker import work_until_idle

    settings = get_settings()
    services = Services(
        store=FileStore(settings.files_dir),
        index=deps.provide(app, deps.get_index),
        embedder=deps.provide(app, deps.get_embedder),
        settings=settings,
    )
    return work_until_idle(services)


def services_for(index: object, embedder: object) -> "Services":
    """What a job needs, from the test index and the test files folder."""
    from research_assistant.config import get_settings
    from research_assistant.documents.storage import FileStore
    from research_assistant.jobs.handlers import Services

    settings = get_settings()
    return Services(
        store=FileStore(settings.files_dir),
        index=index,  # type: ignore[arg-type]
        embedder=embedder,  # type: ignore[arg-type]
        settings=settings,
    )


def waiting_for_a_lock() -> bool:
    """Whether some other connection to this database waits for a lock right now. Tests use it
    to know that a staged request has reached the lock it is supposed to wait on. Other
    databases of the server (parts of the suite run side by side) are not looked at."""
    from research_assistant.db.session import get_engine

    with get_engine().connect() as connection:
        return bool(
            connection.scalar(
                text(
                    "SELECT count(*) FROM pg_locks l JOIN pg_stat_activity a ON a.pid = l.pid "
                    "WHERE NOT l.granted AND a.datname = current_database() "
                    "AND l.pid <> pg_backend_pid()"
                )
            )
        )
