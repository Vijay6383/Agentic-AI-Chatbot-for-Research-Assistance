"""Helpers that tests share. They live here and not in conftest.py, because there are several
files of that name and ``from conftest import`` gets whichever one was imported first."""

import json
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine, text

if TYPE_CHECKING:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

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
        make_llm=lambda settings: deps.provide(app, deps.get_llm),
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


# ---- through the API ------------------------------------------------------------------------


def upload(
    client: "TestClient", filename: str, data: bytes, expect: int = 202, *, work: bool = True
) -> dict[str, Any]:
    """Add a file. The worker then runs inside the test until no job is due (``work=False``
    leaves the file queued), and the document is read again, so the caller sees its end state."""
    response = client.post("/documents", files={"file": (filename, data)})
    assert response.status_code == expect, response.text
    body: dict[str, Any] = response.json()
    if expect == 202 and work:
        drain_jobs(client.app)  # type: ignore[arg-type]
        body = client.get(f"/documents/{body['id']}").json()
    return body


# ---- answers that are streamed ---------------------------------------------------------------


def events_of(stream: str) -> list[tuple[str, dict[str, Any]]]:
    """The events of a streamed answer, in order: name and data. Comments are left out."""
    found = []
    for block in stream.split("\n\n"):
        if block and not block.startswith(":"):
            name, data = block.split("\n")
            assert name.startswith("event: ") and data.startswith("data: ")
            found.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return found


def stream(
    client: "TestClient", chat_id: str, question: str = "Hi?", **extra: Any
) -> list[tuple[str, dict[str, Any]]]:
    """Ask, and give the events of the answer when all are there."""
    response = client.post(f"/chats/{chat_id}/messages", json={"question": question, **extra})
    assert response.status_code == 200, response.text
    return events_of(response.text)


class Held(list[str]):
    """An answer of the scripted model that stops after its first piece until the test lets it go
    on: ``begun`` is set when that piece is out, and the test sets ``go_on``."""

    def __init__(self, *pieces: str) -> None:
        super().__init__(pieces)
        self.begun, self.go_on = threading.Event(), threading.Event()

    def __iter__(self) -> Iterator[str]:
        first, *others = super().__iter__()
        yield first
        self.begun.set()
        self.go_on.wait(60)  # the test sets it; this only stops a hang
        yield from others


class Endless(list[str]):
    """An answer of the scripted model that goes on until somebody stops it; ``closed`` is set
    when the stream of the model is closed."""

    def __init__(self, first: str) -> None:
        super().__init__([first])
        self.closed = threading.Event()

    def __iter__(self) -> Iterator[str]:
        try:
            yield from super().__iter__()
            for _ in range(3000):  # a minute; this only stops a hang
                time.sleep(0.02)
                yield "more "
        finally:
            self.closed.set()


@contextmanager
def serving(app: "FastAPI") -> Iterator[str]:
    """The app on a real connection, at the address that is given: ``TestClient`` hands an answer
    over only when all of it is there, and can't leave in the middle."""
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", ws="none")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_until(lambda: server.started or not thread.is_alive(), "the server listening")
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(60)
    assert not thread.is_alive()


def wait_until(is_so: Callable[[], object], what: str, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not is_so():
        assert time.monotonic() < deadline, f"{what} did not happen in {seconds:g} s"
        time.sleep(0.02)


# ---- what a program started by a test may write besides its own message ----------------------

# ONNX Runtime logs to stderr on its own when it is loaded, for example on a Linux machine
# without a graphics card: "2026-12-21 20:01:25.914096000 [W:onnxruntime:Default,
# device_discovery.cc:211 DiscoverDevicesForPlatform] GPU device discovery failed: ...". It may be
# wrapped in a colour code. Nothing else matches: a line of ours never has this shape.
_ONNXRUNTIME_LINE = re.compile(
    r"^(?:\x1b\[[0-9;]*m)?"  # colour on
    r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ "  # time stamp
    r"\[[VIWEF]:onnxruntime:[^\]\n]*\] [^\n]*$"  # [W:onnxruntime:Default, file.cc:1 Function] text
)


def own_output(text: str) -> str:
    """The text of a program without the lines ONNX Runtime writes itself; the rest is untouched.

    Use it where a test checks that a program wrote exactly its message: whether ONNX Runtime
    writes a line depends on the machine, and it is not the program's line.
    """
    return "\n".join(
        line for line in text.split("\n") if not _ONNXRUNTIME_LINE.fullmatch(line.rstrip("\r"))
    )


# ---- the name of a failed test, readable on GitHub without signing in -----------------------


class _Report(Protocol):
    failed: bool
    nodeid: str


def failure_annotation(
    report: _Report,
    environment: Mapping[str, str],
    seen: set[str] | None = None,
    title: str = "Test failed",
) -> str | None:
    """The line that makes GitHub show an annotation naming a failed test and saying why: the
    first line of the failure's message, cut to 300 characters, when pytest has one.

    Only when ``GITHUB_ACTIONS`` is ``true``. GitHub needs ``%``, a new line and a carriage return
    written as escapes in the text of such a line, and a node id (in a parameter) and a message
    can hold them.
    With ``seen``, each node id is named once: a test that fails in its body and again in its
    teardown gets one line (GitHub shows only ten annotations for a step).
    """
    if environment.get("GITHUB_ACTIONS") != "true" or not report.failed:
        return None
    if seen is not None:
        if report.nodeid in seen:
            return None
        seen.add(report.nodeid)
    text = report.nodeid
    crash = getattr(getattr(report, "longrepr", None), "reprcrash", None)
    lines = crash.message.splitlines() if crash else []
    if lines:
        text += f": {lines[0][:300]}"
    escaped = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return f"::error title={title}::{escaped}"
