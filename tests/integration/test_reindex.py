"""Moving an installation to another splitting (or embedding model) while it runs, and bringing
the whole table of a found piece. Each order of events is staged by holding a step (a thread
waits on an event the test sets), never by sleeping."""

import logging
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models
from service_support import TEST_QDRANT_PREFIX, services_for, waiting_for_a_lock
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from test_job_worker import WAIT, wait_for
from test_jobs import job_of, make_service, points, reload
from test_thin_path import upload

from research_assistant import cli
from research_assistant.db.locks import SPLITTING_LOCK, LockLost
from research_assistant.db.models import Chunk, Document, User
from research_assistant.db.session import get_engine
from research_assistant.jobs import handlers
from research_assistant.jobs import reindex as reindex_module
from research_assistant.jobs.handlers import NO_TEXT, Services
from research_assistant.jobs.reindex import ReindexRunning, reindex
from research_assistant.jobs.worker import run_next, run_worker, work_until_idle
from research_assistant.parsing.model import Block, ParsedDocument, TableData
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import (
    REINDEX_NEEDED,
    ChunkIndex,
    IndexMismatchError,
    ReindexNeeded,
)
from research_assistant.search.service import SearchHit, SearchService

HEADER = ["Model", "Dropout", "Score"]
CAPTION = "Table 3: Results by model"


def table_of(rows: int) -> TableData:
    return TableData(HEADER, [[f"model-{n}", "0.1", f"{n}.5"] for n in range(rows)], CAPTION)


def report(rows: int = 3, topic: str = "dropout") -> ParsedDocument:
    blocks = [
        Block("heading", "3 Results", 1, level=1),
        Block("paragraph", f"We measured the {topic} of every model.", 1),
        Block("table", "", 2, table=table_of(rows)),
    ]
    return ParsedDocument("report", blocks, 2, "docling")


@pytest.fixture
def readings(monkeypatch: pytest.MonkeyPatch) -> dict[str, ParsedDocument]:
    """What the reader gives for each file name, in place of reading the file."""
    found: dict[str, ParsedDocument] = {}

    def read(path: Any, filename: str, *args: Any, **kwargs: Any) -> tuple[ParsedDocument, None]:
        return found[filename], None

    monkeypatch.setattr(handlers, "read_document", read)
    return found


@dataclass
class Install:
    """An installation whose index was made with ``fixed-v1``, with the settings (and so the
    services) on ``structural-v1``."""

    old: ChunkIndex
    services: Services
    readings: dict[str, ParsedDocument]
    qdrant: QdrantClient
    user: User

    @property
    def new(self) -> ChunkIndex:
        return self.services.index

    def add(self, name: str, parsed: ParsedDocument | None = None) -> Document:
        """Upload a file; it is not processed yet."""
        self.readings[name] = parsed or report(topic=name)
        return make_service().create(self.user.id, name, f"{name} {uuid4()}".encode())

    def ready(self, name: str, parsed: ParsedDocument | None = None) -> Document:
        document = self.add(name, parsed)
        assert run_next(self.services)
        return document

    def active(self) -> str:
        aliases = {a.alias_name: a.collection_name for a in self.qdrant.get_aliases().aliases}
        return aliases[self.new.alias]

    def collections(self) -> set[str]:
        return {
            c.name
            for c in self.qdrant.get_collections().collections
            if c.name.startswith(TEST_QDRANT_PREFIX)
        }

    def search(self, query: str = "dropout of every model") -> list[SearchHit]:
        return SearchService(self.new).search(self.user.id, query, mode="meaning").hits

    def chunkers(self, db: Session, document: Document) -> set[str]:
        db.expire_all()
        return set(db.scalars(select(Chunk.chunker).where(Chunk.document_id == document.id)))

    def assert_finished(self, db: Session, *documents: Document) -> None:
        """Everything is in the new collection, and nothing of the old one is left."""
        assert self.active() == self.new.collection
        assert self.collections() == {self.new.collection}
        db.expire_all()
        assert set(db.scalars(select(Chunk.chunker))) <= {"structural-v1"}
        for document in documents:
            rows = db.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.document_id == document.id)
            )
            assert rows and points(self.qdrant, self.new, document) == rows


@pytest.fixture
def install(
    db: Session,
    make_user: Callable[..., User],
    qdrant: QdrantClient,
    embedder: Embedder,
    index: ChunkIndex,
    files_dir: Any,
    readings: dict[str, ParsedDocument],
) -> Iterator[Install]:
    # ``index`` cleans up before and after; here the alias is made for the old chunker first.
    qdrant.update_collection_aliases(
        [models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=index.alias))]
    )
    qdrant.delete_collection(index.collection)
    old = ChunkIndex(qdrant, embedder, "fixed-v1")
    old.ensure()
    index.ensure()  # leaves the alias where it is
    yield Install(old, services_for(index, embedder), readings, qdrant, make_user())


class Hold:
    """Holds the first call of a method of ``ChunkIndex`` that ``when`` accepts, before it does
    anything."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        when: Callable[[ChunkIndex], bool] = lambda index: True,
    ) -> None:
        self.inside = threading.Event()
        self.go = threading.Event()
        real = getattr(ChunkIndex, name)

        def held(index: ChunkIndex, *args: Any, **kwargs: Any) -> Any:
            if not self.inside.is_set() and when(index):
                self.inside.set()
                assert self.go.wait(WAIT)
            return real(index, *args, **kwargs)

        monkeypatch.setattr(ChunkIndex, name, held)


class Running:
    """A step run in its own thread; ``done`` waits for it and raises what it raised."""

    def __init__(self, step: Callable[[], Any]) -> None:
        self.errors: list[BaseException] = []

        def run() -> None:
            try:
                step()
            except BaseException as error:
                self.errors.append(error)

        self.thread = threading.Thread(target=run)
        self.thread.start()

    def done(self) -> None:
        self.thread.join(WAIT)
        assert not self.thread.is_alive()
        if self.errors:
            raise self.errors[0]


def quiet(message: str) -> None:
    pass


# ---- which splitting is used while the settings and the index differ ---------------------------


def test_uploads_are_split_and_written_as_the_searched_collection_was_made(
    db: Session, install: Install
):
    document = install.ready("a.pdf")
    assert reload(db, document).status == "ready"
    assert install.chunkers(db, document) == {"fixed-v1"}
    assert points(install.qdrant, install.old, document) > 0
    assert points(install.qdrant, install.new, document) == 0
    assert [hit.document_id for hit in install.search()] == [document.id]


def test_the_log_says_plainly_that_reindex_is_waiting(
    install: Install, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="research_assistant.search.index"):
        install.new.ensure()
    (record,) = caplog.records
    assert "reindex is waiting" in record.message
    assert "research-assistant reindex" in record.message


# ---- reindex ---------------------------------------------------------------------------------


def test_reindex_builds_new_collection_then_switches(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    first = install.ready("a.pdf")
    old_hits = install.search()
    hold = Hold(monkeypatch, "switch")
    said: list[str] = []
    running = Running(lambda: reindex(install.services, say=said.append))
    assert hold.inside.wait(WAIT)  # the new collection is full, the alias not moved yet
    assert points(install.qdrant, install.new, first) > 0
    assert install.active() == install.old.collection
    assert install.search() == old_hits  # old results are served until the switch
    assert install.chunkers(db, first) == {"fixed-v1", "structural-v1"}
    hold.go.set()
    running.done()

    install.assert_finished(db, first)
    hits = install.search()
    assert {hit.label for hit in hits} == {None, "Table 3"}
    assert {hit.section for hit in hits} == {"3 Results"}
    assert any("1 document" in line for line in said)


def test_reindex_takes_every_users_ready_documents_and_no_others(
    db: Session, install: Install, make_user: Callable[..., User]
):
    mine = install.ready("a.pdf")
    other = replace(install, user=make_user("b@example.com"))
    theirs = other.ready("b.pdf")
    waiting = install.add("waiting.pdf")
    reindex(install.services, say=quiet)
    install.assert_finished(db, mine, theirs)
    assert points(install.qdrant, install.new, waiting) == 0
    assert {hit.document_id for hit in other.search()} == {theirs.id}


def test_an_upload_that_gets_ready_during_the_filling_is_in_the_new_collection(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    first = install.ready("a.pdf")
    hold = Hold(monkeypatch, "add", lambda i: i.collection == install.new.collection)
    running = Running(lambda: reindex(install.services, say=quiet))
    assert hold.inside.wait(WAIT)
    late = install.ready("late.pdf")  # processed while reindex fills: into the old collection
    assert install.chunkers(db, late) == {"fixed-v1"}
    hold.go.set()
    running.done()
    install.assert_finished(db, first, late)


def test_an_upload_between_the_lock_and_the_switch_waits_and_goes_to_the_new_collection(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    first = install.ready("a.pdf")
    hold = Hold(monkeypatch, "switch")  # reindex holds the lock
    running = Running(lambda: reindex(install.services, say=quiet))
    assert hold.inside.wait(WAIT)
    late = install.add("late.pdf")
    working = Running(lambda: run_next(install.services))
    wait_for(waiting_for_a_lock, "the worker to wait for the switch")
    assert reload(db, late).status == "processing"
    hold.go.set()
    running.done()
    working.done()
    assert reload(db, late).status == "ready"
    install.assert_finished(db, first, late)


def test_reindex_waits_for_an_upload_that_is_being_written(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    first = install.ready("a.pdf")
    late = install.add("late.pdf")
    hold = Hold(monkeypatch, "add", lambda i: i.collection == install.old.collection)
    working = Running(lambda: run_next(install.services))  # chosen "fixed-v1", writing it
    assert hold.inside.wait(WAIT)
    running = Running(lambda: reindex(install.services, say=quiet))
    wait_for(waiting_for_a_lock, "reindex to wait for the worker")
    assert install.active() == install.old.collection
    hold.go.set()
    working.done()
    running.done()
    install.assert_finished(db, first, late)


def test_reindex_does_not_wait_while_a_file_is_read(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    first = install.ready("a.pdf")
    late = install.add("late.pdf")
    reading, go = threading.Event(), threading.Event()

    def slow_read(*args: Any, **kwargs: Any) -> tuple[ParsedDocument, None]:
        reading.set()
        assert go.wait(WAIT)
        return report(), None

    monkeypatch.setattr(handlers, "read_document", slow_read)
    working = Running(lambda: run_next(install.services))
    assert reading.wait(WAIT)
    reindex(install.services, say=quiet)  # finishes while the file is still being read
    go.set()
    working.done()
    install.assert_finished(db, first, late)


def test_a_document_deleted_during_the_filling_leaves_nothing_behind(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    gone = install.ready("gone.pdf")
    kept = install.ready("kept.pdf")
    hold = Hold(monkeypatch, "add", lambda i: i.collection == install.new.collection)
    running = Running(lambda: reindex(install.services, say=quiet))
    assert hold.inside.wait(WAIT)  # "gone" is about to be written
    make_service().delete(install.user.id, gone.id)
    assert work_until_idle(install.services) == 1  # the delete job is over before the writing
    hold.go.set()
    running.done()
    install.assert_finished(db, kept)
    assert points(install.qdrant, install.new, gone) == 0
    assert (
        db.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == gone.id)) == 0
    )


class Stopped(Exception):
    pass


def stop_in(monkeypatch: pytest.MonkeyPatch, name: str, *, after: bool = False) -> None:
    """Make the next call of ``ChunkIndex.<name>`` end the run, before or after it works."""
    real = getattr(ChunkIndex, name)

    def stop(index: ChunkIndex, *args: Any, **kwargs: Any) -> None:
        monkeypatch.setattr(ChunkIndex, name, real)
        if after:
            real(index, *args, **kwargs)
        raise Stopped

    monkeypatch.setattr(ChunkIndex, name, stop)


@pytest.mark.parametrize(
    ("step", "after", "searched"),
    [
        pytest.param("switch", False, "old", id="after the filling"),
        pytest.param("switch", True, "new", id="after the switch"),
        pytest.param("remove_other_collections", True, "new", id="during the removal"),
    ],
)
def test_a_reindex_that_was_stopped_is_finished_by_running_it_again(
    db: Session,
    install: Install,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    after: bool,
    searched: str,
):
    first = install.ready("a.pdf")
    stop_in(monkeypatch, step, after=after)
    with pytest.raises(Stopped):
        reindex(install.services, say=quiet)
    assert install.active() == (install.old if searched == "old" else install.new).collection
    assert [hit.document_id for hit in install.search()][:1] == [first.id]  # still found
    second = install.ready("b.pdf")
    reindex(install.services, say=quiet)
    install.assert_finished(db, first, second)


def test_two_reindex_at_once_the_second_says_so_and_ends(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    first = install.ready("a.pdf")
    hold = Hold(monkeypatch, "switch")
    running = Running(lambda: reindex(install.services, say=quiet))
    assert hold.inside.wait(WAIT)
    with pytest.raises(ReindexRunning, match="already running"):
        reindex(install.services, say=quiet)
    hold.go.set()
    running.done()
    install.assert_finished(db, first)


def test_reindex_with_nothing_to_do_says_so_and_keeps_everything(db: Session, install: Install):
    first = install.ready("a.pdf")
    reindex(install.services, say=quiet)
    said: list[str] = []
    reindex(install.services, say=said.append)
    install.assert_finished(db, first)
    assert any("up to date" in line for line in said)


def test_a_collection_that_reindex_removes_does_not_break_a_deletion(
    install: Install, monkeypatch: pytest.MonkeyPatch
):
    document = install.ready("a.pdf")
    real = ChunkIndex._chunks_collections

    def with_one_that_is_gone(index: ChunkIndex) -> Iterator[str]:
        yield f"{TEST_QDRANT_PREFIX}chunks__removed-meanwhile__s1"
        yield from real(index)

    monkeypatch.setattr(ChunkIndex, "_chunks_collections", with_one_that_is_gone)
    install.new.remove_document(document.id)
    assert points(install.qdrant, install.old, document) == 0


# ---- what a reindex does not do by itself -----------------------------------------------------


@pytest.mark.parametrize("problem", ["other vectors", "other payload indexes"])
def test_deleting_the_searched_collection_and_reindexing_builds_it_again(
    db: Session, install: Install, caplog: pytest.LogCaptureFixture, problem: str
):
    reindex(install.services, say=quiet)
    first, second = install.ready("a.pdf"), install.ready("b.pdf")
    collection = install.new.collection
    if problem == "other vectors":
        install.qdrant.delete_collection(collection)
        install.qdrant.create_collection(
            collection,
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
        with pytest.raises(IndexMismatchError) as error:
            install.new.ensure()
        message = str(error.value)
    else:
        install.qdrant.delete_payload_index(collection, "document_id")
        install.qdrant.create_payload_index(
            collection, "document_id", field_schema=models.PayloadSchemaType.UUID
        )
        with caplog.at_level(logging.WARNING, logger="research_assistant.search.index"):
            install.new.ensure()
        message = caplog.text
    # The message says what helps, and that is what is done here.
    assert re.search(r"stop .*delete the collection .*research-assistant reindex", message)
    install.qdrant.delete_collection(collection)
    reindex(install.services, say=quiet)
    install.assert_finished(db, first, second)
    schema = install.qdrant.get_collection(collection).payload_schema
    assert schema["document_id"].data_type == models.PayloadSchemaType.KEYWORD


# ---- the lock is lost ------------------------------------------------------------------------


def end_the_lock_holder() -> None:
    """End the database connection that holds the splitting lock, as a restart or a network
    fault would, and wait until it is gone."""
    with get_engine().connect() as connection:
        ended = connection.execute(
            text(
                "SELECT pg_terminate_backend(pid, 10000) FROM pg_locks "
                "WHERE locktype = 'advisory' AND granted AND objsubid = 1 "
                "AND (classid::bigint << 32) | objid::bigint = :key "
                "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
            ),
            {"key": SPLITTING_LOCK},
        ).scalars()
        assert list(ended) == [True]


def test_a_worker_that_lost_the_lock_does_not_make_the_document_ready(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    real = ChunkIndex.add

    def add_then_lose_the_lock(index: ChunkIndex, **kwargs: Any) -> None:
        real(index, **kwargs)
        end_the_lock_holder()

    monkeypatch.setattr(ChunkIndex, "add", add_then_lose_the_lock)
    document = install.add("a.pdf")
    assert run_next(install.services)
    job = job_of(db, document)
    assert (reload(db, document).status, job.status, job.attempts) == ("processing", "queued", 1)


def test_a_reindex_that_lost_the_lock_does_not_switch(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    first = install.ready("a.pdf")
    real = reindex_module._fill
    fillings: list[int] = []

    def fill_then_lose_the_lock(services: Services, done: set[UUID]) -> None:
        real(services, done)
        fillings.append(len(done))
        if len(fillings) == 2:  # the filling under the lock
            end_the_lock_holder()

    monkeypatch.setattr(reindex_module, "_fill", fill_then_lose_the_lock)
    with pytest.raises(LockLost, match="Run `research-assistant reindex` again"):
        reindex(install.services, say=quiet)
    assert install.active() == install.old.collection
    assert [hit.document_id for hit in install.search()] == [first.id]
    reindex(install.services, say=quiet)
    install.assert_finished(db, first)


def test_the_command_says_plainly_that_the_lock_was_lost(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    def lose(services: Services, done: set[UUID]) -> None:
        if fillings:
            end_the_lock_holder()
        fillings.append(1)

    fillings: list[int] = []
    monkeypatch.setattr(reindex_module, "_fill", lose)
    with pytest.raises(SystemExit) as ended:
        cli.main(["reindex"])
    assert str(ended.value).startswith("The database connection that held the lock was lost")


# ---- a search while reindex ends --------------------------------------------------------------


@pytest.mark.parametrize("times", [1, 5])
def test_a_question_asked_while_reindex_ends_still_finds_its_passages(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch, times: int
):
    """The index has given its IDs, and before the rows are read ``reindex`` removes them."""
    first = install.ready("a.pdf")
    real = ChunkIndex.search
    asked: list[int] = []

    def ids_then_reindex(
        index: ChunkIndex, *args: Any, **kwargs: Any
    ) -> tuple[list[UUID], list[UUID]]:
        found = real(index, *args, **kwargs)
        asked.append(1)
        if len(asked) == 1:
            reindex(install.services, say=quiet)
        if times == 1:
            return found
        return [uuid4() for _ in found[0]], []  # 5: rows are always missing

    monkeypatch.setattr(ChunkIndex, "search", ids_then_reindex)
    hits = install.search()
    assert len(asked) == 2  # once more, and not in a loop
    assert {hit.document_id for hit in hits} == ({first.id} if times == 1 else set())


# ---- what is refused --------------------------------------------------------------------------


def test_a_file_with_nothing_but_an_empty_table_has_no_text(db: Session, install: Install):
    reindex(install.services, say=quiet)
    empty = TableData(["", ""], [["", ""]], None)
    nothing = ParsedDocument("x", [Block("table", "", 1, table=empty)], 1, "docling")
    document = install.ready("a.docx", nothing)
    assert (reload(db, document).status, reload(db, document).error) == ("failed", NO_TEXT)


def test_an_unknown_splitting_of_the_searched_collection_is_refused_plainly(
    db: Session, install: Install, embedder: Embedder
):
    made = ChunkIndex(install.qdrant, embedder, "structural-v9")
    made.renew()
    made.switch()
    document = install.ready("a.pdf")
    shown = reload(db, document)
    assert shown.status == "failed"
    assert "structural-v9" in shown.error and "research-assistant reindex" in shown.error
    assert install.chunkers(db, document) == set() and points(install.qdrant, made, document) == 0
    reindex(install.services, say=quiet)
    make_service().retry(install.user.id, document.id)
    assert run_next(install.services)
    install.assert_finished(db, document)


# ---- another embedding model ------------------------------------------------------------------


class Renamed:
    """The test model under another name, as an index made with another model sees it."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self.model_name = "someone/another-model"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._embedder, name)


@pytest.fixture
def other_model(install: Install, embedder: Embedder) -> ChunkIndex:
    """The searched collection was made with another model than the settings name."""
    made = ChunkIndex(install.qdrant, Renamed(embedder), "structural-v1")  # type: ignore[arg-type]
    made.renew()
    made.switch()
    return made


def test_a_search_in_a_collection_of_another_model_says_that_reindex_is_needed(
    install: Install, other_model: ChunkIndex
):
    with pytest.raises(ReindexNeeded) as error:
        install.search()
    assert error.value.status == 503
    assert "research-assistant reindex" in str(error.value)


def test_a_question_gets_a_plain_503_when_the_model_was_changed(
    db: Session, client: TestClient, qdrant: QdrantClient, embedder: Embedder
):
    upload(client, "a.txt", b"The dropout rate was 0.1.")  # without a document nothing is searched
    made = ChunkIndex(qdrant, Renamed(embedder), "structural-v1")  # type: ignore[arg-type]
    made.renew()
    made.switch()
    chat = client.post("/chats").json()["id"]
    response = client.post(f"/chats/{chat}/messages", json={"question": "Dropout?"})
    assert (response.status_code, response.json()) == (503, {"message": REINDEX_NEEDED})


def test_the_worker_ends_with_a_message_that_names_reindex(
    db: Session, install: Install, other_model: ChunkIndex
):
    document = install.add("a.pdf")
    with pytest.raises(SystemExit, match="research-assistant reindex"):
        run_worker(threading.Event(), install.services)
    assert reload(db, document).status == "queued"  # nothing was taken, nothing written


def test_reindex_moves_to_the_model_that_the_settings_name(
    db: Session, install: Install, embedder: Embedder
):
    made = ChunkIndex(install.qdrant, Renamed(embedder), "structural-v1")  # type: ignore[arg-type]
    made.renew()
    made.switch()
    services = services_for(made, made._embedder)  # as before the settings changed
    install.readings["a.pdf"] = report()
    document = make_service().create(install.user.id, "a.pdf", b"a")
    assert run_next(services)
    reindex(install.services, say=quiet)
    install.assert_finished(db, document)
    assert install.search()


# ---- the command ------------------------------------------------------------------------------


def test_the_command_reindexes_with_the_settings(
    db: Session, install: Install, capsys: pytest.CaptureFixture[str]
):
    first = install.ready("a.pdf")
    cli.main(["reindex"])
    install.assert_finished(db, first)
    assert "1 document" in capsys.readouterr().out


def test_the_command_says_plainly_what_is_not_reachable(
    db: Session, install: Install, monkeypatch: pytest.MonkeyPatch
):
    from research_assistant.config import get_settings

    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    get_settings.cache_clear()
    with pytest.raises(SystemExit) as ended:
        cli.main(["reindex"])
    message = str(ended.value)
    assert "reindex did not finish" in message and "Traceback" not in message


# ---- the whole table of a found piece ---------------------------------------------------------


def a_table_hit(install: Install) -> SearchHit:
    return next(hit for hit in install.search("model score dropout table") if hit.kind == "table")


def test_expand_table_returns_whole_table_when_small(db: Session, install: Install):
    reindex(install.services, say=quiet)
    install.ready("a.pdf", report(rows=60))  # in pieces, and under 1,500 tokens
    hit = a_table_hit(install)
    assert "model-0 |" not in hit.text or "model-59 |" not in hit.text  # a piece of it
    whole = SearchService(install.new).expand_table(install.user.id, hit)
    assert all(f"| model-{n} |" in whole.text for n in range(60))
    assert whole.text.startswith(f"{CAPTION}\n\n| Model | Dropout | Score |")
    assert replace(whole, text=hit.text) == hit


def test_expand_table_keeps_the_piece_when_table_is_large(db: Session, install: Install):
    reindex(install.services, say=quiet)
    install.ready("a.pdf", report(rows=300))
    hit = a_table_hit(install)
    service = SearchService(install.new)
    assert service.expand_table(install.user.id, hit) == hit
    assert service.expand_table(install.user.id, hit, max_tokens=100_000).text != hit.text


def test_expand_table_only_reads_the_asking_users_own_document(
    db: Session, install: Install, make_user: Callable[..., User]
):
    reindex(install.services, say=quiet)
    install.ready("a.pdf", report(rows=60))
    hit = a_table_hit(install)
    stranger = make_user("b@example.com")
    assert SearchService(install.new).expand_table(stranger.id, hit) == hit


def test_expand_table_leaves_text_and_unknown_tables_alone(db: Session, install: Install):
    reindex(install.services, say=quiet)
    install.ready("a.pdf", report(rows=60))
    service = SearchService(install.new)
    text = next(hit for hit in install.search() if hit.kind == "text")
    assert service.expand_table(install.user.id, text) == text
    table = a_table_hit(install)
    for wrong in (replace(table, table_index=7), replace(table, document_id=UUID(int=1))):
        assert service.expand_table(install.user.id, wrong) == wrong


# ---- a new installation -----------------------------------------------------------------------


def test_a_new_installation_splits_by_structure(
    db: Session, client: TestClient, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    assert set(db.scalars(select(Chunk.chunker))) == {"structural-v1"}
