"""Background jobs: a document and its job are saved together, a worker (here run inside the test
process, one job at a time) processes them, and every race is staged by controlling the order of
steps, never by waiting."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from service_support import FrozenTime, drain_jobs, services_for
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from test_api_edges import FlakyQdrant, count_points
from test_thin_path import ask, upload

from research_assistant.config import get_settings
from research_assistant.db.models import Chunk, Citation, Document, Job, User
from research_assistant.db.session import session_scope
from research_assistant.documents.service import DocumentService
from research_assistant.documents.storage import FileStore
from research_assistant.jobs import queue
from research_assistant.jobs.handlers import GENERIC_FAILURE, NO_TEXT, Services
from research_assistant.jobs.worker import run_next, work_until_idle
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex

NOTE = b"The dropout rate was 0.1.\n\nIt was chosen after a short search of the settings.\n"


def make_service() -> DocumentService:
    settings = get_settings()
    return DocumentService(FileStore(settings.files_dir), settings)


def new_document(user: User, data: bytes = NOTE, name: str = "notes.txt") -> Document:
    return make_service().create(user.id, name, data)


def job_of(db: Session, document: Document, kind: str = "process") -> Job:
    db.expire_all()
    return db.scalars(
        select(Job).where(Job.document_id == document.id, Job.kind == kind).order_by(Job.created_at)
    ).one()


def reload(db: Session, document: Document) -> Document:
    db.expire_all()
    return db.get_one(Document, document.id)


def points(qdrant: QdrantClient, index: ChunkIndex, document: Document) -> int:
    return count_points(qdrant, index, str(document.id))


def chunk_count(db: Session) -> int:
    db.expire_all()
    return db.scalar(select(func.count()).select_from(Chunk)) or 0


def break_adding(monkeypatch: pytest.MonkeyPatch, *, after_writing: bool = True) -> list[int]:
    """Make ``ChunkIndex.add`` fail. Its error text holds things that must never be shown."""
    real_add = ChunkIndex.add
    calls: list[int] = []

    def add_then_fail(self: ChunkIndex, **kwargs: Any) -> None:
        calls.append(1)
        if after_writing:
            real_add(self, **kwargs)  # the vectors are in Qdrant when it fails
        raise RuntimeError("password=hunter2 at postgresql://me:hunter2@db/x: boom")

    monkeypatch.setattr(ChunkIndex, "add", add_then_fail)
    return calls


# ---- the document and its job are saved together ----------------------------------------------


def test_document_and_job_are_created_together(
    db: Session, make_user: Callable[..., User], files_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    user = make_user()
    document = new_document(user)
    job = job_of(db, document)
    assert (document.status, job.status, job.attempts, job.kind) == (
        "queued",
        "queued",
        0,
        "process",
    )
    assert (files_dir / str(document.id)).read_bytes() == NOTE  # the file is there before the job

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the queue is broken")

    monkeypatch.setattr(queue, "enqueue", refuse)
    with pytest.raises(RuntimeError, match="queue is broken"):
        make_service().create(user.id, "other.txt", b"Something else entirely.\n")
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Document)) == 1  # no row without a job
    assert [p.name for p in files_dir.iterdir()] == [str(document.id)]  # and no file either


def test_a_commit_that_fails_leaves_no_file_behind(
    db: Session, make_user: Callable[..., User], files_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from research_assistant.db.session import get_engine
    from research_assistant.documents import service as service_module

    @contextmanager
    def commit_that_fails() -> Iterator[Session]:
        session = Session(get_engine(), expire_on_commit=False)
        try:
            yield session
            raise RuntimeError("the commit failed")
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    user = make_user()
    monkeypatch.setattr(service_module, "session_scope", commit_that_fails)
    with pytest.raises(RuntimeError, match="the commit failed"):
        new_document(user)
    assert not files_dir.exists() or list(files_dir.iterdir()) == []
    assert db.scalar(select(func.count()).select_from(Document)) == 0


# ---- claiming ---------------------------------------------------------------------------------


def test_two_workers_never_claim_the_same_job(db: Session, make_user: Callable[..., User]):
    user = make_user()
    documents = [new_document(user, f"Text number {n}.\n".encode(), f"{n}.txt") for n in range(8)]
    claimed: list[UUID] = []
    guard = threading.Lock()
    start = threading.Barrier(4, timeout=30)

    def worker() -> None:
        start.wait()
        while True:
            with session_scope() as session:
                job = queue.claim(session)
            if job is None:
                return
            with guard:
                claimed.append(job.id)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(claimed) == len(set(claimed)) == len(documents)  # each job exactly once


def test_a_job_that_another_worker_holds_locked_is_skipped_not_waited_for(
    db: Session, make_user: Callable[..., User]
):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session as OrmSession
    from sqlalchemy.pool import NullPool

    from research_assistant.db.session import get_engine

    # An engine of its own: ``claim`` commits, and a ``SET`` that is committed would stay on a
    # pooled connection of the shared engine and reach later tests.
    own = create_engine(get_engine().url, poolclass=NullPool)

    user = make_user()
    first = job_of(db, new_document(user, b"One.\n", "one.txt"))
    second = job_of(db, new_document(user, b"Two.\n", "two.txt"))
    with OrmSession(own) as holder, OrmSession(own) as other:
        # Without SKIP LOCKED the claim would wait for the lock for ever: fail instead of hang.
        other.execute(text("SET lock_timeout = '2s'"))
        held = holder.scalars(
            select(Job).where(Job.id == first.id).with_for_update()
        ).one()  # another worker is in the middle of claiming it
        assert held.id == first.id
        claimed = queue.claim(other)
        assert claimed is not None and claimed.id == second.id  # it went on to the next one
        assert queue.claim(other) is None  # and the locked one is not waited for
        holder.rollback()
    own.dispose()
    with get_engine().connect() as connection:  # nothing reached the shared connections
        assert connection.scalar(text("SHOW lock_timeout")) == "0"


def test_job_from_dead_worker_is_picked_up_after_lease(
    db: Session, make_user: Callable[..., User], frozen_time: FrozenTime
):
    user = make_user()
    new_document(user)
    with session_scope() as first_worker:
        first = queue.claim(first_worker)  # the job the first worker holds, as it saw it
    assert first is not None and first.attempts == 1
    frozen_time.advance(queue.LEASE_SECONDS - 1)
    assert queue.claim(db) is None  # the lease has not run out
    frozen_time.advance(2)
    with session_scope() as other_worker:  # its own session: its own picture of the row
        second = queue.claim(other_worker)  # the worker died: nobody extended the lease
    assert second is not None and second.id == first.id and second.attempts == 2
    for change in (queue.heartbeat, queue.finish):
        with pytest.raises(queue.LostJob):
            change(db, first)  # the first worker, if it is still alive, has lost the job


def test_heartbeat_extends_the_lease_so_a_live_worker_keeps_its_job(
    db: Session, make_user: Callable[..., User], frozen_time: FrozenTime
):
    user = make_user()
    new_document(user)
    job = queue.claim(db)
    assert job is not None
    for _ in range(3):
        frozen_time.advance(queue.LEASE_SECONDS - 10)
        queue.heartbeat(db, job)
        assert queue.claim(db) is None  # always still leased
    frozen_time.advance(queue.LEASE_SECONDS + 1)
    assert queue.claim(db) is not None  # until the beats stop


def test_a_job_whose_lease_ran_out_after_its_last_attempt_is_not_claimed_again(
    db: Session, make_user: Callable[..., User], frozen_time: FrozenTime, services: Services
):
    user = make_user()
    document = new_document(user)
    for _ in range(queue.MAX_ATTEMPTS):  # a file that kills its worker every time
        assert queue.claim(db) is not None
        frozen_time.advance(queue.LEASE_SECONDS + 1)
    assert queue.claim(db) is None  # not a fourth time
    assert run_next(services) is True  # it is settled instead
    job = job_of(db, document)
    assert (job.status, queue.attempts_used(job)) == ("failed", 3)  # still three attempts used
    failed = reload(db, document)
    assert failed.status == "failed" and failed.error == GENERIC_FAILURE
    assert run_next(services) is False


# ---- failing ----------------------------------------------------------------------------------


def test_third_failure_marks_document_failed_with_message(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: QdrantClient,
    frozen_time: FrozenTime,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level("INFO")
    user = make_user()
    document = new_document(user)
    break_adding(monkeypatch)
    for pause in queue.RETRY_PAUSES:  # 30 s, then 120 s
        assert run_next(services) is True
        job = job_of(db, document)
        assert job.status == "queued" and job.error == GENERIC_FAILURE
        assert reload(db, document).status == "processing"  # not failed yet
        frozen_time.advance(pause - 1)
        assert run_next(services) is False  # the pause has not passed
        frozen_time.advance(1)
    assert run_next(services) is True
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("failed", 3)
    failed = reload(db, document)
    assert failed.status == "failed" and failed.progress == 0
    assert failed.error == "Something went wrong while reading this file. You can try again."
    assert chunk_count(db) == 0 and points(qdrant, index, document) == 0
    assert (get_settings().files_dir / str(document.id)).is_file()  # kept: a retry needs it
    assert "hunter2" not in caplog.text and "hunter2" not in (job.error or "")  # library text
    assert "RuntimeError" in caplog.text  # but the kind of error and the attempt are logged


def test_permanent_error_is_not_retried(
    db: Session, make_user: Callable[..., User], services: Services, frozen_time: FrozenTime
):
    user = make_user()
    document = new_document(user, b"   \n\n   \n", "blank.txt")
    assert run_next(services) is True
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("failed", 1)
    failed = reload(db, document)
    assert failed.status == "failed" and failed.error == NO_TEXT  # its own text is shown
    frozen_time.advance(10_000)
    assert run_next(services) is False  # nothing is queued again


def test_a_damaged_pdf_is_permanent_and_logs_no_file_text(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level("INFO")
    user = make_user()
    document = new_document(user, b"%PDF-1.4\nSECRETWORDS this is not a pdf at all", "x.pdf")
    run_next(services)
    assert job_of(db, document).attempts == 1
    assert "could not be read" in (reload(db, document).error or "")
    assert "PDF could not be read" in caplog.text and "SECRETWORDS" not in caplog.text


# ---- half-finished work -----------------------------------------------------------------------


def test_rerunning_a_half_finished_job_leaves_no_duplicates(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    frozen_time: FrozenTime,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    real_add = ChunkIndex.add
    calls = break_adding(monkeypatch)  # chunks and vectors are written, then it fails
    run_next(services)
    assert calls and chunk_count(db) > 0 and points(qdrant, index, document) > 0
    written = chunk_count(db)

    monkeypatch.setattr(ChunkIndex, "add", real_add)
    frozen_time.advance(31)
    run_next(services)
    assert reload(db, document).status == "ready"
    assert chunk_count(db) == written  # replaced, not added to
    assert points(qdrant, index, document) == written  # same IDs: overwritten


def test_a_second_run_over_a_ready_document_changes_nothing(
    db: Session, make_user: Callable[..., User], services: Services, frozen_time: FrozenTime
):
    """A worker died after the document became ready and before the job was marked done."""
    user = make_user()
    document = new_document(user)
    run_next(services)
    assert reload(db, document).status == "ready"
    before = chunk_count(db)
    db.execute(
        Job.__table__.update().values(status="running", lease_until=frozen_time() - timedelta(1))
    )
    db.commit()
    assert run_next(services) is True  # the job is claimed again and finds nothing to do
    assert reload(db, document).status == "ready" and chunk_count(db) == before
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("done", 2)


# ---- searchable only when ready ---------------------------------------------------------------


def test_document_is_not_searchable_until_ready(
    client: TestClient, db: Session, monkeypatch: pytest.MonkeyPatch, two_page_pdf_bytes: bytes
):
    posted = client.post("/documents", files={"file": ("paper.pdf", two_page_pdf_bytes)})
    assert posted.status_code == 202 and posted.json()["status"] == "queued"
    assert ask(client, "What dropout rate was used?")["label"] == "not_found"  # nothing yet

    during: list[str] = []
    real_add = ChunkIndex.add

    def add_then_ask(self: ChunkIndex, **kwargs: Any) -> None:
        real_add(self, **kwargs)  # the vectors are in the index, the chunks are in Postgres ...
        during.append(
            ask(client, "What dropout rate was used?")["label"]
        )  # ... but it is not ready

    monkeypatch.setattr(ChunkIndex, "add", add_then_ask)
    drain_jobs(client.app)  # type: ignore[arg-type]
    assert during and set(during) == {"not_found"}
    assert client.get(f"/documents/{posted.json()['id']}").json()["status"] == "ready"
    assert ask(client, "What dropout rate was used?")["label"] == "documents"


# ---- deleting ---------------------------------------------------------------------------------


def test_delete_during_processing_leaves_nothing_behind(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: QdrantClient,
    files_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    real_add = ChunkIndex.add
    between: list[bool] = []

    def add_then_delete(self: ChunkIndex, **kwargs: Any) -> None:
        real_add(self, **kwargs)  # embedded and written ...
        if not between:
            make_service().delete(user.id, document.id)  # ... and now the person deletes it,
            between.append(run_next(services))  # and the worker runs the delete job
            assert (
                points(qdrant, index, document) == 0 and not (files_dir / str(document.id)).exists()
            )
            real_add(self, **kwargs)  # the run still in progress writes its vectors once more

    monkeypatch.setattr(ChunkIndex, "add", add_then_delete)
    run_next(services)  # ... before the final change to "ready"
    assert between == [True]
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Document)) == 0  # no row
    assert chunk_count(db) == 0
    assert points(qdrant, index, document) == 0  # no vectors
    assert list(files_dir.iterdir()) == []  # no file, and no .partial
    assert {j.status for j in db.scalars(select(Job))} == {"done"}  # both jobs ended


def test_deleting_while_the_process_job_is_still_queued_also_leaves_nothing(
    db: Session, make_user: Callable[..., User], services: Services, files_dir: Path
):
    user = make_user()
    document = new_document(user)
    make_service().delete(user.id, document.id)
    assert work_until_idle(services) == 2  # the process job finds nothing to do; the delete job
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Document)) == 0
    assert list(files_dir.iterdir()) == []
    assert {j.status for j in db.scalars(select(Job))} == {"done"}


def test_deleted_document_citation_loses_its_excerpt(
    client: TestClient, db: Session, two_page_pdf_bytes: bytes
):
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    chat_id = client.post("/chats").json()["id"]
    answer = ask(client, "What dropout rate was used?", chat_id)
    assert "dropout rate of 0.1" in answer["citations"][0]["excerpt"]

    deleted = client.delete(f"/documents/{doc['id']}")
    assert deleted.status_code == 202
    assert client.get(f"/documents/{doc['id']}").status_code == 404  # hidden at once
    assert client.get("/documents").json() == []
    drain_jobs(client.app)  # type: ignore[arg-type]

    [citation] = client.get(f"/chats/{chat_id}").json()["messages"][1]["citations"]
    assert citation["excerpt"] is None  # the text of the deleted file is gone ...
    assert citation["filename"] == "paper.pdf" and citation["page_start"] == 2  # ... the rest stays
    assert citation["document_id"] is None
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Document)) == 0
    assert db.scalar(select(func.count()).select_from(Citation)) == 1


# ---- failed documents start again -------------------------------------------------------------


def test_reupload_of_failed_document_starts_again(
    client: TestClient,
    db: Session,
    frozen_time: FrozenTime,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    real_add = ChunkIndex.add
    break_adding(monkeypatch)
    posted = upload(client, "paper.pdf", two_page_pdf_bytes, work=False)
    while drain_jobs(client.app):  # type: ignore[arg-type]
        frozen_time.advance(121)
    assert client.get(f"/documents/{posted['id']}").json()["status"] == "failed"
    old = job_of(db, Document(id=UUID(posted["id"])))
    assert old.attempts == 3

    monkeypatch.setattr(ChunkIndex, "add", real_add)
    again = client.post("/documents", files={"file": ("renamed.pdf", two_page_pdf_bytes)})
    assert again.status_code == 202
    assert again.json()["id"] == posted["id"] and again.json()["status"] == "queued"
    assert again.json()["error"] is None and again.json()["progress"] == 0
    db.expire_all()
    jobs = db.scalars(select(Job).order_by(Job.created_at)).all()
    assert [(j.status, j.attempts) for j in jobs] == [
        ("failed", 3),
        ("queued", 0),
    ]  # fresh attempts
    drain_jobs(client.app)  # type: ignore[arg-type]
    assert client.get(f"/documents/{posted['id']}").json()["status"] == "ready"


# ---- services that go away --------------------------------------------------------------------


def test_qdrant_down_retries_then_recovers(
    db: Session,
    make_user: Callable[..., User],
    qdrant: QdrantClient,
    embedder: Embedder,
    index: ChunkIndex,
    files_dir: Path,
    frozen_time: FrozenTime,
):
    flaky = FlakyQdrant(qdrant)
    flaky.down = False
    flaky_index = ChunkIndex(flaky, embedder, get_settings().chunker)  # type: ignore[arg-type]
    flaky_index.ensure()
    services = services_for(flaky_index, embedder)
    user = make_user()
    document = new_document(user)

    flaky.down = True
    assert run_next(services) is True  # Qdrant does not answer
    assert job_of(db, document).status == "queued"
    assert reload(db, document).status == "processing"
    assert run_next(services) is False  # it waits 30 s

    flaky.down = False  # Qdrant is back
    frozen_time.advance(30)
    assert run_next(services) is True
    assert reload(db, document).status == "ready"
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("done", 2)
    assert points(qdrant, flaky_index, document) == chunk_count(db) > 0
