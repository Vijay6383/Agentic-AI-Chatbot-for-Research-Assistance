"""Jobs, retries, deletions and answers that overlap. Each test stages one order of steps by
holding a step (a thread waits on an event the test sets), never by sleeping."""

import logging
import threading
from collections.abc import Callable
from datetime import timedelta
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from service_support import FrozenTime, drain_jobs, waiting_for_a_lock
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from test_job_worker import WAIT, Block, join_job_threads, take_over, wait_for
from test_jobs import (
    chunk_count,
    job_of,
    make_service,
    new_document,
    points,
    reload,
)
from test_thin_path import ask, upload

from research_assistant.api.routes import chats
from research_assistant.db.models import (
    Chat,
    Citation,
    Document,
    Job,
    Message,
    User,
)
from research_assistant.db.session import get_engine, session_scope
from research_assistant.jobs import handlers, queue
from research_assistant.jobs.handlers import NO_TEXT, Services
from research_assistant.jobs.worker import run_next
from research_assistant.search.index import ChunkIndex

MANY_PARAGRAPHS = b"".join(
    f"Paragraph number {n} says that setting {n} was changed once.\n\n".encode() for n in range(40)
)


def run_in_thread(target: Callable[[], Any]) -> threading.Thread:
    thread = threading.Thread(target=target)
    thread.start()
    return thread


def make_exhausted(db: Session, frozen_time: FrozenTime, document: Document) -> None:
    """The job of a document that is ready, as it looks when its worker died after the last
    attempt had made the document ready and before the job was marked done: running, third
    attempt, lease run out."""
    db.execute(
        update(Job)
        .where(Job.document_id == document.id)
        .values(
            status="running",
            attempts=queue.MAX_ATTEMPTS,
            lease_until=frozen_time() - timedelta(seconds=1),
        )
    )
    db.commit()


# ---- 1: a ready document is never touched by a failure ---------------------------------------


def test_a_ready_document_keeps_its_chunks_and_vectors_when_its_exhausted_job_is_settled(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: QdrantClient,
    frozen_time: FrozenTime,
    two_page_pdf_bytes: bytes,
):
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    assert run_next(services) is True
    assert reload(db, document).status == "ready"
    chunks, vectors = chunk_count(db), points(qdrant, index, document)
    assert chunks > 0 and vectors > 0
    make_exhausted(db, frozen_time, document)

    assert run_next(services) is True  # the job is settled ...
    ready = reload(db, document)
    assert ready.status == "ready" and ready.error is None  # ... and the document is not touched
    assert chunk_count(db) == chunks and points(qdrant, index, document) == vectors
    assert job_of(db, document).status == "done"  # the work was done: the job is done too
    assert run_next(services) is False


def test_settling_an_exhausted_job_gives_a_new_ownership_number(
    db: Session, make_user: Callable[..., User], frozen_time: FrozenTime
):
    """A third run that is still alive must not stay the owner of a job that was settled."""
    document = new_document(make_user())
    for _ in range(queue.MAX_ATTEMPTS):
        with session_scope() as session:
            third = queue.claim(session)
        assert third is not None
        frozen_time.advance(queue.LEASE_SECONDS + 1)
    with session_scope() as session:
        settled = queue.claim_exhausted(session)
    assert settled is not None and settled.attempts != third.attempts
    assert queue.attempts_used(settled) == queue.MAX_ATTEMPTS  # the attempts used stay the same
    for action in (queue.heartbeat, queue.finish, queue.require_owner):
        with session_scope() as session, pytest.raises(queue.LostJob):
            action(session, third)  # type: ignore[operator]
    assert job_of(db, document).status == "running"


# ---- 2: tidying up after a failure comes before the failure is visible -----------------------


def test_the_vectors_of_a_failed_document_are_removed_before_it_can_be_tried_again(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
):
    user = make_user()
    document = new_document(user)
    monkeypatch.setattr(handlers, "chunk_fixed", lambda *a, **k: [])  # no text: fails for good
    inside, go = threading.Event(), threading.Event()
    real_remove = ChunkIndex.remove_document

    def remove_after_blocking(self: ChunkIndex, document_id: UUID) -> None:
        inside.set()
        assert go.wait(WAIT)
        real_remove(self, document_id)

    monkeypatch.setattr(ChunkIndex, "remove_document", remove_after_blocking)
    thread = run_in_thread(lambda: run_next(services))
    assert inside.wait(WAIT)  # worker 1 is removing the vectors, the job is still its own
    shown = reload(db, document)
    assert shown.status == "processing"  # no failure to retry yet, so no second worker either
    assert make_service().retry(user.id, document.id).status == "processing"
    assert job_of(db, document).status == "running"
    go.set()
    thread.join(WAIT)
    failed = reload(db, document)
    assert (failed.status, failed.error) == ("failed", NO_TEXT)
    assert job_of(db, document).status == "failed"


def test_a_failed_removal_of_the_vectors_does_not_keep_the_document_from_failing(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    document = new_document(make_user())
    monkeypatch.setattr(handlers, "chunk_fixed", lambda *a, **k: [])

    def qdrant_away(self: ChunkIndex, document_id: UUID) -> None:
        raise RuntimeError("password=hunter2 is in this text")

    monkeypatch.setattr(ChunkIndex, "remove_document", qdrant_away)
    caplog.set_level(logging.INFO)
    assert run_next(services) is True
    assert reload(db, document).status == "failed"  # it cannot be searched, so it can fail
    assert job_of(db, document).status == "failed"
    assert "RuntimeError" in caplog.text and "hunter2" not in caplog.text


# ---- 3: deleting while an answer cites the document -------------------------------------------


def test_a_citation_that_is_not_committed_yet_is_blanked_when_the_document_is_deleted(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    assert run_next(services) is True
    with session_scope() as session:
        chat = Chat(user_id=user.id, title="t")
        session.add(chat)
        session.flush()
        question = Message(chat_id=chat.id, role="assistant", content="a", status="done")
        session.add(question)
        session.flush()
        message_id = question.id
    make_service().delete(user.id, document.id)  # the document is "deleting" ...
    saving = Session(get_engine())  # ... and an answer that cites it is being saved
    citation = Citation(
        message_id=message_id,
        marker=1,
        kind="document",
        document_id=document.id,
        filename="paper.pdf",
        excerpt="The text of the document.",
    )
    saving.add(citation)
    saving.flush()  # not committed yet
    thread = run_in_thread(lambda: run_next(services))  # the delete job
    try:
        wait_for(waiting_for_a_lock, "the deletion waiting for the answer that is being saved")
    finally:
        saving.commit()
    thread.join(WAIT)
    assert not thread.is_alive()
    db.expire_all()
    kept = db.scalars(select(Citation)).one()
    assert (kept.excerpt, kept.document_id, kept.filename) == (None, None, "paper.pdf")
    saving.close()


def answer_then(monkeypatch: pytest.MonkeyPatch, between: Callable[[], None]) -> None:
    """Run ``between`` after the answer is made and before it is saved."""
    real = chats.answer_question

    def answer_question(*args: Any, **kwargs: Any) -> Any:
        answer = real(*args, **kwargs)
        between()
        return answer

    monkeypatch.setattr(chats, "answer_question", answer_question)


def test_an_answer_citing_a_document_that_is_gone_is_saved_without_it(
    client: TestClient,
    db: Session,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    owner = db.get_one(Document, UUID(doc["id"])).user_id

    def delete_it() -> None:
        make_service().delete(owner, UUID(doc["id"]))
        drain_jobs(client.app)  # type: ignore[arg-type]

    answer_then(monkeypatch, delete_it)
    chat_id = client.post("/chats").json()["id"]
    answer = ask(client, "What dropout rate was used?", chat_id)  # not a 500
    [citation] = answer["citations"]
    assert citation["filename"] == "paper.pdf" and citation["page_start"] == 2
    assert citation["document_id"] is None and citation["excerpt"] is None
    saved = client.get(f"/chats/{chat_id}").json()["messages"]
    assert [m["role"] for m in saved] == ["user", "assistant"]  # the question is kept too


def test_an_answer_citing_a_document_that_is_being_deleted_keeps_no_text_of_it(
    client: TestClient,
    db: Session,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    owner = db.get_one(Document, UUID(doc["id"])).user_id
    answer_then(monkeypatch, lambda: make_service().delete(owner, UUID(doc["id"])))
    answer = ask(client, "What dropout rate was used?")
    [citation] = answer["citations"]
    assert citation["document_id"] is None and citation["excerpt"] is None
    assert citation["filename"] == "paper.pdf"
    drain_jobs(client.app)  # type: ignore[arg-type]  # the deletion still goes through
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Document)) == 0
    assert db.scalars(select(Citation.excerpt)).all() == [None]


# ---- 4: cleanup that failed is queued as a delete job -----------------------------------------


def lost_run_of_a_deleted_document(
    db: Session,
    user: User,
    document: Document,
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Block, threading.Thread]:
    """Run A is embedding; run B takes the job; the document is deleted and its delete job is
    done. Run A is released by the caller, and then finds the document gone."""
    block = Block(monkeypatch)
    thread = block.run_in_thread(services)
    take_over(db, document)
    make_service().delete(user.id, document.id)
    assert run_next(services) is True  # the delete job
    return block, thread


def delete_jobs(db: Session, document: Document, *statuses: str) -> list[Job]:
    db.expire_all()
    return list(
        db.scalars(
            select(Job).where(
                Job.document_id == document.id,
                Job.kind == "delete",
                Job.status.in_(statuses or ("queued", "running", "done", "failed")),
            )
        )
    )


def test_vectors_that_could_not_be_removed_for_a_deleted_document_are_queued_for_removal(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    block, thread = lost_run_of_a_deleted_document(db, user, document, services, monkeypatch)
    real_remove = ChunkIndex.remove_document

    def qdrant_away(self: ChunkIndex, document_id: UUID) -> None:
        raise RuntimeError("Qdrant is away")

    monkeypatch.setattr(ChunkIndex, "remove_document", qdrant_away)
    block.go.set()  # run A writes its batch, finds the document gone, and cannot clean up
    thread.join(WAIT)
    join_job_threads()
    assert points(qdrant, index, document) > 0  # the vectors are there ...
    assert len(delete_jobs(db, document, "queued")) == 1  # ... and a job will remove them

    monkeypatch.setattr(ChunkIndex, "remove_document", real_remove)
    assert run_next(services) is True
    assert points(qdrant, index, document) == 0
    assert run_next(services) is False


def test_only_one_removal_is_queued_while_one_is_waiting(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    block, thread = lost_run_of_a_deleted_document(db, user, document, services, monkeypatch)

    def qdrant_away(self: ChunkIndex, document_id: UUID) -> None:
        raise RuntimeError("Qdrant is away")

    monkeypatch.setattr(ChunkIndex, "remove_document", qdrant_away)
    block.go.set()
    thread.join(WAIT)
    join_job_threads()
    with session_scope() as session:  # the same failure again, from another run
        handlers.queue_removal(session, document.id)
    assert len(delete_jobs(db, document, "queued")) == 1


# ---- 8: a run for a deleted document stops at its next step ---------------------------------


def test_a_run_stops_at_its_next_step_when_its_document_is_deleted(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: QdrantClient,
    files_dir: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(handlers, "EMBED_BATCH", 1)  # one step for every chunk
    user = make_user()
    document = new_document(user, MANY_PARAGRAPHS)
    block = Block(monkeypatch)
    thread = block.run_in_thread(services)  # inside the first step
    make_service().delete(user.id, document.id)  # the person deletes it now
    block.go.set()
    thread.join(WAIT)
    assert not thread.is_alive()
    assert block.calls == 1  # it did not go on to the other steps
    assert points(qdrant, index, document) == 0  # what it wrote is removed
    assert job_of(db, document).status == "done"  # and the job ended as done
    assert run_next(services) is True  # the delete job
    db.expire_all()
    assert db.get(Document, document.id) is None and list(files_dir.iterdir()) == []


# ---- 9: one person cannot make another's document wait ----------------------------------------


def test_asking_for_a_document_of_someone_else_does_not_wait_for_its_lock(
    db: Session, make_user: Callable[..., User]
):
    owner, other = make_user("owner@example.com"), make_user("other@example.com")
    document = new_document(owner)
    holder = Session(get_engine())
    holder.scalars(select(Document).where(Document.id == document.id).with_for_update()).one()
    errors: list[BaseException] = []

    def ask_for_it() -> None:
        try:
            make_service().retry(other.id, document.id)
        except BaseException as error:
            errors.append(error)

    thread = run_in_thread(ask_for_it)
    thread.join(10)
    waited = thread.is_alive()
    holder.rollback()  # whatever happened, let it go
    thread.join(WAIT)
    holder.close()
    assert not waited, "the request waited for a lock on a document that is not the person's"
    assert [getattr(e, "status", None) for e in errors] == [404]
