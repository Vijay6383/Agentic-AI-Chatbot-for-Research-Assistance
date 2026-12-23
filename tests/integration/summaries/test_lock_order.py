"""A chat can be deleted at any moment, also while the worker or the API writes to its messages.
Two that lock the same rows in opposite orders stop each other, and the database ends one of them
with an error. These tests hold the locks at the very moment that matters: no luck is needed."""

import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from service_support import wait_until, waiting_for_a_lock
from sqlalchemy import event, select
from sqlalchemy.orm import Session
from summary_support import Piece

from research_assistant.api.routes.chats import delete_chat
from research_assistant.db.models import Chat, Citation, Document, Job, Message, Summary
from research_assistant.db.session import get_engine, session_scope
from research_assistant.jobs.handlers import Run, Services, delete_document
from research_assistant.summaries.replies import link
from research_assistant.summaries.service import SummaryService, end_in_failure
from research_assistant.summaries.statements import Written

CITED = {
    "marker": 1, "chunk_id": "0" * 32, "kind": "text", "text": "Sparrows.", "page_start": 1,
    "page_end": 1, "section": None, "label": None,
}  # fmt: skip


class Rows:
    """A chat about one document that has a summary."""

    def __init__(self, db: Session, owner: UUID, document: UUID) -> None:
        self.db, self.owner, self.document = db, owner, document
        chat, summary = Chat(user_id=owner, title="t"), Summary(document_id=document, model="m")
        db.add_all([chat, summary])
        db.commit()
        self.chat, self.summary = chat.id, summary.id

    def summary_is(self, status: str) -> None:
        summary = self.db.get_one(Summary, self.summary)
        summary.status, summary.text = status, "Sparrows [1]."
        summary.citations = [CITED]
        self.db.commit()

    def reply(self, status: str = "pending", *, summary: bool = False, cites: bool = False) -> UUID:
        reply = Message(
            chat_id=self.chat, role="assistant", content="", status=status,
            summary_id=self.summary if summary else None,
        )  # fmt: skip
        self.db.add(reply)
        self.db.flush()
        if cites:
            cited = Citation(
                message_id=reply.id, marker=1, kind="document", document_id=self.document,
                filename="paper.pdf", excerpt="Sparrows.",
            )  # fmt: skip
            self.db.add(cited)
        self.db.commit()
        return reply.id

    def delete_chat(self) -> None:
        delete_chat(self.chat, SimpleNamespace(id=self.owner))  # type: ignore[arg-type]


@pytest.fixture
def rows(db: Session, alice: UUID, add: Callable[..., UUID]) -> Rows:
    return Rows(db, alice, add(alice, Piece("Sparrows.")))


@pytest.fixture
def remove_document(db: Session, worker: Services, rows: Rows) -> Callable[[], None]:
    """The job that deletes the document, as the worker runs it."""

    def remove() -> None:
        with session_scope() as session:
            session.get_one(Document, rows.document).status = "deleting"
        job = Job(kind="delete", document_id=rows.document)
        delete_document(job, Run(worker, threading.Event(), threading.Event()))

    return remove


@contextmanager
def just_before(statement: str, time: int, act: Callable[[], None]) -> Iterator[None]:
    """``act`` when a statement that begins like this is about to run for the ``time``-th time."""
    seen = 0

    def look(_connection: Any, _cursor: Any, sql: str, *_: Any) -> None:
        nonlocal seen
        if sql.startswith(statement):
            seen += 1
            if seen == time:
                act()

    event.listen(get_engine(), "before_cursor_execute", look)
    try:
        yield
    finally:
        event.remove(get_engine(), "before_cursor_execute", look)
    assert seen >= time, f"{statement} ran {seen} times"


@pytest.mark.parametrize(
    "replies",
    [
        [{"status": "done", "cites": True}, {"status": "done", "cites": True}],
        [{"status": "done", "cites": True, "summary": True}],
        [{"status": "done", "cites": True}, {"summary": True}],
    ],
    ids=["ordinary answers", "the answer of a summary", "a reply that waits"],
)
def test_a_document_and_a_chat_about_it_can_be_deleted_at_once(
    db: Session,
    rows: Rows,
    remove_document: Callable[[], None],
    replies: list[dict[str, Any]],
):
    for reply in replies:
        rows.reply(**reply)
    with ThreadPoolExecutor(1) as pool:
        deleted: list[Future[None]] = []

        def delete_the_chat() -> None:
            deleted.append(pool.submit(rows.delete_chat))
            wait_until(waiting_for_a_lock, "the deletion of the chat waiting")

        # The citations and replies are changed; what the database changes with the document is not.
        with just_before("DELETE FROM documents", 1, delete_the_chat):
            remove_document()
        deleted[0].result(20)
    for table in (Document, Summary, Chat, Message, Citation):
        assert db.scalars(select(table)).all() == []


def test_a_chat_can_be_deleted_while_its_reply_gets_a_finished_summary(db: Session, rows: Rows):
    rows.summary_is("ready")
    reply = rows.reply()
    with ThreadPoolExecutor(1) as pool:
        deleted: list[Future[None]] = []

        def delete_the_chat() -> None:
            deleted.append(pool.submit(rows.delete_chat))
            wait_until(waiting_for_a_lock, "the deletion of the chat waiting")

        # The reply is linked, and not filled in yet.
        with just_before("UPDATE messages", 2, delete_the_chat):
            link(reply, rows.summary)
        deleted[0].result(20)
    assert db.scalars(select(Message)).all() == []


@pytest.mark.parametrize("who", ["link", "finish", "fail", "delete the document"])
def test_who_waits_for_a_chat_holds_nothing_of_it(
    db: Session,
    rows: Rows,
    service: SummaryService,
    remove_document: Callable[[], None],
    who: str,
):
    """The chat is about to be deleted, and its messages and citations come next."""
    rows.reply("done", cites=True)
    waits = [rows.reply(summary=True), rows.reply(summary=True)]

    def fail() -> None:
        with session_scope() as session:
            end_in_failure(session, rows.summary, "Why.")

    act: Callable[[], None] = {
        "link": lambda: link(waits[0], rows.summary),
        "finish": lambda: service._finish(rows.summary, Written("Late.", []), lambda session: None),
        "fail": fail,
        "delete the document": remove_document,
    }[who]
    with ThreadPoolExecutor(1) as pool, Session(get_engine()) as deletion:
        deletion.scalars(select(Chat).where(Chat.id == rows.chat).with_for_update()).one()
        acting = pool.submit(act)
        try:
            wait_until(waiting_for_a_lock, f"{who} waiting for the chat")
            for table in (Message, Citation):
                deletion.scalars(select(table).with_for_update(nowait=True)).all()
        finally:
            deletion.rollback()
        acting.result(20)
