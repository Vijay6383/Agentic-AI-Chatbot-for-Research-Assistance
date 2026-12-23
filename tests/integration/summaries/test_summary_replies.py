"""The replies that wait for a summary: linked by the API, filled in by whoever comes last."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from uuid import UUID, uuid4

import pytest
from service_support import wait_until, waiting_for_a_lock
from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from summary_support import Piece, reload

from research_assistant.agent.llm import ScriptedLLM
from research_assistant.db.models import Chat, Citation, Job, Message, Summary
from research_assistant.db.session import get_engine, session_scope
from research_assistant.documents.service import DocumentService
from research_assistant.errors import ChatDeleted, UserFacingError
from research_assistant.jobs.handlers import Services
from research_assistant.jobs.worker import work_until_idle
from research_assistant.summaries.replies import DOCUMENT_DELETED, link, lock_summary
from research_assistant.summaries.service import SummaryService, end_in_failure


@pytest.fixture
def pending(db: Session, alice: UUID) -> Callable[[], UUID]:
    """``pending()`` adds a reply that is still to come, and gives its ID."""
    chat = Chat(user_id=alice, title="t")
    db.add(chat)
    db.commit()

    def add_reply() -> UUID:
        reply = Message(chat_id=chat.id, role="assistant", content="", status="pending")
        db.add(reply)
        db.commit()
        return reply.id

    return add_reply


def reply_of(db: Session, reply_id: UUID) -> tuple[str, str, str | None, list[int]]:
    db.rollback()
    reply = db.get_one(Message, reply_id, populate_existing=True)
    citations = db.scalars(select(Citation).where(Citation.message_id == reply_id))
    return reply.status, reply.content, reply.label, sorted(c.marker for c in citations)


@pytest.mark.parametrize("ends", ["ready", "failed"])
def test_a_reply_is_filled_in_whichever_comes_first(
    db: Session,
    scripted_llm: ScriptedLLM,
    service: SummaryService,
    worker: Services,
    add: Callable[..., UUID],
    alice: UUID,
    pending: Callable[[], UUID],
    ends: str,
):
    document = add(alice, Piece("Sparrows.", 3, "Birds", "Table 1"))
    asked = service.request(alice, document)
    before, after, other = pending(), pending(), pending()
    link(before, asked.id)
    assert reply_of(db, before)[0] == "pending"
    failure = UserFacingError("No more today.", status=429)
    scripted_llm.responses[:] = ["Sparrows [1]." if ends == "ready" else failure]
    work_until_idle(worker)
    link(after, asked.id)
    expected = {
        "ready": ("done", "Sparrows [1].", "documents", [1]),
        "failed": ("failed", "No more today.", None, []),
    }[ends]
    assert reply_of(db, before) == reply_of(db, after) == expected
    assert reply_of(db, other)[0] == "pending"
    if ends == "ready":
        citation = db.scalars(select(Citation).where(Citation.message_id == before)).one()
        assert (citation.document_id, citation.filename, citation.kind) == (
            document, "paper.pdf", "document",
        )  # fmt: skip
        place = (citation.page_start, citation.section, citation.label, citation.excerpt)
        assert place == (3, "Birds", "Table 1", "Sparrows.")


@pytest.mark.parametrize("first", ["worker", "link"])
def test_the_end_of_a_summary_and_a_link_wait_for_each_other(
    db: Session,
    service: SummaryService,
    add: Callable[..., UUID],
    alice: UUID,
    pending: Callable[[], UUID],
    first: str,
):
    """The one that comes second sees what the first has done, however close they are."""
    asked, reply = service.request(alice, add(alice, Piece("Sparrows."))), pending()
    failing = partial(end_in_failure, summary_id=asked.id, message="Why.")

    def fail() -> None:
        with session_scope() as session:
            failing(session)

    with ThreadPoolExecutor(1) as pool, Session(get_engine()) as session:
        if first == "worker":
            failing(session)
            second = pool.submit(link, reply, asked.id)
        else:
            summary = lock_summary(session, asked.id)
            assert summary is not None
            session.get_one(Message, reply, with_for_update=True).summary_id = asked.id
            session.flush()
            second = pool.submit(fail)
        wait_until(waiting_for_a_lock, "the second one waiting")
        session.commit()
        second.result(20)
    assert reply_of(db, reply) == ("failed", "Why.", None, [])


def test_deleting_the_document_ends_the_replies_that_wait(
    db: Session,
    service: SummaryService,
    worker: Services,
    add: Callable[..., UUID],
    alice: UUID,
    pending: Callable[[], UUID],
):
    document = add(alice, Piece("Sparrows."))
    asked, waiting, too_late = service.request(alice, document), pending(), pending()
    link(waiting, asked.id)
    DocumentService(worker.store, worker.settings).delete(alice, document)
    with pytest.raises(UserFacingError, match="was deleted before its summary was finished"):
        link(too_late, asked.id)
    work_until_idle(worker)  # the summary's own job finds nothing to do
    assert reply_of(db, waiting) == ("failed", DOCUMENT_DELETED, None, [])
    assert db.scalars(select(Summary)).all() == []
    db.rollback()
    assert db.get_one(Message, waiting).summary_id is None
    assert {job.status for job in db.scalars(select(Job))} == {"done"}
    with pytest.raises(UserFacingError, match="was deleted before its summary was finished"):
        link(too_late, asked.id)


def test_a_reply_whose_chat_is_deleted_is_not_linked_and_holds_nobody_up(
    db: Session,
    scripted_llm: ScriptedLLM,
    service: SummaryService,
    worker: Services,
    add: Callable[..., UUID],
    alice: UUID,
    pending: Callable[[], UUID],
):
    asked = service.request(alice, add(alice, Piece("Sparrows.")))
    link(pending(), asked.id)
    db.execute(delete(Chat))
    db.commit()
    with pytest.raises(ChatDeleted):
        link(uuid4(), asked.id)
    scripted_llm.responses[:] = ["Sparrows [1]."]
    work_until_idle(worker)
    assert reload(db, asked.id).status == "ready"
