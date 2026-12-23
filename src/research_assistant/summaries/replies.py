"""The replies that wait for a summary.

The API links the pending reply of a chat to its summary, and the worker fills in every reply that
is linked when the summary ends. So the answer arrives also when the person has left the page.

Both sides lock the summary before they look: a reply is either linked in time for the worker to
find it, or the link finds the summary finished and the reply is filled in here at once. All locks
are taken in the order of ``db/row_locks.py``.
"""

from uuid import UUID

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from research_assistant.db.models import (
    AnswerLabel,
    Citation,
    CitationKind,
    Document,
    Message,
    MessageStatus,
    Summary,
    SummaryStatus,
)
from research_assistant.db.row_locks import lock_chats
from research_assistant.db.session import session_scope
from research_assistant.documents.service import documents_still_there
from research_assistant.errors import ChatDeleted, UserFacingError

DOCUMENT_DELETED = "The document was deleted before its summary was finished."


def link(reply_id: UUID, summary_id: UUID) -> None:
    """From here on the reply belongs to the worker."""
    with session_scope() as session:
        summary = lock_summary(session, summary_id)
        if summary is None:
            raise UserFacingError(DOCUMENT_DELETED, status=404)
        lock_chats(session, Message.id == reply_id)
        reply = session.get(Message, reply_id, with_for_update=True)
        if reply is None:
            raise ChatDeleted
        reply.summary_id = summary_id
        session.flush()
        if summary.status in (SummaryStatus.READY, SummaryStatus.FAILED):
            end_replies(session, summary)


def lock_summary(session: Session, summary_id: UUID) -> Summary | None:
    """The summary, locked with its document; None when that is gone or being deleted."""
    document_id = session.scalar(select(Summary.document_id).where(Summary.id == summary_id))
    if document_id is None or not documents_still_there(session, {document_id}):
        return None
    return session.get(Summary, summary_id, with_for_update=True, populate_existing=True)


def end_replies(session: Session, summary: Summary) -> None:
    """Fill in the replies that wait for this summary, which has just ended."""
    waiting = and_(Message.summary_id == summary.id, Message.status == MessageStatus.PENDING)
    lock_chats(session, waiting)
    replies = session.scalars(
        select(Message).where(waiting).order_by(Message.id).with_for_update()
    ).all()
    if summary.status == SummaryStatus.FAILED:
        for reply in replies:
            reply.status = MessageStatus.FAILED
            reply.content = summary.error or ""
        return
    filename = session.scalar(select(Document.filename).where(Document.id == summary.document_id))
    for reply in replies:
        reply.status = MessageStatus.DONE
        reply.content = summary.text or ""
        reply.label = AnswerLabel.DOCUMENTS
        session.add_all(
            Citation(
                message_id=reply.id,
                marker=cited["marker"],
                kind=CitationKind.DOCUMENT,
                document_id=summary.document_id,
                filename=filename,
                page_start=cited["page_start"],
                page_end=cited["page_end"],
                section=cited["section"],
                label=cited["label"],
                excerpt=cited["text"],
            )
            for cited in summary.citations or []
        )


def let_go_of_document(session: Session, document_id: UUID) -> None:
    """Before the document is deleted in this transaction, and its summaries with it: its citations
    lose the excerpts, and the replies that wait for a summary end, which nobody else would do. The
    caller has locked the document."""
    summaries = session.scalars(
        select(Summary.id)
        .where(Summary.document_id == document_id)
        .order_by(Summary.id)
        .with_for_update()
    ).all()
    of_summary = Message.summary_id.in_(summaries)
    cited = Citation.document_id == document_id
    lock_chats(session, or_(of_summary, Message.id.in_(select(Citation.message_id).where(cited))))
    session.execute(update(Citation).where(cited).values(excerpt=None))
    session.execute(
        update(Message)
        .where(of_summary, Message.status == MessageStatus.PENDING)
        .values(status=MessageStatus.FAILED, content=DOCUMENT_DELETED)
    )
