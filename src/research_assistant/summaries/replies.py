"""The replies that wait for a summary.

The API links the pending reply of a chat to its summary, and the worker fills in every reply that
is linked when the summary ends. So the answer arrives also when the person has left the page.

Both sides lock the summary before they look: a reply is either linked in time for the worker to
find it, or the link finds the summary finished and the reply is filled in here at once. Locks are
always taken in the order document, summary, messages, which is the order of a deletion.
"""

from uuid import UUID

from sqlalchemy import select, update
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
    replies = session.scalars(
        select(Message)
        .where(Message.summary_id == summary.id, Message.status == MessageStatus.PENDING)
        .order_by(Message.id)
        .with_for_update()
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


def end_replies_of_deleted(session: Session, document_id: UUID) -> None:
    """The document is deleted in this transaction, and its summaries with it: nobody would end
    the replies that wait for them."""
    summaries = session.scalars(
        select(Summary.id)
        .where(Summary.document_id == document_id)
        .order_by(Summary.id)
        .with_for_update()
    ).all()
    session.execute(
        update(Message)
        .where(Message.summary_id.in_(summaries), Message.status == MessageStatus.PENDING)
        .values(status=MessageStatus.FAILED, content=DOCUMENT_DELETED)
    )
