"""What is kept of a chat: its questions, their replies, and how both are given to the screen."""

from base64 import b64encode
from collections import defaultdict
from dataclasses import asdict
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import select
from sqlalchemy.orm import Session

from research_assistant.agent.events import AgentResult, Source
from research_assistant.api.schemas import MessageOut, SourceOut
from research_assistant.db.models import (
    Citation,
    CitationKind,
    Document,
    DocumentStatus,
    Message,
    MessageImage,
    MessageRole,
    MessageStatus,
)

# How many earlier messages the agent is given. It uses the newest that fit its budget.
HISTORY_MESSAGES = 40


def history(session: Session, chat_id: UUID) -> list[BaseMessage]:
    """The last finished messages of the chat, oldest first."""
    messages = session.scalars(
        select(Message)
        .where(Message.chat_id == chat_id, Message.status == MessageStatus.DONE)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(HISTORY_MESSAGES)
    ).all()
    return [
        HumanMessage(m.content) if m.role == MessageRole.USER else AIMessage(m.content)
        for m in reversed(messages)
    ]


def messages_of(session: Session, chat_id: UUID) -> list[MessageOut]:
    """All messages of the chat, oldest first."""
    messages = session.scalars(
        select(Message).where(Message.chat_id == chat_id).order_by(Message.created_at, Message.id)
    ).all()
    ids = [message.id for message in messages]
    citations: dict[UUID, list[Citation]] = defaultdict(list)
    for citation in session.scalars(
        select(Citation).where(Citation.message_id.in_(ids)).order_by(Citation.marker)
    ):
        citations[citation.message_id].append(citation)
    images: dict[UUID, list[bytes]] = defaultdict(list)
    for image in session.scalars(
        select(MessageImage)
        .where(MessageImage.message_id.in_(ids))
        .order_by(MessageImage.created_at, MessageImage.id)
    ):
        images[image.message_id].append(image.png)
    return [_message_out(m, citations[m.id], images[m.id]) for m in messages]


def _message_out(message: Message, citations: list[Citation], images: list[bytes]) -> MessageOut:
    return MessageOut(
        id=message.id,
        role=message.role,
        status=message.status,
        text=message.content,
        label=message.label,
        sources=[SourceOut.model_validate(citation) for citation in citations],
        images=[b64encode(png).decode() for png in images],
        timings_ms=message.timings,
        created_at=message.created_at,
    )


def fill_in(session: Session, reply: Message, answer: AgentResult) -> MessageOut:
    """Make ``answer`` the content of ``reply``, with its sources and images."""
    reply.status = MessageStatus.DONE
    reply.content = answer.text
    reply.label = answer.label
    reply.timings = answer.timings_ms
    cited = {source.hit.document_id for source in answer.sources if source.hit is not None}
    alive = documents_still_there(session, cited)
    citations = [_citation(reply.id, source, alive) for source in answer.sources]
    session.add_all(citations)
    for png in answer.images:
        session.add(MessageImage(message_id=reply.id, png=png))
        session.flush()  # each gets a later time stamp than the one before
    return _message_out(reply, citations, answer.images)


def _citation(message_id: UUID, source: Source, alive: set[UUID]) -> Citation:
    """``alive``: the cited documents that are still there."""
    hit = source.hit
    if hit is None:
        return Citation(
            message_id=message_id,
            marker=source.marker,
            kind=CitationKind.WEB,
            filename=source.title,
            url=source.url,
            excerpt=source.excerpt,
        )
    # A document that was deleted (or is being deleted) while the answer was made is still named,
    # but keeps neither its ID nor its text.
    there = hit.document_id in alive
    return Citation(
        message_id=message_id,
        marker=source.marker,
        kind=CitationKind.DOCUMENT,
        document_id=hit.document_id if there else None,
        filename=hit.filename,
        page_start=hit.page_start,
        page_end=hit.page_end,
        section=hit.section,
        label=hit.label,
        excerpt=source.excerpt if there else None,
        ranks=asdict(hit.ranks),
    )


def documents_still_there(session: Session, ids: set[UUID]) -> set[UUID]:
    """Lock the cited documents against deletion until this answer is saved (``FOR KEY SHARE``,
    in a fixed order), and say which of them are neither gone nor being deleted. A deletion that
    comes later waits for this transaction and then blanks the excerpts it saved."""
    if not ids:
        return set()
    rows = session.execute(
        select(Document.id)
        .where(Document.id.in_(sorted(ids)), Document.status != DocumentStatus.DELETING)
        .order_by(Document.id)
        .with_for_update(read=True, key_share=True)  # FOR KEY SHARE
    )
    return {row.id for row in rows}
