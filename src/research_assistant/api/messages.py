"""What is kept of a chat: its questions, their replies, and how both are given to the screen.

A question is saved together with an empty reply that is ``pending``, before the agent begins, and
the end of the work fills this reply in (``api/asking.py``). So two questions sent at once stay
beside their own answers, and a chat that is opened meanwhile shows that one is being answered.
"""

from base64 import b64encode
from collections import defaultdict
from collections.abc import Container, Sequence
from dataclasses import asdict
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from research_assistant.agent.events import AgentResult, Source
from research_assistant.api.schemas import DEFAULT_TITLE, MessageOut, SourceOut
from research_assistant.db.models import (
    Chat,
    Citation,
    CitationKind,
    Message,
    MessageImage,
    MessageRole,
    MessageStatus,
)
from research_assistant.db.session import session_scope
from research_assistant.documents.service import documents_still_there
from research_assistant.errors import ChatDeleted

# How many earlier messages the agent is given. It uses the newest that fit its budget.
HISTORY_MESSAGES = 40
TITLE_CHARACTERS = 60


# ---- reading -------------------------------------------------------------------------------------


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
    return _with_sources(session, messages)


def _with_sources(session: Session, messages: Sequence[Message]) -> list[MessageOut]:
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


# ---- saving --------------------------------------------------------------------------------------


def save_question(session: Session, chat: Chat, question: str, reply_id: UUID) -> None:
    """Save the question and the reply that is still to come. The caller has locked the chat."""
    if chat.title == DEFAULT_TITLE:
        chat.title = chat_title(question)
    session.add(Message(chat_id=chat.id, role=MessageRole.USER, content=question))
    session.flush()  # the question gets the earlier time stamp
    session.add(
        Message(
            id=reply_id,
            chat_id=chat.id,
            role=MessageRole.ASSISTANT,
            content="",
            status=MessageStatus.PENDING,
        )
    )
    session.flush()


def chat_title(question: str) -> str:
    """The question on one line, cut between words when it is too long."""
    line = " ".join(question.split())
    if len(line) <= TITLE_CHARACTERS:
        return line
    cut = line[: TITLE_CHARACTERS - 1]  # the "…" needs a place too
    if line[len(cut)] != " " and " " in cut:  # a word goes on behind the cut
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip() + "…"


def save_answer(reply_id: UUID, answer: AgentResult) -> MessageOut:
    """Make ``answer`` the content of the reply, with its sources and images. A reply that has
    ended stays as it is: it was saved before the connection to the database broke, or it waited
    for a summary, and the worker has ended it. Returns what is saved."""
    with session_scope() as session:
        # Locked before the reply: the order of ``db/row_locks.py``.
        cited = {source.hit.document_id for source in answer.sources if source.hit is not None}
        alive = documents_still_there(session, cited)
        reply = _lock_reply(session, reply_id)
        if reply.status != MessageStatus.PENDING:
            return _with_sources(session, [reply])[0]
        reply.status = MessageStatus.DONE
        reply.content = answer.text
        reply.label = answer.label
        reply.timings = answer.timings_ms
        citations = [_citation(reply_id, source, alive) for source in answer.sources]
        session.add_all(citations)
        for png in answer.images:
            session.add(MessageImage(message_id=reply_id, png=png))
            session.flush()  # each gets a later time stamp than the one before
        return _message_out(reply, citations, answer.images)


def save_ending(reply_id: UUID, status: MessageStatus, text: str) -> MessageOut:
    """End the reply without an answer: it was interrupted, or failed. One that waits for a summary
    is left as it is: the worker ends it (``summaries/replies.py``). Returns what is saved."""
    with session_scope() as session:
        reply = _lock_reply(session, reply_id)
        # It may be done already: see ``save_answer``.
        if reply.status == MessageStatus.PENDING and reply.summary_id is None:
            reply.status = status
            reply.content = text
        return _with_sources(session, [reply])[0]


def _lock_reply(session: Session, reply_id: UUID) -> Message:
    reply = session.get(Message, reply_id, with_for_update=True)
    if reply is None:
        raise ChatDeleted
    return reply


# The replies that the API has to end. Those of a summary belong to the worker.
_UNFINISHED = (Message.status == MessageStatus.PENDING, Message.summary_id.is_(None))


def interrupt_unfinished() -> None:
    """End the replies that an earlier process of the API has left unfinished. This runs before
    the first question of this process, and relies on being the only one, as ``end_abandoned``
    does: a second API on the same database would interrupt the answers of the first. One API
    process is what this project runs."""
    with session_scope() as session:
        session.execute(
            update(Message).where(*_UNFINISHED).values(status=MessageStatus.INTERRUPTED)
        )


def end_abandoned(session: Session, chat_id: UUID, worked_on: Container[UUID]) -> None:
    """End the replies of this chat that nobody works on any more: the database was away for so
    long that their end could not be saved. Nothing is written when there are none.

    A reply is in ``worked_on`` before it can be found here, and until its end is saved. So each
    is looked up after it was found, never before."""
    found = session.scalars(select(Message.id).where(Message.chat_id == chat_id, *_UNFINISHED))
    abandoned = [reply_id for reply_id in found.all() if reply_id not in worked_on]
    if not abandoned:
        return
    # The chat is locked before its messages: the order of ``db/row_locks.py``.
    session.execute(select(Chat.id).where(Chat.id == chat_id).with_for_update(key_share=True))
    session.execute(
        update(Message)
        # Once more: its end may have been saved after it was found.
        .where(Message.id.in_(abandoned), *_UNFINISHED)
        .values(status=MessageStatus.INTERRUPTED)
    )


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
        ranks=None if hit.ranks is None else asdict(hit.ranks),
    )
