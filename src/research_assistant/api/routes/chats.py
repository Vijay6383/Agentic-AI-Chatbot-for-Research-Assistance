from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import select
from sqlalchemy.orm import Session

from research_assistant.agent.events import ResultEvent, Source
from research_assistant.agent.graph import AgentRequest
from research_assistant.api.deps import AgentDep, CurrentUser, DocumentServiceDep
from research_assistant.api.schemas import AskIn, ChatIn, ChatOut, CitationOut, MessageOut
from research_assistant.db.models import (
    Chat,
    Citation,
    CitationKind,
    Document,
    DocumentStatus,
    Message,
    MessageRole,
    MessageStatus,
    User,
)
from research_assistant.db.session import session_scope
from research_assistant.errors import UserFacingError

router = APIRouter(prefix="/chats", tags=["chats"])

# How many earlier messages the agent is given. It uses the newest that fit its budget.
HISTORY_MESSAGES = 40


def _owned_chat(session: Session, user: User, chat_id: UUID) -> Chat:
    chat = session.get(Chat, chat_id)
    if chat is None or chat.user_id != user.id:  # someone else's chat looks like no chat
        raise UserFacingError("Chat not found.", status=404)
    return chat


def _message_out(message: Message, citations: list[Citation]) -> MessageOut:
    return MessageOut(
        id=message.id,
        role=message.role,
        content=message.content,
        label=message.label,
        timings=message.timings,
        created_at=message.created_at,
        citations=[CitationOut.model_validate(c) for c in citations],
    )


def _history(session: Session, chat_id: UUID) -> list[BaseMessage]:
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


def _documents_still_there(session: Session, ids: set[UUID]) -> set[UUID]:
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


@router.post("", response_model=ChatOut, status_code=201)
def create_chat(user: CurrentUser, body: ChatIn | None = None) -> ChatOut:
    with session_scope() as session:
        chat = Chat(user_id=user.id, title=(body or ChatIn()).title)
        session.add(chat)
        session.flush()
        session.refresh(chat)
        return ChatOut(id=chat.id, title=chat.title, created_at=chat.created_at, messages=[])


@router.get("/{chat_id}", response_model=ChatOut)
def get_chat(chat_id: UUID, user: CurrentUser) -> ChatOut:
    with session_scope() as session:
        chat = _owned_chat(session, user, chat_id)
        messages = session.scalars(
            select(Message)
            .where(Message.chat_id == chat.id)
            .order_by(Message.created_at, Message.id)
        ).all()
        citations = session.scalars(
            select(Citation)
            .where(Citation.message_id.in_([m.id for m in messages]))
            .order_by(Citation.marker)
        ).all()
        return ChatOut(
            id=chat.id,
            title=chat.title,
            created_at=chat.created_at,
            messages=[
                _message_out(m, [c for c in citations if c.message_id == m.id]) for m in messages
            ],
        )


@router.post("/{chat_id}/messages", response_model=MessageOut)
def ask(
    chat_id: UUID,
    body: AskIn,
    user: CurrentUser,
    agent: AgentDep,
    documents: DocumentServiceDep,
) -> MessageOut:
    """Ask a question. Returns the answer with its citations."""
    with session_scope() as session:
        web_enabled = _owned_chat(session, user, chat_id).web_enabled
        history = _history(session, chat_id)
    documents.check_owned(user.id, body.document_ids or [])
    # No transaction is open while the agent works.
    request = AgentRequest(user.id, body.question, history, body.document_ids, web_enabled)
    [answer] = [e.result for e in agent.run(request) if isinstance(e, ResultEvent)]
    with session_scope() as session:
        session.add(
            Message(
                chat_id=chat_id,
                role=MessageRole.USER,
                content=body.question,
                status=MessageStatus.DONE,
            )
        )
        session.flush()  # the question gets the earlier time stamp
        reply = Message(
            chat_id=chat_id,
            role=MessageRole.ASSISTANT,
            content=answer.text,
            status=MessageStatus.DONE,
            label=answer.label,
            timings=answer.timings_ms,
        )
        session.add(reply)
        session.flush()
        cited = {source.hit.document_id for source in answer.sources if source.hit is not None}
        alive = _documents_still_there(session, cited)
        citations = [_citation(reply.id, source, alive) for source in answer.sources]
        session.add_all(citations)
        session.flush()
        session.refresh(reply)
        return _message_out(reply, citations)
