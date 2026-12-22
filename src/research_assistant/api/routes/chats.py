from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter
from sqlalchemy import select
from sqlalchemy.orm import Session

from research_assistant.agent.ask import answer_question
from research_assistant.api.deps import ChatModel, CurrentUser, DocumentServiceDep, Searcher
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
    search: Searcher,
    llm: ChatModel,
    documents: DocumentServiceDep,
) -> MessageOut:
    """Ask a question about the user's documents. Returns the answer with its citations."""
    with session_scope() as session:
        _owned_chat(session, user, chat_id)
    documents.check_owned(user.id, body.document_ids or [])
    # No transaction is open while the search and the model work.
    answer = answer_question(
        body.question, user_id=user.id, document_ids=body.document_ids, search=search, llm=llm
    )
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
        alive = _documents_still_there(session, {hit.document_id for _, hit in answer.cited})
        citations = [
            Citation(
                message_id=reply.id,
                marker=marker,
                kind=CitationKind.DOCUMENT,
                # A document that was deleted (or is being deleted) while the answer was made is
                # still named, but keeps neither its ID nor its text.
                document_id=hit.document_id if hit.document_id in alive else None,
                filename=hit.filename,
                page_start=hit.page_start,
                page_end=hit.page_end,
                section=hit.section,
                label=hit.label,
                # the original text from Postgres, not what the model saw
                excerpt=hit.text if hit.document_id in alive else None,
                ranks=asdict(hit.ranks),
            )
            for marker, hit in answer.cited
        ]
        session.add_all(citations)
        session.flush()
        session.refresh(reply)
        return _message_out(reply, citations)
