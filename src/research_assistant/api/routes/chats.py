from uuid import UUID

from fastapi import APIRouter
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from research_assistant.agent.events import ResultEvent
from research_assistant.agent.graph import AgentRequest
from research_assistant.api.deps import AgentDep, CurrentUser, DocumentServiceDep
from research_assistant.api.messages import fill_in, history, messages_of
from research_assistant.api.schemas import (
    AskIn,
    ChatChangeIn,
    ChatIn,
    ChatInfoOut,
    ChatOut,
    MessageOut,
)
from research_assistant.db.models import Chat, Message, MessageRole, MessageStatus, User
from research_assistant.db.session import session_scope
from research_assistant.errors import UserFacingError

router = APIRouter(prefix="/chats", tags=["chats"])


def _owned_chat(session: Session, user: User, chat_id: UUID) -> Chat:
    chat = session.get(Chat, chat_id)
    if chat is None or chat.user_id != user.id:  # someone else's chat looks like no chat
        raise UserFacingError("Chat not found.", status=404)
    return chat


def _chat_out(chat: Chat, messages: list[MessageOut]) -> ChatOut:
    return ChatOut(
        id=chat.id,
        title=chat.title,
        web_enabled=chat.web_enabled,
        created_at=chat.created_at,
        messages=messages,
    )


@router.post("", response_model=ChatOut, status_code=201)
def create_chat(user: CurrentUser, body: ChatIn | None = None) -> ChatOut:
    with session_scope() as session:
        chat = Chat(user_id=user.id, title=(body or ChatIn()).title)
        session.add(chat)
        session.flush()
        session.refresh(chat)
        return _chat_out(chat, [])


@router.get("", response_model=list[ChatInfoOut])
def list_chats(user: CurrentUser) -> list[ChatInfoOut]:
    """The person's chats without their messages, the one with the newest message first. A chat
    without messages counts from when it was made."""
    newest = (
        select(func.max(Message.created_at)).where(Message.chat_id == Chat.id).scalar_subquery()
    )
    with session_scope() as session:
        chats = session.scalars(
            select(Chat)
            .where(Chat.user_id == user.id)
            .order_by(func.coalesce(newest, Chat.created_at).desc(), Chat.id)
        )
        return [ChatInfoOut.model_validate(chat) for chat in chats]


@router.get("/{chat_id}", response_model=ChatOut)
def get_chat(chat_id: UUID, user: CurrentUser) -> ChatOut:
    with session_scope() as session:
        chat = _owned_chat(session, user, chat_id)
        return _chat_out(chat, messages_of(session, chat.id))


@router.patch("/{chat_id}", response_model=ChatInfoOut)
def change_chat(chat_id: UUID, body: ChatChangeIn, user: CurrentUser) -> ChatInfoOut:
    """Turn the web search on or off, from the next question on."""
    with session_scope() as session:
        chat = _owned_chat(session, user, chat_id)
        chat.web_enabled = body.web_enabled
        return ChatInfoOut.model_validate(chat)


@router.delete("/{chat_id}", status_code=204)
def delete_chat(chat_id: UUID, user: CurrentUser) -> None:
    """Delete the chat; the database removes its messages with their sources and images."""
    with session_scope() as session:
        session.delete(_owned_chat(session, user, chat_id))


@router.post("/{chat_id}/messages", response_model=MessageOut)
def ask(
    chat_id: UUID,
    body: AskIn,
    user: CurrentUser,
    agent: AgentDep,
    documents: DocumentServiceDep,
) -> MessageOut:
    """Ask a question. Returns the answer with its sources."""
    with session_scope() as session:
        web_enabled = _owned_chat(session, user, chat_id).web_enabled
        earlier = history(session, chat_id)
    documents.check_owned(user.id, body.document_ids or [])
    # No transaction is open while the agent works.
    request = AgentRequest(user.id, body.question, earlier, body.document_ids, web_enabled)
    [answer] = [e.result for e in agent.run(request) if isinstance(e, ResultEvent)]
    with session_scope() as session:
        session.add(Message(chat_id=chat_id, role=MessageRole.USER, content=body.question))
        session.flush()  # the question gets the earlier time stamp
        reply = Message(
            chat_id=chat_id,
            role=MessageRole.ASSISTANT,
            content=answer.text,
            status=MessageStatus.DONE,
        )
        session.add(reply)
        session.flush()
        session.refresh(reply)
        return fill_in(session, reply, answer)
