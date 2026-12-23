from functools import partial
from uuid import UUID

from fastapi import APIRouter
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from research_assistant.agent.graph import AgentRequest
from research_assistant.api import messages
from research_assistant.api.asking import Answering, EventStream, LoopDep, PlacesDep
from research_assistant.api.deps import AgentDep, CurrentUser, DocumentServiceDep
from research_assistant.api.schemas import (
    AskIn,
    ChatChangeIn,
    ChatIn,
    ChatInfoOut,
    ChatOut,
    MessageOut,
)
from research_assistant.db.models import Chat, Message, User
from research_assistant.db.session import session_scope
from research_assistant.errors import UserFacingError

router = APIRouter(prefix="/chats", tags=["chats"])


def _owned_chat(session: Session, user: User, chat_id: UUID, *, lock: bool = False) -> Chat:
    """``lock``: nobody else changes the chat until this transaction ends. The next question waits
    too, so that each question is followed by its own reply. Everything that only reads goes on."""
    # The owner is part of the search: someone else's chat looks like no chat, and nobody locks
    # it or waits for its lock.
    wanted = select(Chat).where(Chat.id == chat_id, Chat.user_id == user.id)
    if lock:
        wanted = wanted.with_for_update(key_share=True)  # FOR NO KEY UPDATE
    chat = session.scalar(wanted)
    if chat is None:
        raise UserFacingError("Chat not found.", status=404)
    return chat


def _chat_out(chat: Chat, said: list[MessageOut]) -> ChatOut:
    return ChatOut(
        id=chat.id,
        title=chat.title,
        web_enabled=chat.web_enabled,
        created_at=chat.created_at,
        messages=said,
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
def get_chat(chat_id: UUID, user: CurrentUser, places: PlacesDep) -> ChatOut:
    with session_scope() as session:
        chat = _owned_chat(session, user, chat_id)
        messages.end_abandoned(session, chat_id, places)
        return _chat_out(chat, messages.messages_of(session, chat.id))


@router.patch("/{chat_id}", response_model=ChatInfoOut)
def change_chat(chat_id: UUID, body: ChatChangeIn, user: CurrentUser) -> ChatInfoOut:
    """Turn the web search on or off, from the next question on."""
    with session_scope() as session:
        chat = _owned_chat(session, user, chat_id, lock=True)
        chat.web_enabled = body.web_enabled
        return ChatInfoOut.model_validate(chat)


@router.delete("/{chat_id}", status_code=204)
def delete_chat(chat_id: UUID, user: CurrentUser) -> None:
    """Delete the chat; the database removes its messages with their sources and images."""
    with session_scope() as session:
        session.delete(_owned_chat(session, user, chat_id, lock=True))


@router.post("/{chat_id}/messages", response_class=EventStream, status_code=200)
def ask(
    chat_id: UUID,
    body: AskIn,
    user: CurrentUser,
    agent: AgentDep,
    documents: DocumentServiceDep,
    places: PlacesDep,
    loop: LoopDep,
) -> EventStream:
    """Ask a question. The answer comes as server-sent events: ``tool``, ``token``, ``progress``
    and ``waiting`` while it is made, and at the end ``result`` with all of it, or ``error``.

    What is wrong with the question itself is an ordinary error, and nothing is saved.
    """
    documents.check_owned(user.id, body.document_ids or [])
    reply_id = places.take(user.id)
    try:
        with session_scope() as session:
            chat = _owned_chat(session, user, chat_id, lock=True)
            messages.end_abandoned(session, chat_id, places)
            earlier = messages.history(session, chat_id)
            web_enabled = chat.web_enabled
            messages.save_question(session, chat, body.question, reply_id)
        request = AgentRequest(
            user.id, body.question, earlier, body.document_ids, web_enabled, reply_id
        )
        answering = Answering(agent, request, reply_id, loop, partial(places.give_back, reply_id))
    except BaseException:
        places.give_back(reply_id)
        raise
    answering.start()  # from here on the place is given back there
    return EventStream(answering)
