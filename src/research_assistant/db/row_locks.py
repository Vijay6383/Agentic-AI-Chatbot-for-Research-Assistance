"""The order in which rows are locked.

Two transactions that lock the same rows in opposite orders wait for each other, and the database
ends one of them with an error. So everybody locks in this order, and leaves out what it does not
need:

    user or job, document, summary, chat, message, citation

The database itself takes some of these locks:

- Deleting a chat deletes its messages, and their citations with them.
- Deleting a document deletes its summaries, and changes the citations and the messages that point
  at them.
- A row that is changed twice in one transaction locks the row it belongs to: a message its chat,
  a citation its message.

So whoever changes messages or citations that are already there calls ``lock_chats`` first. Only
who changes a single message, once, and waits for nothing afterwards can do without.
"""

from sqlalchemy import ColumnElement, select
from sqlalchemy.orm import Session

from research_assistant.db.models import Chat, Message


def lock_chats(session: Session, messages: ColumnElement[bool]) -> None:
    """Keep the chats of these messages from being deleted until this transaction ends (``FOR KEY
    SHARE``). Questions can still be asked in them."""
    session.execute(
        select(Chat.id)
        .where(Chat.id.in_(select(Message.chat_id).where(messages)))
        .order_by(Chat.id)
        .with_for_update(read=True, key_share=True)
    )
