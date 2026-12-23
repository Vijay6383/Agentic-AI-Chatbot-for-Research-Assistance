"""Database tables. Postgres is the source of truth; the Qdrant index can be rebuilt from it."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Text,
    UniqueConstraint,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, validates

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# clock_timestamp() moves during a transaction; now() would give every row the same value.
_NOW = sql_text("clock_timestamp()")


class DocumentStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    DELETING = "deleting"


class Reader(StrEnum):
    DOCLING = "docling"
    PLAIN = "plain"


class ChunkKind(StrEnum):
    TEXT = "text"
    TABLE = "table"


class JobKind(StrEnum):
    PROCESS = "process"
    DELETE = "delete"
    SUMMARIZE = "summarize"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class SummaryStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    READY = "ready"
    FAILED = "failed"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class MessageStatus(StrEnum):
    DONE = "done"
    PENDING = "pending"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class AnswerLabel(StrEnum):
    DOCUMENTS = "documents"
    WEB = "web"
    GENERAL = "general"
    MIXED = "mixed"
    NOT_FOUND = "not_found"


class CitationKind(StrEnum):
    DOCUMENT = "document"
    WEB = "web"


def _one_of(column: str, values: type[StrEnum], name: str) -> CheckConstraint:
    allowed = ", ".join(f"'{v.value}'" for v in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=name)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {
        uuid.UUID: UUID(as_uuid=True),
        datetime: DateTime(timezone=True),
    }


def _id() -> Mapped[uuid.UUID]:
    return mapped_column(primary_key=True, default=uuid.uuid4)


def _created_at() -> Mapped[datetime]:
    return mapped_column(server_default=_NOW)


def _user_fk(*, index: bool = True) -> Mapped[uuid.UUID]:
    return mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=index)


class User(Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint("email = lower(email)", name="email_lowercase"),)

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    email: Mapped[str] = mapped_column(Text, unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"))

    @validates("email")
    def _lowercase_email(self, _key: str, value: str) -> str:
        return value.lower()


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("user_id", "content_hash"),
        _one_of("status", DocumentStatus, "status_valid"),
        CheckConstraint("progress BETWEEN 0 AND 100", name="progress_percent"),
        _one_of("reader", Reader, "reader_valid"),
    )

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    # Not indexed alone: the unique constraint on (user_id, content_hash) starts with it.
    user_id: Mapped[uuid.UUID] = _user_fk(index=False)
    filename: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(Text)
    media_type: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(
        Text, default=DocumentStatus.QUEUED, server_default=DocumentStatus.QUEUED.value
    )
    progress: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"))
    error: Mapped[str | None] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    page_count: Mapped[int | None] = mapped_column(Integer)
    parsed: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    reader: Mapped[str | None] = mapped_column(Text)


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunker", "ordinal"),
        _one_of("kind", ChunkKind, "kind_valid"),
    )

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    user_id: Mapped[uuid.UUID] = _user_fk()
    chunker: Mapped[str] = mapped_column(Text)
    ordinal: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(Text, default=ChunkKind.TEXT)
    display_text: Mapped[str] = mapped_column(Text)
    search_text: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(Text)
    label: Mapped[str | None] = mapped_column(Text)
    table_index: Mapped[int | None] = mapped_column(Integer)
    part_index: Mapped[int | None] = mapped_column(Integer)
    token_count: Mapped[int] = mapped_column(Integer)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        _one_of("kind", JobKind, "kind_valid"),
        _one_of("status", JobStatus, "status_valid"),
        Index("ix_jobs_status_run_after", "status", "run_after"),
    )

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    kind: Mapped[str] = mapped_column(Text)
    # No foreign key: a delete job must outlive the document it deletes.
    document_id: Mapped[uuid.UUID] = mapped_column(index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    status: Mapped[str] = mapped_column(
        Text, default=JobStatus.QUEUED, server_default=JobStatus.QUEUED.value
    )
    # Every claim adds one. Together with the job's ID this proves who owns a running job.
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"))
    # How many claims were given back (the worker was stopped). They do not count as attempts.
    gave_back: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"))
    run_after: Mapped[datetime] = mapped_column(server_default=_NOW)
    lease_until: Mapped[datetime | None] = mapped_column()
    error: Mapped[str | None] = mapped_column(Text)


class Summary(Base):
    __tablename__ = "summaries"
    __table_args__ = (
        UniqueConstraint("document_id", "model"),
        _one_of("status", SummaryStatus, "status_valid"),
        CheckConstraint("progress BETWEEN 0 AND 100", name="progress_percent"),
    )

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    model: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        Text, default=SummaryStatus.QUEUED, server_default=SummaryStatus.QUEUED.value
    )
    progress: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"))
    seconds_left: Mapped[int | None] = mapped_column(Integer)
    # The finished sections, until the summary is ready. Not in the job: a job outlives the
    # document, and this text has to go with it.
    parts: Mapped[list[Any] | None] = mapped_column(JSONB(none_as_null=True))
    text: Mapped[str | None] = mapped_column(Text)
    citations: Mapped[list[Any] | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)


class Chat(Base):
    __tablename__ = "chats"

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    user_id: Mapped[uuid.UUID] = _user_fk()
    title: Mapped[str] = mapped_column(Text)
    web_enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default=sql_text("true")
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        _one_of("role", MessageRole, "role_valid"),
        _one_of("status", MessageStatus, "status_valid"),
        _one_of("label", AnswerLabel, "label_valid"),
    )

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    chat_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chats.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        Text, default=MessageStatus.DONE, server_default=MessageStatus.DONE.value
    )
    label: Mapped[str | None] = mapped_column(Text)
    timings: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    summary_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("summaries.id", ondelete="SET NULL"), index=True
    )


class Citation(Base):
    __tablename__ = "citations"
    __table_args__ = (_one_of("kind", CitationKind, "kind_valid"),)

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    message_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), index=True
    )
    marker: Mapped[int] = mapped_column(Integer)
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), index=True
    )
    filename: Mapped[str | None] = mapped_column(Text)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(Text)
    label: Mapped[str | None] = mapped_column(Text)
    excerpt: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    ranks: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class MessageImage(Base):
    __tablename__ = "message_images"

    id: Mapped[uuid.UUID] = _id()
    created_at: Mapped[datetime] = _created_at()
    message_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), index=True
    )
    png: Mapped[bytes] = mapped_column(LargeBinary)
