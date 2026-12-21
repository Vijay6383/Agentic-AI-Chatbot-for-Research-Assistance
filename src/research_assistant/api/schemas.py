"""The shapes of what the API sends and receives."""

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints


class ErrorOut(BaseModel):
    """Every error, whatever caused it, looks like this."""

    message: str


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    media_type: str
    size_bytes: int
    status: str
    progress: int
    error: str | None
    page_count: int | None
    created_at: datetime


class CitationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    marker: int
    kind: str
    document_id: UUID | None
    filename: str | None
    page_start: int | None
    page_end: int | None
    section: str | None
    label: str | None
    excerpt: str | None


class MessageOut(BaseModel):
    id: UUID
    role: str
    content: str
    label: str | None
    timings: dict[str, Any] | None
    created_at: datetime
    citations: list[CitationOut]


class ChatIn(BaseModel):
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ] = "New chat"


class ChatOut(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    messages: list[MessageOut]


class AskIn(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]
    document_ids: list[UUID] | None = None


class CheckOut(BaseModel):
    ok: bool
    detail: str | None = None


class ReadyOut(BaseModel):
    """``ready`` needs Postgres and Qdrant. A missing model is reported but does not count,
    because uploads work without one."""

    ready: bool
    checks: dict[str, CheckOut]
