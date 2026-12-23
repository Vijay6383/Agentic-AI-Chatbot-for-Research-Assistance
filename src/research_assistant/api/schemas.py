"""The shapes of what the API sends and receives."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints
from pydantic_core import PydanticCustomError

from research_assistant.search.service import SearchMode


def _no_nul(value: str) -> str:
    """Postgres cannot store the NUL character (\\u0000) in text, and a lone surrogate cannot be
    written as UTF-8 at all; refuse it with a plain 422
    instead of failing later with a 500. Every piece of text a person sends gets this."""
    if "\x00" in value:
        raise PydanticCustomError("nul", "must not contain the NUL character (\\u0000)")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:  # JSON can carry a lone surrogate such as \\ud800
        raise PydanticCustomError("text", "must be valid text") from None
    return value


NO_NUL = AfterValidator(_no_nul)
MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 128
MAX_EMAIL_LENGTH = 254


def _email(value: str) -> str:
    """Trimmed, lower case, and shaped like name@domain. No mail is sent, so nothing more."""
    value = value.strip().lower()
    name, _, domain = value.partition("@")
    if not name or not domain or "@" in domain or len(value) > MAX_EMAIL_LENGTH:
        raise PydanticCustomError(
            "email", "must be an email address like name@example.com (at most 254 characters)"
        )
    return value


Email = Annotated[str, NO_NUL, AfterValidator(_email)]
# On sign-in the shape is not checked: an address that is not one is simply not found.
LoginEmail = Annotated[str, NO_NUL, AfterValidator(lambda value: value.strip().lower())]
NewPassword = Annotated[
    str, StringConstraints(min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH), NO_NUL
]
Password = Annotated[str, StringConstraints(min_length=1, max_length=MAX_PASSWORD_LENGTH), NO_NUL]


class ErrorOut(BaseModel):
    """Every error, whatever caused it, looks like this."""

    message: str


class RegisterIn(BaseModel):
    email: Email
    password: NewPassword


class LoginIn(BaseModel):
    email: LoginEmail
    password: Password


class TokenOut(BaseModel):
    token: str
    email: str


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    media_type: str
    size_bytes: int
    status: str
    progress: int
    error: str | None
    note: str | None  # a word to the person about a document that is ready
    page_count: int | None
    created_at: datetime


class DeletingOut(BaseModel):
    """The answer to a delete request: the document is hidden, and its removal is queued."""

    id: UUID
    status: Literal["deleting"] = "deleting"


class RanksOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    meaning: int | None
    keyword: int | None
    fused: int | None
    reranked: int | None
    final: int


class SourceOut(BaseModel):
    """A source that an answer cites."""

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
    url: str | None  # of a web page
    ranks: RanksOut | None  # its places in the search; None for a web page or in a summary


class AnswerOut(BaseModel):
    text: str
    label: str | None
    sources: list[SourceOut]
    images: list[str]  # PNG, in base64
    timings_ms: dict[str, int] | None


class ResultOut(AnswerOut):
    """The ``result`` event of a stream: the whole answer. It replaces the text so far."""

    message_id: UUID


class MessageOut(AnswerOut):
    """A question or a reply. ``status`` is "done", "pending" (still being answered),
    "interrupted" (stopped before the end) or "failed", with the reason as ``text``."""

    id: UUID
    role: str
    status: str
    created_at: datetime


DEFAULT_TITLE = "New chat"  # until the first question gives the chat its title


class ChatIn(BaseModel):
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200), NO_NUL
    ] = DEFAULT_TITLE


class ChatChangeIn(BaseModel):
    web_enabled: bool


class ChatInfoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    web_enabled: bool
    created_at: datetime


class ChatOut(ChatInfoOut):
    messages: list[MessageOut]


Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000), NO_NUL
]


# Far more than a person has; without a limit the database query for them fails.
Selection = Annotated[list[UUID], Field(max_length=1000)]


class AskIn(BaseModel):
    question: Question
    document_ids: Selection | None = None


class SearchIn(BaseModel):
    query: Question
    document_ids: Selection | None = None
    mode: SearchMode = "hybrid_rerank"
    limit: Annotated[int, Field(ge=1, le=20)] = 6


class HitOut(BaseModel):
    """One passage found, as ``search.service.SearchHit`` has it."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: UUID
    document_id: UUID
    filename: str
    text: str
    kind: str
    page_start: int | None
    page_end: int | None
    section: str | None
    label: str | None
    table_index: int | None
    ranks: RanksOut
    score: float | None  # with "hybrid_rerank" the reranking model's: not the order of the hits


class SearchOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    hits: list[HitOut]
    timings_ms: dict[str, int]


class CheckOut(BaseModel):
    ok: bool
    detail: str | None = None


class ReadyOut(BaseModel):
    """``ready`` needs Postgres and Qdrant. A missing model is reported but does not count,
    because uploads work without one."""

    ready: bool
    checks: dict[str, CheckOut]
