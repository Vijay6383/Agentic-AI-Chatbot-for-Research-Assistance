"""Which documents a person means who asks for a summary or a comparison: how the names of files are
told to the model and recognized, and what is asked when it is not clear."""

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select

from research_assistant.agent.prompts import STILL_PROCESSING, without_marks
from research_assistant.agent.sanitize import sanitize
from research_assistant.db.models import Document, DocumentStatus
from research_assistant.db.session import session_scope
from research_assistant.documents.detect import KNOWN_ENDINGS
from research_assistant.summaries.replies import DOCUMENT_DELETED

MAX_COMPARED = 3
MAX_NAMES = 10  # that the model is told, and that a person is shown to choose from
TOLD_CHARS = 60

TOO_MANY = "I can compare at most three documents at once."
WHICH_ONE = "Which document do you mean?"


@dataclass(frozen=True)
class Named:
    """A document that can be meant."""

    id: UUID
    filename: str
    is_ready: bool


def documents_to_choose(user_id: UUID, document_ids: list[UUID] | None) -> list[Named]:
    """The person's documents, or those of them that are ticked, the newest first."""
    statuses = (DocumentStatus.READY, DocumentStatus.QUEUED, DocumentStatus.PROCESSING)
    query = select(Document.id, Document.filename, Document.status).where(
        Document.user_id == user_id, Document.status.in_(statuses)
    )
    if document_ids is not None:
        query = query.where(Document.id.in_(document_ids))
    with session_scope() as session:
        rows = session.execute(query.order_by(Document.created_at.desc(), Document.id)).all()
    return [Named(row.id, row.filename, row.status == DocumentStatus.READY) for row in rows]


def names_to_tell(documents: list[Named]) -> list[str]:
    """What the model is told of them, so that it can name the one that the person describes.
    Those that are not ready can't be summarized yet, so it does not hear of them. A long name is
    cut when what is left still means this document and no other."""
    ready = [document for document in documents if document.is_ready]
    told = []
    for document in ready[:MAX_NAMES]:
        cut = document.filename[:TOLD_CHARS]
        told.append(cut if _fitting(cut, documents) == [document] else document.filename)
    return told


def choose(documents: list[Named], names: list[str]) -> list[Named] | str:
    """The documents that are meant by these names, or what to say when that is not clear. One that
    is still processed can be meant too, and most likely is when it was added a moment ago."""
    names = list(dict.fromkeys(name for name in names if name.strip()))
    if len(names) > MAX_COMPARED:
        return TOO_MANY
    if not any(document.is_ready for document in documents):
        return STILL_PROCESSING if documents else DOCUMENT_DELETED
    chosen: list[Named] = []
    for name in names or [""]:
        fitting = _fitting(name, documents)
        if not fitting and len(documents) == 1 and len(names) < 2:
            fitting = documents
        if len(fitting) != 1:
            return which_one(fitting or documents)
        if not fitting[0].is_ready:
            return STILL_PROCESSING
        chosen += [document for document in fitting if document not in chosen]
    return chosen


def which_one(documents: list[Named]) -> str:
    """The question which of these documents is meant."""
    shown = [
        f"- {shown_name(d.filename)}" + (" (still being processed)" if not d.is_ready else "")
        for d in documents[:MAX_NAMES]
    ]
    return "\n".join([WHICH_ONE, "", *shown])


def _fitting(name: str, documents: list[Named]) -> list[Named]:
    """The documents with this very name, as the model reads it; when there are none, with the
    same name but for case, spaces and then the ending; and then those whose name contains it."""
    if not name.strip():
        return []
    same: list[Callable[[str], str]] = [without_marks, _plain, _without_ending]
    for form in same:
        if found := [d for d in documents if form(d.filename) == form(name)]:
            return found
    return [d for d in documents if _without_ending(name) in _plain(d.filename)]


def _plain(name: str) -> str:
    """Without case and spaces, and with one form for each letter (a Mac writes "é" as two) and
    for every dash."""
    letters = unicodedata.normalize("NFKC", without_marks(name).casefold())
    letters = "".join("-" if unicodedata.category(c) == "Pd" else c for c in letters)
    return "".join(letters.split())


def _without_ending(name: str) -> str:
    plain = _plain(name)
    return next((plain.removesuffix(e) for e in KNOWN_ENDINGS if plain.endswith(e)), plain)


def shown_name(filename: str) -> str:
    """A file name in an answer. Somebody else may have chosen it, so it stands there as code,
    where nothing is Markdown."""
    return sanitize("`" + " ".join(filename.replace("`", "'").split()) + "`", ())
