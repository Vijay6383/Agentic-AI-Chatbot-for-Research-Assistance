"""Adding, listing, retrying and deleting documents.

Nothing here reads, embeds or indexes a file: adding a document saves it and queues a job, and
the worker (``jobs/worker.py``) does the rest. So none of this needs the embedding model or Qdrant.
"""

import hashlib
import posixpath
import unicodedata
from collections.abc import Collection
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from research_assistant.config import Settings
from research_assistant.db.models import (
    Document,
    DocumentStatus,
    JobKind,
    User,
)
from research_assistant.db.session import session_scope
from research_assistant.documents.detect import detect_type
from research_assistant.documents.storage import FileStore
from research_assistant.errors import UserFacingError, file_too_big
from research_assistant.jobs import queue

MAX_FILENAME_LENGTH = 200
_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown",
    "txt": "text/plain",
}
STILL_DELETING = "This file is still being deleted. Try again in a moment."
# The class below has a method called "list", so inside it the name no longer means the type.
Documents = list[Document]


def _not_found() -> UserFacingError:
    # A new exception each time: a shared one would keep every traceback (and its frames) alive.
    return UserFacingError("Document not found.", status=404)


def display_name(raw: str) -> str:
    """The name to show: the last part of the path, without control characters, at most
    ``MAX_FILENAME_LENGTH`` characters (the extension is kept)."""
    name = posixpath.basename(raw.replace("\\", "/"))
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C")).strip()
    return _shortened(name, MAX_FILENAME_LENGTH) or "document"


def _shortened(name: str, limit: int) -> str:
    """The name cut to ``limit`` characters in its stem, so that the extension stays."""
    if len(name) <= limit:
        return name
    stem, dot, extension = name.rpartition(".")
    if not dot or len(extension) > 20:
        stem, extension = name, ""
    else:
        extension = "." + extension
    return stem[: limit - len(extension)] + extension


def distinct_name(name: str, taken: set[str]) -> str:
    """``report.txt``, then ``report (2).txt``, ``report (3).txt``, ... the first not taken. The
    result is never longer than ``MAX_FILENAME_LENGTH``: the stem gives way to the number."""
    if name not in taken:
        return name
    stem, dot, extension = name.rpartition(".")
    if not dot or not stem:
        stem, extension = name, ""
    else:
        extension = "." + extension
    number = 2
    while True:
        suffix = f" ({number}){extension}"
        candidate = stem[: MAX_FILENAME_LENGTH - len(suffix)] + suffix
        if candidate not in taken:
            return candidate
        number += 1


def readiness(
    user_id: UUID, document_ids: Collection[UUID] | None = None
) -> Literal["ready", "waiting", "none"]:
    """Whether any of this user's documents (or of those named) can be searched, or else will be
    once it is processed. A failed document counts as none."""
    query = select(Document.status).where(Document.user_id == user_id).distinct()
    if document_ids is not None:
        query = query.where(Document.id.in_(document_ids))
    with session_scope() as session:
        found = set(session.scalars(query))
    if DocumentStatus.READY in found:
        return "ready"
    return "waiting" if found & {DocumentStatus.QUEUED, DocumentStatus.PROCESSING} else "none"


def documents_still_there(session: Session, ids: set[UUID]) -> set[UUID]:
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


class DocumentService:
    def __init__(self, store: FileStore, settings: Settings) -> None:
        self._store = store
        self._settings = settings

    def create(self, user_id: UUID, filename: str, data: bytes) -> Document:
        """Save a file and queue it for processing. The same file uploaded again gives back the
        first document; if that one had failed it is queued again, with a fresh set of attempts.

        The document and its job are saved together, and the file is on disk before either can
        be seen. Files that are refused outright raise ``UserFacingError``.
        """
        if len(data) > self._settings.max_file_mb * 1024 * 1024:
            raise file_too_big(self._settings.max_file_mb)
        file_type = detect_type(data, filename)
        digest = hashlib.sha256(data).hexdigest()
        saved: UUID | None = None
        try:
            with session_scope() as session:
                self._lock_user(session, user_id)
                existing = self._find_existing(session, user_id, digest)
                if existing is not None:
                    if existing.status == DocumentStatus.DELETING:
                        raise UserFacingError(STILL_DELETING, status=409)
                    if existing.status == DocumentStatus.FAILED:
                        self._queue_again(session, existing)
                        self._store.save(existing.id, data)  # in case it was lost
                    return existing
                document = self._add(session, user_id, filename, file_type, digest, len(data))
                self._store.save(document.id, data)
                saved = document.id
                return document
        except BaseException:
            if saved is not None:  # nothing was committed, so nothing may point at the file
                self._store.delete(saved)
            raise

    def list(self, user_id: UUID) -> Documents:
        with session_scope() as session:
            query = select(Document).where(
                Document.user_id == user_id, Document.status != DocumentStatus.DELETING
            )
            return list(session.scalars(query.order_by(Document.created_at.desc(), Document.id)))

    def get(self, user_id: UUID, document_id: UUID) -> Document:
        with session_scope() as session:
            document = session.get(Document, document_id)
            if (
                document is None
                or document.user_id != user_id
                or document.status == DocumentStatus.DELETING
            ):
                raise _not_found()
            return document

    def check_owned(self, user_id: UUID, document_ids: Collection[UUID]) -> None:
        """For a selection to search in: "not found", as ``get`` says it, when any of them is not
        a document of this user's. A document that is not ready yet is fine."""
        if not document_ids:
            return
        with session_scope() as session:
            owned = session.scalars(
                select(Document.id).where(
                    Document.id.in_(document_ids),
                    Document.user_id == user_id,
                    Document.status != DocumentStatus.DELETING,
                )
            ).all()
        if set(document_ids) - set(owned):
            raise _not_found()

    def retry(self, user_id: UUID, document_id: UUID) -> Document:
        """Process a failed document again, with a fresh set of attempts. A document that has not
        failed is returned as it is, so a second click does no harm."""
        with session_scope() as session:
            document = self._owned(session, user_id, document_id)
            if document.status == DocumentStatus.DELETING:
                raise _not_found()
            if document.status == DocumentStatus.FAILED:
                self._queue_again(session, document)
            return document

    def delete(self, user_id: UUID, document_id: UUID) -> None:
        """Hide the document at once and queue the removal of its vectors, file and row. Asking
        again while that is pending does nothing."""
        with session_scope() as session:
            document = self._owned(session, user_id, document_id)
            if document.status != DocumentStatus.DELETING:
                document.status = DocumentStatus.DELETING
                queue.enqueue(session, JobKind.DELETE, document.id)

    # ---- inside one transaction --------------------------------------------------------------

    @staticmethod
    def _lock_user(session: Session, user_id: UUID) -> None:
        """Uploads of one person take turns, so two at once cannot both pass the limit or take the
        same name. Other work of the same person (a chat, say) is not held up by this lock."""
        session.execute(
            select(User.id).where(User.id == user_id).with_for_update(key_share=True)
        ).all()

    @staticmethod
    def _find_existing(session: Session, user_id: UUID, digest: str) -> Document | None:
        query = select(Document).where(Document.user_id == user_id, Document.content_hash == digest)
        return session.scalars(query.with_for_update()).first()

    @staticmethod
    def _owned(session: Session, user_id: UUID, document_id: UUID) -> Document:
        document = session.scalars(
            select(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .with_for_update()
        ).first()
        if document is None:
            raise _not_found()
        return document

    @staticmethod
    def _queue_again(session: Session, document: Document) -> None:
        document.status = DocumentStatus.QUEUED
        document.progress = 0
        document.error = None
        queue.enqueue(session, JobKind.PROCESS, document.id)

    def _add(
        self, session: Session, user_id: UUID, filename: str, file_type: str, digest: str, size: int
    ) -> Document:
        owned = session.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.user_id == user_id, Document.status != DocumentStatus.DELETING)
        )
        if (owned or 0) >= self._settings.max_documents:
            raise UserFacingError(
                f"You have reached the limit of {self._settings.max_documents} documents. "
                "Delete one before adding another.",
                status=409,
            )
        taken = set(session.scalars(select(Document.filename).where(Document.user_id == user_id)))
        document = Document(
            id=uuid4(),
            user_id=user_id,
            filename=distinct_name(display_name(filename), taken),
            content_hash=digest,
            media_type=_MEDIA_TYPES[file_type],
            size_bytes=size,
            status=DocumentStatus.QUEUED,
        )
        session.add(document)
        session.flush()
        queue.enqueue(session, JobKind.PROCESS, document.id)
        session.refresh(document)  # the time it was made comes from the database
        return document
