"""Adding documents and listing them.

For now a document is processed inside the upload request: read with the plain reader, cut
into fixed chunks, embedded and indexed. Task 8 moves that work into a background worker.
"""

import hashlib
import logging
import posixpath
import unicodedata
from collections.abc import Callable
from uuid import UUID, uuid4

import pypdfium2
from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from research_assistant.chunking.fixed import chunk_fixed
from research_assistant.chunking.model import Chunk as ChunkData
from research_assistant.config import Settings
from research_assistant.db.models import Chunk, Document, DocumentStatus
from research_assistant.db.session import session_scope
from research_assistant.documents.detect import detect_type
from research_assistant.documents.storage import FileStore
from research_assistant.errors import UserFacingError
from research_assistant.parsing.model import ParsedDocument
from research_assistant.parsing.plain_reader import read_plain
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex, chunk_id

logger = logging.getLogger(__name__)

MAX_FILENAME_LENGTH = 200
_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown",
    "txt": "text/plain",
}
# The class below has a method called "list", so inside it the name no longer means the type.
Chunks = list[ChunkData]
Documents = list[Document]
INTERRUPTED_MESSAGE = (
    "Processing was interrupted when the app stopped. Upload the file again to try again."
)
OLD_DATA_MESSAGE = (
    "The old search data of this file could not be removed, so it was not processed again. "
    "Make sure Qdrant is running and upload the file again."
)


def _not_found() -> UserFacingError:
    # A new exception each time: a shared one would keep every traceback (and its frames) alive.
    return UserFacingError("Document not found.", status=404)


def fail_interrupted_documents() -> int:
    """Mark documents that were being processed when the app stopped as failed.

    Safe only while processing runs inside the one API process, as it does today, so any
    "processing" row at start is a leftover. Task 8 replaces this with job recovery.
    """
    with session_scope() as session:
        result = session.execute(
            update(Document)
            .where(Document.status == DocumentStatus.PROCESSING)
            .values(status=DocumentStatus.FAILED, progress=0, error=INTERRUPTED_MESSAGE)
        )
        return int(result.rowcount or 0)  # type: ignore[attr-defined]


def display_name(raw: str) -> str:
    """The name to show: the last part of the path, without control characters, at most
    ``MAX_FILENAME_LENGTH`` characters (the extension is kept)."""
    name = posixpath.basename(raw.replace("\\", "/"))
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C")).strip()
    if len(name) > MAX_FILENAME_LENGTH:
        stem, dot, extension = name.rpartition(".")
        if not dot or len(extension) > 20:
            stem, extension = name, ""
        else:
            extension = "." + extension
        name = stem[: MAX_FILENAME_LENGTH - len(extension)] + extension
    return name or "document"


def distinct_name(name: str, taken: set[str]) -> str:
    """``report.txt``, then ``report (2).txt``, ``report (3).txt``, ... the first not taken."""
    if name not in taken:
        return name
    stem, dot, extension = name.rpartition(".")
    if not dot or not stem:
        stem, extension = name, ""
    else:
        extension = "." + extension
    number = 2
    while f"{stem} ({number}){extension}" in taken:
        number += 1
    return f"{stem} ({number}){extension}"


class DocumentService:
    def __init__(
        self, store: FileStore, index: ChunkIndex, embedder: Embedder, settings: Settings
    ) -> None:
        self._store = store
        self._index = index
        self._embedder = embedder
        self._settings = settings

    def create(self, user_id: UUID, filename: str, data: bytes) -> Document:
        """Store and process a file. The same file uploaded again returns the first document.

        Processing problems do not raise: the document comes back with status "failed" and a
        plain message in ``error``. Files that are refused outright raise ``UserFacingError``.
        """
        max_bytes = self._settings.max_file_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise UserFacingError(
                f"This file is larger than the {self._settings.max_file_mb} MB limit.", status=413
            )
        file_type = detect_type(data, filename)
        if file_type == "docx":
            raise UserFacingError(
                "Word files can't be read yet. Save the file as a PDF or as text and upload that."
            )
        digest = hashlib.sha256(data).hexdigest()
        document, is_new, retry = self._register(user_id, filename, file_type, digest, len(data))
        if is_new:
            self._process(document, data, clear_first=retry)
            return self.get(user_id, document.id)
        return document

    def list(self, user_id: UUID) -> Documents:
        with session_scope() as session:
            query = select(Document).where(Document.user_id == user_id)
            return list(session.scalars(query.order_by(Document.created_at.desc(), Document.id)))

    def get(self, user_id: UUID, document_id: UUID) -> Document:
        with session_scope() as session:
            document = session.get(Document, document_id)
            if document is None or document.user_id != user_id:
                raise _not_found()
            return document

    def _register(
        self, user_id: UUID, filename: str, file_type: str, digest: str, size: int
    ) -> tuple[Document, bool, bool]:
        """The row for this file, whether this call must process it, and whether that is a retry.

        A new file gets a new row. A file that failed before keeps its row and its ID: this
        call takes it back to "processing" in one statement, so of two retries at once only
        one gets to process it.
        """
        with session_scope() as session:
            existing = self._find_existing(session, user_id, digest)
            if existing is not None and existing.status != DocumentStatus.FAILED:
                return existing, False, False
            if existing is not None:
                claimed = session.execute(
                    update(Document)
                    .where(Document.id == existing.id, Document.status == DocumentStatus.FAILED)
                    .values(status=DocumentStatus.PROCESSING, progress=0, error=None)
                ).rowcount  # type: ignore[attr-defined]
                session.refresh(existing)
                return existing, bool(claimed), bool(claimed)
            owned = session.scalar(
                select(func.count()).select_from(Document).where(Document.user_id == user_id)
            )
            if (owned or 0) >= self._settings.max_documents:
                raise UserFacingError(
                    f"You have reached the limit of {self._settings.max_documents} documents. "
                    "Delete one before adding another.",
                    status=409,
                )
            taken = set(
                session.scalars(select(Document.filename).where(Document.user_id == user_id))
            )
            document = Document(
                id=uuid4(),
                user_id=user_id,
                filename=distinct_name(display_name(filename), taken),
                content_hash=digest,
                media_type=_MEDIA_TYPES[file_type],
                size_bytes=size,
                status=DocumentStatus.PROCESSING,
            )
            session.add(document)
            try:
                session.flush()
            except IntegrityError:
                # The same file arrived twice at the same moment, and the other request won.
                session.rollback()
                winner = self._find_existing(session, user_id, digest)
                if winner is None:
                    raise
                return winner, False, False
            return document, True, False

    def _find_existing(self, session: Session, user_id: UUID, digest: str) -> Document | None:
        query = select(Document).where(Document.user_id == user_id, Document.content_hash == digest)
        return session.scalars(query).first()

    def _process(self, document: Document, data: bytes, *, clear_first: bool = False) -> None:
        """Read, chunk, embed and index. No database transaction is open while this is slow."""
        try:
            if clear_first:
                self._clear_old_data(document.id)
            path = self._store.save(document.id, data)
            parsed = read_plain(path, title=document.filename)
            chunks = chunk_fixed(parsed, self._embedder.count_tokens)
            if not chunks:
                raise UserFacingError(
                    "No text could be found in this file. Scanned pages are not supported yet."
                )
            self._save_chunks(document, chunks)
            self._index.add(
                user_id=document.user_id,
                document_id=document.id,
                title=document.filename,
                chunks=chunks,
            )
            self._mark_ready(document.id, parsed)
        except Exception as error:
            self._undo(document.id, error)

    def _save_chunks(self, document: Document, chunks: Chunks) -> None:
        chunker = self._settings.chunker
        with session_scope() as session:
            session.add_all(
                Chunk(
                    id=chunk_id(document.id, chunker, chunk.ordinal),
                    document_id=document.id,
                    user_id=document.user_id,
                    chunker=chunker,
                    ordinal=chunk.ordinal,
                    kind=chunk.kind,
                    display_text=chunk.display_text,
                    search_text=chunk.search_text,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section=chunk.section,
                    label=chunk.label,
                    table_index=chunk.table_index,
                    part_index=chunk.part_index,
                    token_count=chunk.token_count,
                )
                for chunk in chunks
            )

    def _mark_ready(self, document_id: UUID, parsed: ParsedDocument) -> None:
        with session_scope() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise RuntimeError("The document disappeared while it was processed")
            document.parsed = parsed.to_json()
            document.page_count = parsed.page_count
            document.reader = parsed.reader
            document.progress = 100
            document.error = None
            document.status = DocumentStatus.READY

    def _clear_old_data(self, document_id: UUID) -> None:
        """Before a retry: remove the vectors, chunks and file of the failed run. All must work."""
        try:
            self._index.remove_document(document_id)
            self._delete_chunks(document_id)
            self._store.delete(document_id)
        except Exception:
            logger.exception("Could not remove the old data of document %s", document_id)
            raise UserFacingError(OLD_DATA_MESSAGE) from None

    def _delete_chunks(self, document_id: UUID) -> None:
        with session_scope() as session:
            session.execute(delete(Chunk).where(Chunk.document_id == document_id))

    def _mark_failed(self, document_id: UUID, message: str) -> None:
        with session_scope() as session:
            document = session.get(Document, document_id)
            if document is not None:
                document.status = DocumentStatus.FAILED
                document.progress = 0
                document.error = message

    def _undo(self, document_id: UUID, error: Exception) -> None:
        """Remove what a failed run wrote and mark the document failed.

        Every step is tried on its own, so one that fails (Qdrant down, a locked file) does not
        keep the row from being marked. What cannot be removed is logged.
        """
        steps: list[tuple[str, Callable[[], object]]] = [
            ("remove the vectors", lambda: self._index.remove_document(document_id)),
            ("delete the stored file", lambda: self._store.delete(document_id)),
            ("delete the chunks", lambda: self._delete_chunks(document_id)),
            ("mark the document failed", lambda: self._mark_failed(document_id, message)),
        ]
        message = _failure_message(error)
        for name, step in steps:
            try:
                step()
            except Exception:
                logger.exception("Could not %s of failed document %s", name, document_id)


def _failure_message(error: Exception) -> str:
    if isinstance(error, UserFacingError):
        return error.message
    if isinstance(error, ResponseHandlingException):
        return (
            "The search index (Qdrant) is not reachable, so this file could not be added. "
            "Start Qdrant and upload the file again."
        )
    if isinstance(error, pypdfium2.PdfiumError):
        return "This PDF could not be read. It may be damaged or protected by a password."
    logger.error("Processing a document failed", exc_info=error)
    return "This file could not be processed. Try uploading it again."
