"""What each kind of job does. A new kind of job needs one more entry in ``HANDLERS``.

A handler does the work and raises when it cannot. It never changes the status of its job:
``worker.py`` turns what a handler does into "done", "try again" or "failed". A handler raises
``PermanentError`` when trying again cannot help (its text is shown to the person), and lets any
other error through (it is logged, and the person sees ``GENERIC_FAILURE``).

Every step of a handler can safely run twice: a job that was half done when its worker died is
run again from the start.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import pypdfium2
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from research_assistant.chunking.fixed import chunk_fixed
from research_assistant.chunking.model import Chunk as ChunkData
from research_assistant.config import Settings
from research_assistant.db.models import (
    Chunk,
    Citation,
    Document,
    DocumentStatus,
    Job,
    JobKind,
    JobStatus,
)
from research_assistant.db.session import session_scope
from research_assistant.documents.storage import FileStore
from research_assistant.errors import UserFacingError, safe_reason
from research_assistant.jobs import queue
from research_assistant.parsing.model import ParsedDocument
from research_assistant.parsing.plain_reader import read_plain
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex, chunk_id

logger = logging.getLogger(__name__)

GENERIC_FAILURE = "Something went wrong while reading this file. You can try again."
NO_TEXT = "No text could be found in this file. Scanned pages are not supported yet."
BAD_PDF = "This PDF could not be read. It may be damaged or protected by a password."
FILE_MISSING = "The stored copy of this file is missing. Upload the file again."
EMBED_BATCH = 32  # chunks embedded between two looks at progress and at the lease


class PermanentError(Exception):
    """Trying again cannot help. Its text is shown to the person, so it must be safe to show."""


@dataclass(frozen=True)
class Services:
    """What a job needs besides the database."""

    store: FileStore
    index: ChunkIndex
    embedder: Embedder
    settings: Settings


class Run:
    """What one run of a job can ask of the worker."""

    def __init__(self, services: Services, lost: threading.Event, stop: threading.Event) -> None:
        self.services = services
        self._lost = lost
        self._stop = stop

    def check(self) -> None:
        """Called between the steps. Raises ``LostJob`` when the job belongs to someone else now
        or the worker is stopping: the run ends there, and changes nothing more."""
        if self._lost.is_set():
            raise queue.LostJob("the job was taken over")
        if self._stop.is_set():
            raise queue.LostJob("the worker is stopping")


@dataclass(frozen=True)
class JobHandler:
    run: Callable[[Job, Run], None]
    # In the transaction that marks the job failed for good: tell the document.
    # It returns whether it did: False when there was nothing to fail (the job is then done).
    failed: Callable[[Session, Job, str], bool] | None = None
    # Just before that, while the job is still owned (no retry can start before it is over): tidy
    # up what cannot be done in the transaction. May fail; is logged, and the failure goes on.
    tidy_before_failure: Callable[[Job, Services], None] | None = None
    # For a job that ran out of attempts without ending (it kills its worker). Returns True when
    # there is nothing left to do (the document is gone), so the job is simply done.
    abandon: Callable[[Job, Services], bool] | None = None


# ---- process ---------------------------------------------------------------------------------


def forget_document_data(services: Services, document_id: UUID) -> None:
    """Remove the vectors and the file of a document. Safe to run twice."""
    services.index.remove_document(document_id)
    services.store.delete(document_id)


def queue_removal(session: Session, document_id: UUID) -> None:
    """Queue a delete job for a document, unless one is waiting already: the handler copes with
    a document that is gone, and never gives up. Used when a cleanup could not be done."""
    waiting = session.scalar(
        select(Job.id)
        .where(
            Job.document_id == document_id,
            Job.kind == JobKind.DELETE,
            Job.status == JobStatus.QUEUED,
        )
        .limit(1)
    )
    if waiting is None:
        queue.enqueue(session, JobKind.DELETE, document_id)


def forget_or_queue_removal(services: Services, document_id: UUID) -> None:
    """Remove the data of a document that is gone or being deleted. When that fails (Qdrant is
    away), a delete job is queued to do it later: nobody else would."""
    try:
        forget_document_data(services, document_id)
    except Exception as error:
        logger.warning("Could not remove the data of a deleted document: %s", safe_reason(error))
        try:
            with session_scope() as session:
                queue_removal(session, document_id)
        except Exception as queue_error:
            logger.warning("Could not queue its removal: %s", safe_reason(queue_error))


def _document_is_gone_or_deleting(document_id: UUID) -> bool:
    with session_scope() as session:
        status = session.scalar(select(Document.status).where(Document.id == document_id))
    return status is None or status == DocumentStatus.DELETING


def _begin(job: Job) -> tuple[UUID, str] | None:
    """Take the document into "processing". Returns (user, file name), or None when there is
    nothing to do: the document is ready already, failed since, or gone."""
    with session_scope() as session:
        queue.require_owner(session, job)
        document = session.scalars(
            select(Document).where(Document.id == job.document_id).with_for_update()
        ).first()
        if document is None or document.status == DocumentStatus.DELETING:
            return None
        if document.status not in (DocumentStatus.QUEUED, DocumentStatus.PROCESSING):
            return None
        document.status = DocumentStatus.PROCESSING
        document.progress = max(document.progress, 5)
        return document.user_id, document.filename


def _set_progress(job: Job, percent: int) -> bool:
    """Show the progress. Returns False when the document is no longer "processing" (it was
    deleted meanwhile): there is no point going on."""
    with session_scope() as session:
        queue.require_owner(session, job)  # a run that lost its job changes nothing
        changed = session.execute(
            update(Document)
            .where(Document.id == job.document_id, Document.status == DocumentStatus.PROCESSING)
            .values(progress=percent)
        ).rowcount  # type: ignore[attr-defined]
    return bool(changed)


def _read(path: Any, title: str) -> ParsedDocument:
    try:
        return read_plain(path, title=title)
    except UserFacingError as error:
        raise PermanentError(error.message) from None
    except pypdfium2.PdfiumError as error:
        logger.warning("A PDF could not be read (%s)", type(error).__name__)
        raise PermanentError(BAD_PDF) from None


def _replace_chunks(job: Job, user_id: UUID, chunker: str, chunks: list[ChunkData]) -> None:
    """Save the chunks of a run. What an earlier run saved is replaced in the same transaction."""
    document_id = job.document_id
    with session_scope() as session:
        queue.require_owner(session, job)  # a run that lost its job changes nothing
        session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        session.add_all(
            Chunk(
                id=chunk_id(document_id, chunker, chunk.ordinal),
                document_id=document_id,
                user_id=user_id,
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


def _mark_ready(job: Job, services: Services, parsed: ParsedDocument) -> None:
    """The last step: ready, but only while this run still owns the job and the document is
    still "processing". Otherwise (it was deleted meanwhile) remove what this run wrote."""
    with session_scope() as session:
        queue.require_owner(session, job)  # a run that lost its job changes nothing
        changed = session.execute(
            update(Document)
            .where(Document.id == job.document_id, Document.status == DocumentStatus.PROCESSING)
            .values(
                status=DocumentStatus.READY,
                progress=100,
                error=None,
                parsed=parsed.to_json(),
                page_count=parsed.page_count,
                reader=parsed.reader,
            )
        ).rowcount  # type: ignore[attr-defined]
    if not changed and _document_is_gone_or_deleting(job.document_id):
        forget_or_queue_removal(services, job.document_id)


def process(job: Job, run: Run) -> None:
    """Read, chunk, embed and index one document, then make it ready.

    A run that loses its job (or is told to stop) changes nothing and removes nothing, because the
    run that has the job writes the same IDs. Only when the document is gone or being deleted does
    it remove what it wrote: nobody else will.
    """
    try:
        _process(job, run)
    except BaseException:
        # Whatever ended the run (a lost job, a stop, a timeout, a permanent error): when the
        # document is gone or being deleted, what this run wrote is removed, because a batch
        # may have reached Qdrant even when the call that sent it raised.
        try:
            if _document_is_gone_or_deleting(job.document_id):
                forget_or_queue_removal(run.services, job.document_id)
        except Exception as error:
            logger.warning("Could not look after a deleted document: %s", safe_reason(error))
        raise


def _document_went_away(job: Job, services: Services) -> None:
    """The document was deleted while it was processed: stop here and remove what this run
    wrote. The job is done; the delete job does the rest."""
    if _document_is_gone_or_deleting(job.document_id):
        forget_or_queue_removal(services, job.document_id)


def _process(job: Job, run: Run) -> None:
    services = run.services
    begun = _begin(job)
    if begun is None:
        if _document_is_gone_or_deleting(job.document_id):
            forget_or_queue_removal(services, job.document_id)  # what an earlier run left
        return
    user_id, filename = begun
    path = services.store.path(job.document_id)
    if not path.is_file():
        raise PermanentError(FILE_MISSING)
    run.check()
    parsed = _read(path, filename)
    if not _set_progress(job, 15):
        _document_went_away(job, services)
        return
    chunks = chunk_fixed(parsed, services.embedder.count_tokens)
    if not chunks:
        raise PermanentError(NO_TEXT)
    run.check()
    _replace_chunks(job, user_id, services.settings.chunker, chunks)
    if not _set_progress(job, 25):
        _document_went_away(job, services)
        return
    for start in range(0, len(chunks), EMBED_BATCH):
        run.check()
        services.index.add(
            user_id=user_id,
            document_id=job.document_id,
            title=filename,
            chunks=chunks[start : start + EMBED_BATCH],
        )
        done = min(start + EMBED_BATCH, len(chunks))
        if not _set_progress(job, 25 + 70 * done // len(chunks)):
            _document_went_away(job, services)
            return
    run.check()
    _mark_ready(job, services, parsed)


def _process_failed(session: Session, job: Job, message: str) -> bool:
    """Mark the document failed, and only then remove its chunks. A document that is ready (its
    run made it ready and died before the job was marked done), gone or being deleted is not
    touched: returns False, and the job is done."""
    changed = session.execute(
        update(Document)
        .where(
            Document.id == job.document_id,
            Document.status.in_([DocumentStatus.QUEUED, DocumentStatus.PROCESSING]),
        )
        .values(status=DocumentStatus.FAILED, progress=0, error=message)
    ).rowcount  # type: ignore[attr-defined]
    if changed:
        session.execute(delete(Chunk).where(Chunk.document_id == job.document_id))
    return bool(changed)


def _process_tidy(job: Job, services: Services) -> None:
    """Before the document is marked failed: nothing of it stays in the index. A failed document
    keeps its file (a retry needs it). A document that is ready keeps everything."""
    with session_scope() as session:
        status = session.scalar(select(Document.status).where(Document.id == job.document_id))
    if status in (DocumentStatus.QUEUED, DocumentStatus.PROCESSING):
        services.index.remove_document(job.document_id)


def _process_abandon(job: Job, services: Services) -> bool:
    if _document_is_gone_or_deleting(job.document_id):
        forget_or_queue_removal(services, job.document_id)
        return True
    return False


# ---- delete ----------------------------------------------------------------------------------


def delete_document(job: Job, run: Run) -> None:
    """Remove vectors, then the file, then the row. The citations of the document stay, without
    the excerpt of its text."""
    services = run.services
    services.index.remove_document(job.document_id)
    run.check()
    services.store.delete(job.document_id)
    run.check()
    with session_scope() as session:
        # Lock the document first: an answer that cites it and is being saved right now finishes
        # (and is blanked below) before this goes on, or has not cited it by then.
        session.execute(select(Document.id).where(Document.id == job.document_id).with_for_update())
        session.execute(
            update(Citation).where(Citation.document_id == job.document_id).values(excerpt=None)
        )
        session.execute(
            delete(Document).where(
                Document.id == job.document_id, Document.status == DocumentStatus.DELETING
            )
        )


HANDLERS: dict[str, JobHandler] = {
    JobKind.PROCESS: JobHandler(
        run=process,
        failed=_process_failed,
        tidy_before_failure=_process_tidy,
        abandon=_process_abandon,
    ),
    JobKind.DELETE: JobHandler(run=delete_document),
}
