"""Moving the search to the collection the settings name, while the app keeps running.

The new collection is filled from the text that was read before (``documents.parsed``), and the
alias is moved in one step; only then are the old collection and chunk rows removed. A run that
was stopped leaves the search where it was (or where it got to), and the next run finishes.
"""

from collections.abc import Callable
from uuid import UUID

from sqlalchemy import delete, select

from research_assistant.chunking.model import Chunk as ChunkData
from research_assistant.db.locks import (
    REINDEX_LOCK,
    SPLITTING_LOCK,
    advisory_lock,
    try_advisory_lock,
)
from research_assistant.db.models import Chunk, Document, DocumentStatus
from research_assistant.db.session import session_scope
from research_assistant.jobs.handlers import (
    EMBED_BATCH,
    Services,
    chunk_rows,
    remove_if_deleted,
    split_document,
)
from research_assistant.parsing.model import ParsedDocument


class ReindexRunning(RuntimeError):
    def __init__(self) -> None:
        super().__init__("A reindex is already running.")


def reindex(services: Services, say: Callable[[str], None] = print) -> None:
    """Make the collection of the settings the searched one, with every ready document in it."""
    with try_advisory_lock(REINDEX_LOCK) as taken:
        if not taken:
            raise ReindexRunning
        index = services.index
        if index.active_collection() == index.collection:
            say("The search index is up to date.")
        else:
            say(f"Filling {index.collection}. Searches use the old index meanwhile.")
            index.renew()  # nothing of an earlier run that was stopped stays in it
            done: set[UUID] = set()
            _fill(services, done)
            # Workers hold this lock while they write: with it alone, nothing gets ready.
            with advisory_lock(SPLITTING_LOCK) as require_lock:
                _fill(services, done)  # what got ready while the collection was filled
                require_lock()  # without it, something may be getting ready elsewhere
                index.switch()
            count = len(done)
            say(f"Searches use the new index now: {count} document{'' if count == 1 else 's'}.")
        index.remove_other_collections()
        with session_scope() as session:
            session.execute(delete(Chunk).where(Chunk.chunker != index.chunker))


def _fill(services: Services, done: set[UUID]) -> None:
    """Write every ready document that is not in ``done`` yet to the new collection."""
    with session_scope() as session:
        ready = session.scalars(
            select(Document.id)
            .where(Document.status == DocumentStatus.READY)
            .order_by(Document.created_at, Document.id)
        ).all()
    for document_id in ready:
        if document_id not in done:
            _index(services, document_id)
            done.add(document_id)


def _index(services: Services, document_id: UUID) -> None:
    """One document into the new collection, with its chunk rows. Rows that this chunker has
    made before are used as they are: the searched collection may be showing them."""
    index = services.index
    with session_scope() as session:
        document = session.get(Document, document_id)
        saved = session.scalars(
            select(Chunk)
            .where(Chunk.document_id == document_id, Chunk.chunker == index.chunker)
            .order_by(Chunk.ordinal)
        ).all()
    if document is None or document.status != DocumentStatus.READY:
        return
    if saved:
        chunks = [_chunk(row) for row in saved]
    else:
        assert document.parsed is not None  # a document is made ready together with its text
        parsed = ParsedDocument.from_json(document.parsed)
        chunks = split_document(index.chunker, parsed, services.embedder.count_tokens)
        with session_scope() as session:
            still_there = session.scalar(
                select(Document.id)
                .where(Document.id == document_id, Document.status == DocumentStatus.READY)
                .with_for_update(read=True, key_share=True)  # not removed until the rows are in
            )
            if still_there is None:
                return
            session.add_all(chunk_rows(document_id, document.user_id, index.chunker, chunks))
    for start in range(0, len(chunks), EMBED_BATCH):
        index.add(
            user_id=document.user_id,
            document_id=document_id,
            title=document.filename,
            chunks=chunks[start : start + EMBED_BATCH],
        )
    remove_if_deleted(services, document_id)


def _chunk(row: Chunk) -> ChunkData:
    return ChunkData(
        ordinal=row.ordinal,
        kind="table" if row.kind == "table" else "text",
        display_text=row.display_text,
        search_text=row.search_text,
        page_start=row.page_start,
        page_end=row.page_end,
        section=row.section,
        label=row.label,
        table_index=row.table_index,
        part_index=row.part_index,
        token_count=row.token_count,
    )
