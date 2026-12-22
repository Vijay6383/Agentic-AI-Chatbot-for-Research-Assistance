"""Search over one user's documents. The index finds chunk IDs; Postgres supplies the text."""

import time
from dataclasses import dataclass, replace
from typing import Literal
from uuid import UUID

from sqlalchemy import select

from research_assistant.chunking.model import MAX_CHARACTERS_PER_TOKEN
from research_assistant.chunking.structural import table_markdown
from research_assistant.db.models import Chunk, ChunkKind, Document, DocumentStatus
from research_assistant.db.session import session_scope
from research_assistant.parsing.model import ParsedDocument
from research_assistant.search.index import ChunkIndex

OVERFETCH = 3
SearchMode = Literal["keyword", "meaning", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class StageRanks:
    """Where the chunk stood after each stage (1 is best); None when the stage did not run."""

    meaning: int | None
    keyword: int | None
    fused: int | None
    final: int


@dataclass(frozen=True)
class SearchHit:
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
    ranks: StageRanks
    score: float | None


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    timings_ms: dict[str, int]


class SearchService:
    def __init__(self, index: ChunkIndex) -> None:
        self._index = index

    def search(
        self,
        user_id: UUID,
        query: str,
        *,
        document_ids: list[UUID] | None = None,
        mode: SearchMode = "hybrid_rerank",
        limit: int = 6,
    ) -> SearchResult:
        """The best chunks for ``query``, best first, from this user's ready documents only.

        Only ``mode="meaning"`` exists so far (Task 11 adds the others). Text always comes
        from Postgres; an ID the index returns that Postgres does not confirm is dropped.
        """
        if mode != "meaning":
            raise NotImplementedError(f"Search mode {mode!r} is not available yet")
        searching = loading = 0.0
        # Rows can be missing for IDs the index gave: ``reindex`` removes the old ones right
        # after it has moved the search. So then the index is asked once more.
        for _ in range(2):
            started = time.perf_counter()
            # Ask for more than needed: vectors that Postgres does not confirm are dropped
            # below, and must not take the place of real results.
            ids = self._index.meaning(user_id, query, limit * OVERFETCH, document_ids)
            searched = time.perf_counter()
            hits = self._load(user_id, ids)
            searching += searched - started
            loading += time.perf_counter() - searched
            if len(hits) == len(ids):
                break
        return SearchResult(
            hits=hits[:limit],
            timings_ms={"meaning": round(searching * 1000), "load": round(loading * 1000)},
        )

    def expand_table(self, user_id: UUID, hit: SearchHit, max_tokens: int = 1500) -> SearchHit:
        """``hit`` with the whole table as its text, when it is a piece of a table of this
        user's that has at most ``max_tokens`` tokens. Otherwise ``hit`` as it is."""
        if hit.kind != ChunkKind.TABLE or hit.table_index is None:
            return hit
        with session_scope() as session:
            parsed = session.scalar(
                select(Document.parsed).where(
                    Document.id == hit.document_id,
                    Document.user_id == user_id,
                    Document.status == DocumentStatus.READY,
                )
            )
        if parsed is None:
            return hit
        tables = [b.table for b in ParsedDocument.from_json(parsed).blocks if b.table is not None]
        if hit.table_index >= len(tables):
            return hit
        whole = table_markdown(tables[hit.table_index])
        if (
            len(whole) > max_tokens * MAX_CHARACTERS_PER_TOKEN  # checked first: not counted
            or self._index.count_tokens(whole) > max_tokens
        ):
            return hit
        return replace(hit, text=whole)

    def _load(self, user_id: UUID, ids: list[UUID]) -> list[SearchHit]:
        if not ids:
            return []
        query = (
            select(Chunk, Document.filename)
            .join(Document, Document.id == Chunk.document_id)
            .where(
                Chunk.id.in_(ids),
                Chunk.user_id == user_id,
                Document.user_id == user_id,
                Document.status == DocumentStatus.READY,
            )
        )
        with session_scope() as session:
            found = {chunk.id: (chunk, filename) for chunk, filename in session.execute(query)}
        hits: list[SearchHit] = []
        for position, chunk_id in enumerate(ids, start=1):  # the order of the index
            if chunk_id not in found:
                continue
            chunk, filename = found[chunk_id]
            hits.append(
                SearchHit(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=filename,
                    text=chunk.display_text,
                    kind=chunk.kind,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section=chunk.section,
                    label=chunk.label,
                    table_index=chunk.table_index,
                    ranks=StageRanks(
                        meaning=position, keyword=None, fused=None, final=len(hits) + 1
                    ),
                    score=None,
                )
            )
        return hits
