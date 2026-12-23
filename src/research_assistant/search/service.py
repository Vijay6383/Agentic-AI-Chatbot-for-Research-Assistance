"""Search over one user's documents. The index finds chunk IDs; Postgres supplies the text."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Literal, get_args
from uuid import UUID

from sqlalchemy import select

from research_assistant.chunking.model import MAX_CHARACTERS_PER_TOKEN
from research_assistant.chunking.structural import table_markdown
from research_assistant.db.models import Chunk, ChunkKind, Document, DocumentStatus
from research_assistant.db.session import session_scope
from research_assistant.parsing.model import ParsedDocument
from research_assistant.search.fusion import fuse, vote
from research_assistant.search.index import ChunkIndex, indexed_text
from research_assistant.search.reranker import Scorer

CANDIDATES = 50  # asked of each search before the two are merged
RERANKED = 20  # the best of the merged list that the reranking model reads
OVERFETCH = 3
SearchMode = Literal["keyword", "meaning", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class StageRanks:
    """Where the chunk stood after each stage (1 is best).

    ``meaning`` and ``keyword`` are its places in the lists of the two searches, as the index gave
    them, ``fused`` its place in their merged list, and ``reranked`` its place in the reranking
    model's order among those it read: None when the stage did not run or the chunk is not in that
    list. ``final`` is its place in the answer, without gaps.
    """

    meaning: int | None
    keyword: int | None
    fused: int | None
    reranked: int | None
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
    ranks: StageRanks | None  # None when it was not found by a search but is cited by a summary
    # "hybrid_rerank": the reranking model's own score (higher is better, may be negative).
    # "hybrid": the fused score. "meaning" and "keyword": None.
    # With "hybrid_rerank" the hits are NOT in the order of this score: see ``search``.
    score: float | None


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    timings_ms: dict[str, int]


class SearchService:
    def __init__(self, index: ChunkIndex, reranker: Scorer | None = None) -> None:
        """``reranker`` is needed by the mode "hybrid_rerank" only."""
        self._index = index
        self._reranker = reranker

    def search(
        self,
        user_id: UUID,
        query: str,
        *,
        document_ids: list[UUID] | None = None,
        mode: SearchMode = "hybrid_rerank",
        limit: int = 6,
    ) -> SearchResult:
        """The best chunks for ``query``, best first, from this user's ready documents only;
        with ``document_ids``, from those of them that are named.

        "meaning" and "keyword" are one search each. "hybrid" merges the two with Reciprocal Rank
        Fusion. "hybrid_rerank" also lets the reranking model order the best of that, and orders
        them by the places in the two searches and in the model's order together (``fusion.vote``):
        the model has a vote, not the last word. Its own score is on each hit, and a later hit may
        have a higher one. Text always comes from Postgres; an ID the index returns that Postgres
        does not confirm is dropped.

        ``timings_ms`` has "embed", "search", "load" and "rerank", each only when that stage ran,
        and "total".
        """
        if mode not in get_args(SearchMode):  # a misspelt one must not pass for another
            raise ValueError(f"Unknown search mode {mode!r}")
        started = time.perf_counter()
        timings: dict[str, float] = {}
        if document_ids is not None and not document_ids:
            return SearchResult([], _milliseconds(timings, started))
        hybrid = mode in ("hybrid", "hybrid_rerank")
        vector = None
        if mode != "keyword":
            with _timed(timings, "embed"):
                vector = self._index.embed_query(query)
        # A single search asks for more than needed: chunks that Postgres does not confirm are
        # dropped below, and must not take the place of real results.
        asked = CANDIDATES if hybrid else limit * OVERFETCH
        # Rows can be missing for IDs the index gave: ``reindex`` removes the old ones right
        # after it has moved the search. So then the index is asked once more.
        for _ in range(2):
            with _timed(timings, "search"):
                meant, worded = self._index.search(
                    user_id,
                    vector=vector,
                    words=None if mode == "meaning" else query,
                    limit=asked,
                    document_ids=document_ids,
                )
                fused = fuse([meant, worded]) if hybrid else []
                ids = [chunk for chunk, _score in fused] if hybrid else meant or worded
            with _timed(timings, "load"):
                rows = self._load(user_id, ids)
            if len(rows) == len(ids):
                break

        best = [chunk for chunk in ids if chunk in rows]
        scores: dict[UUID, float] = dict(fused)
        meaning_places, keyword_places = _places(meant), _places(worded)
        reranked_places: dict[UUID, int] = {}
        if mode == "hybrid_rerank" and best:
            best = best[: max(RERANKED, limit)]
            with _timed(timings, "rerank"):
                scores = self._rerank(query, best, rows)
            # Both sorts keep the merged order where two are equal.
            reranked_places = _places(sorted(best, key=lambda chunk: -scores[chunk]))
            best.sort(
                key=lambda chunk: (
                    -vote(
                        meaning_places.get(chunk), keyword_places.get(chunk), reranked_places[chunk]
                    )
                )
            )

        fused_places = _places([chunk for chunk, _score in fused])
        hits = []
        for final, chunk in enumerate(best[:limit], start=1):
            ranks = StageRanks(
                meaning=meaning_places.get(chunk),
                keyword=keyword_places.get(chunk),
                fused=fused_places.get(chunk),
                reranked=reranked_places.get(chunk),
                final=final,
            )
            hits.append(_hit(*rows[chunk], ranks, scores.get(chunk)))
        return SearchResult(hits, _milliseconds(timings, started))

    def _rerank(
        self, query: str, ids: list[UUID], rows: dict[UUID, tuple[Chunk, str]]
    ) -> dict[UUID, float]:
        if self._reranker is None:
            raise ValueError('The search mode "hybrid_rerank" needs a reranker')
        # The file name is the title, as in the jobs that add chunks to the index.
        read = [indexed_text(filename, row) for row, filename in (rows[chunk] for chunk in ids)]
        scores = self._reranker.score(query, read)
        return dict(zip(ids, scores, strict=True))

    def count_tokens(self, text: str) -> int:
        """How many tokens the embedding model sees in ``text``."""
        return self._index.count_tokens(text)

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

    def _load(self, user_id: UUID, ids: list[UUID]) -> dict[UUID, tuple[Chunk, str]]:
        """Of ``ids``, the chunks of this user's ready documents, each with its file name."""
        if not ids:
            return {}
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
            return {chunk.id: (chunk, filename) for chunk, filename in session.execute(query)}


def _hit(chunk: Chunk, filename: str, ranks: StageRanks, score: float | None) -> SearchHit:
    return SearchHit(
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
        ranks=ranks,
        score=score,
    )


def _places(ranking: list[UUID]) -> dict[UUID, int]:
    return {chunk: place for place, chunk in enumerate(ranking, start=1)}


@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    """Add the seconds the block takes to ``timings[stage]``."""
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - started


def _milliseconds(timings: dict[str, float], started: float) -> dict[str, int]:
    timings = {**timings, "total": time.perf_counter() - started}
    return {stage: round(seconds * 1000) for stage, seconds in timings.items()}
