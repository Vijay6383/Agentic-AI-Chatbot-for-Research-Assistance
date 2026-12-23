"""Summaries of whole documents: asked for by the agent, made by the worker, and saved.

There is one summary for each document and model. The worker writes a text about each part of the
document, saves it, and combines all of them at the end; so a run that was stopped, or failed,
goes on after the last part that is finished. A saved summary keeps the passages that it cites.
"""

import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from sqlalchemy import func, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from research_assistant.agent.citations import MAX_SOURCE_NUMBER
from research_assistant.agent.evidence import make_counter
from research_assistant.agent.llm import make_llm, model_name, no_model_message
from research_assistant.agent.model_call import Patience, Stopped
from research_assistant.chunking.model import Chunk as ChunkData
from research_assistant.config import Settings
from research_assistant.db.models import (
    Chunk,
    Document,
    DocumentStatus,
    JobKind,
    Summary,
    SummaryStatus,
)
from research_assistant.db.session import session_scope
from research_assistant.documents.chunks import chunk_data
from research_assistant.errors import UserFacingError
from research_assistant.jobs import queue
from research_assistant.search.index import ChunkIndex, chunk_id
from research_assistant.summaries.replies import end_replies, lock_summary
from research_assistant.summaries.statements import Passage, Written
from research_assistant.summaries.writer import Writer, tokens_for_part

PART_TOKENS = 3000
TOKENS_FOR_A_PAGE = 400  # of a document that has no pages
GROQ_TOKENS_FOR_A_MINUTE = 8000  # of the free plan
LONGEST_WAIT_SECONDS = 600  # for Groq's limit of a minute, not for that of a day
LOOK_AT_DOCUMENT_EVERY = 1.0  # seconds, while the model writes: has it been deleted meanwhile?

MODEL_CHANGED = "The language model of the app was changed before the summary was made. Ask again."
TOO_LONG_FOR_THE_MODEL = "The parts of this document are too long for the language model."


class TooLongToSummarize(UserFacingError):
    def __init__(self, document_id: UUID, pages: int | None, tokens: int) -> None:
        self.document_id = document_id
        length = f"{pages} pages" if pages else f"about {round(tokens / TOKENS_FOR_A_PAGE)} pages"
        super().__init__(
            f"This document is too long to summarize in one go ({length}). "
            "Ask about a section instead.",
            status=422,
        )


def split_for_summary(
    chunks: list[ChunkData], max_tokens: int = PART_TOKENS
) -> list[list[ChunkData]]:
    """The chunks in parts of at most ``max_tokens``, in order. A section is only divided when it
    is longer than a part; a single chunk that is longer is a part of its own."""
    parts: list[list[ChunkData]] = []
    room = numbers = 0
    for section in _sections(chunks):
        size = sum(chunk.token_count for chunk in section)
        if size > room and size <= max_tokens:
            room = 0  # it fits in a part of its own
        for chunk in section:
            if chunk.token_count > room or not numbers:
                parts.append([])
                room, numbers = max_tokens, MAX_SOURCE_NUMBER
            parts[-1].append(chunk)
            room -= chunk.token_count
            numbers -= 1
    return parts


def _sections(chunks: list[ChunkData]) -> list[list[ChunkData]]:
    sections: list[list[ChunkData]] = []
    for chunk in chunks:
        if sections and sections[-1][0].section == chunk.section:
            sections[-1].append(chunk)
        else:
            sections.append([chunk])
    return sections


def estimate_seconds(tokens: int, provider: str) -> int | None:
    """How long the model needs for so many tokens: with Groq its limit decides that. How fast a
    local model is shows only when it has worked."""
    return round(tokens / GROQ_TOKENS_FOR_A_MINUTE * 60) if provider == "groq" else None


def _tokens(session: Session, document_id: UUID, chunker: str, *, after: int = -1) -> int:
    """How long the document is, behind the chunk with the number ``after``."""
    return session.scalars(
        select(func.coalesce(func.sum(Chunk.token_count), 0)).where(
            Chunk.document_id == document_id, Chunk.chunker == chunker, Chunk.ordinal > after
        )
    ).one()


@dataclass(frozen=True)
class _Work:
    """What a run has to do."""

    document_id: UUID
    filename: str
    chunker: str
    chunks: list[ChunkData]
    parts: list[dict[str, Any]]  # finished by an earlier run


class SummaryService:
    def __init__(
        self,
        index: ChunkIndex,
        settings: Settings,
        make_llm: Callable[[Settings], BaseChatModel | None] = make_llm,
    ) -> None:
        self._index, self._settings, self._make_llm = index, settings, make_llm

    # ---- asked for, in the API ----

    def request(self, user_id: UUID, document_id: UUID) -> Summary:
        """The summary of the document: the saved one, or one that the worker is told to make."""
        [summary] = self.request_all(user_id, [document_id])
        return summary

    def request_all(self, user_id: UUID, document_ids: list[UUID]) -> list[Summary]:
        """The summaries of these documents, in this order. When one of them can't be made, the
        worker is not told to make any: nobody would wait for the others."""
        chunker = self._index.active().chunker
        with session_scope() as session:
            # Locked, so that two who ask at once do not both add a summary.
            found = session.execute(
                select(Document.id, Document.page_count)
                .where(
                    Document.id.in_(document_ids),
                    Document.user_id == user_id,
                    Document.status == DocumentStatus.READY,
                )
                .order_by(Document.id)
                .with_for_update(key_share=True)
            )
            pages = {row.id: row.page_count for row in found}
            if not pages.keys() >= set(document_ids):
                raise UserFacingError("Document not found.", status=404)
            return [self._saved_or_queued(session, i, pages[i], chunker) for i in document_ids]

    def _saved_or_queued(
        self, session: Session, document_id: UUID, pages: int | None, chunker: str
    ) -> Summary:
        model = model_name(self._settings)
        summary = session.scalars(
            select(Summary)
            .where(Summary.document_id == document_id, Summary.model == model)
            .with_for_update()
        ).first()
        if summary is not None and summary.status != SummaryStatus.FAILED:
            return summary
        tokens = _tokens(session, document_id, chunker)
        if tokens > self._settings.max_summary_tokens:
            raise TooLongToSummarize(document_id, pages, tokens)
        if summary is None:
            summary = Summary(document_id=document_id, model=model)
            session.add(summary)
        summary.status, summary.error = SummaryStatus.QUEUED, None  # its parts are kept
        # The parts are in order, and each says which chunks it is about.
        finished = [part["of"][2] for part in summary.parts or [] if part["of"][0] == chunker]
        left = _tokens(session, document_id, chunker, after=max(finished, default=-1))
        summary.seconds_left = estimate_seconds(left, self._settings.resolved_provider())
        session.flush()
        queue.enqueue(session, JobKind.SUMMARIZE, document_id, {"summary_id": str(summary.id)})
        return summary

    # ---- made, in the worker ----

    def run(
        self,
        summary_id: UUID,
        *,
        check: Callable[[], None] = lambda: None,
        own: Callable[[Session], None] = lambda session: None,
    ) -> None:
        """Make the summary and fill in the replies that wait for it. ``check`` raises
        ``LostJob`` when this run has to end, and ``own``, which is called in each transaction,
        when it may not write any more. Raises ``UserFacingError`` when the model can't do it."""
        work = self._begin(summary_id, own)
        if work is None:
            return
        llm = self._make_llm(self._settings)
        if llm is None:
            raise UserFacingError(no_model_message(self._settings), status=503)
        look = _Watch(work.document_id, check).look
        patience = Patience(
            threading.Event(),  # never set: it is ``look`` that ends a wait here
            lambda seconds: None,
            longest=LONGEST_WAIT_SECONDS,
            in_all=math.inf,
            look=look,
        )
        writer = Writer(llm, work.filename, make_counter(self._index.count_tokens), patience, look)
        try:
            written = self._write(summary_id, work, writer, own)
        except Stopped:
            check()  # raises when the run was told to end
            return  # the document is gone, and its deletion ends the replies
        except UserFacingError as error:
            if error.status == 413:  # its words are about a question
                raise UserFacingError(TOO_LONG_FOR_THE_MODEL, status=413) from error
            raise
        self._finish(summary_id, written, own)

    def _begin(self, summary_id: UUID, own: Callable[[Session], None]) -> _Work | None:
        """None when there is nothing to do: the summary has ended, or is gone."""
        chunker = self._index.active().chunker
        with session_scope() as session:
            own(session)
            summary = lock_summary(session, summary_id)
            if summary is None or summary.status in (SummaryStatus.READY, SummaryStatus.FAILED):
                return None
            if summary.model != model_name(self._settings):
                raise UserFacingError(MODEL_CHANGED, status=409)
            summary.status = SummaryStatus.RUNNING
            document_id = summary.document_id
            filename = session.scalars(
                select(Document.filename).where(Document.id == document_id)
            ).one()
            rows = session.scalars(
                select(Chunk)
                .where(Chunk.document_id == document_id, Chunk.chunker == chunker)
                .order_by(Chunk.ordinal)
            )
            chunks = [chunk_data(row) for row in rows]
        if not chunks:  # the search is being moved to another chunker: the job is tried again
            raise LookupError("no chunks of the active chunker")
        return _Work(document_id, filename, chunker, chunks, summary.parts or [])

    def _write(
        self, summary_id: UUID, work: _Work, writer: Writer, own: Callable[[Session], None]
    ) -> Written:
        """Write about each part that is not finished yet and save it; then combine them."""
        passages = {
            chunk.ordinal: writer.fitting(_passage(work, chunk), PART_TOKENS)
            for chunk in work.chunks
        }
        # A part is measured as the model reads it: with the marks around each source.
        parts = split_for_summary(
            [replace(c, token_count=writer.tokens(passages[c.ordinal])) for c in work.chunks]
        )
        if len(parts) == 1:
            return writer.whole([passages[c.ordinal] for c in parts[0]])
        finished = _still_good(work, parts)
        before, began = len(finished), time.monotonic()
        for number, part in enumerate(parts[before:], start=before + 1):
            written = writer.about_part([passages[c.ordinal] for c in part], number, len(parts))
            finished.append({"of": _identity(work, part), **asdict(written)})
            for_one = (time.monotonic() - began) / (number - before)
            seconds_left = self._seconds_left(parts, number, for_one)
            percent = 100 * number // (len(parts) + 1)
            with session_scope() as session:
                own(session)
                session.execute(
                    update(Summary)
                    .where(Summary.id == summary_id)
                    .values(parts=finished, progress=percent, seconds_left=seconds_left)
                )
        return writer.combined([_written(part) for part in finished])

    def _seconds_left(self, parts: list[list[ChunkData]], done: int, for_one: float) -> int:
        """For the parts after the first ``done``, and for combining them all. ``for_one``: the
        seconds one part has taken in this run."""
        tokens = sum(chunk.token_count for part in parts[done:] for chunk in part)
        tokens += len(parts) * tokens_for_part(len(parts))
        estimate = estimate_seconds(tokens, self._settings.resolved_provider())
        return round(for_one * (len(parts) - done + 1)) if estimate is None else estimate

    def _finish(self, summary_id: UUID, written: Written, own: Callable[[Session], None]) -> None:
        with session_scope() as session:
            own(session)
            summary = lock_summary(session, summary_id)
            if summary is None:
                return
            summary.status, summary.progress = SummaryStatus.READY, 100
            summary.seconds_left = summary.parts = None
            summary.text = written.text
            summary.citations = [
                {"marker": number, **asdict(passage)}
                for number, passage in enumerate(written.cited, start=1)
            ]
            end_replies(session, summary)


def end_in_failure(session: Session, summary_id: UUID, message: str) -> bool:
    """The summary can't be made. It keeps its finished parts for the next request. Returns False
    when there is nothing to fail: it is ready, or gone with its document."""
    summary = lock_summary(session, summary_id)
    if summary is None or summary.status == SummaryStatus.READY:
        return False
    summary.status, summary.error, summary.seconds_left = SummaryStatus.FAILED, message, None
    end_replies(session, summary)
    return True


# ---- the parts -----------------------------------------------------------------------------------


def _passage(work: _Work, chunk: ChunkData) -> Passage:
    return Passage(
        chunk_id=str(chunk_id(work.document_id, work.chunker, chunk.ordinal)),
        kind=chunk.kind,
        text=chunk.display_text,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        section=chunk.section,
        label=chunk.label,
    )


def _identity(work: _Work, part: list[ChunkData]) -> list[str | int]:
    """What a part is about."""
    return [work.chunker, part[0].ordinal, part[-1].ordinal]


def _still_good(work: _Work, parts: list[list[ChunkData]]) -> list[dict[str, Any]]:
    """The finished parts of an earlier run, as far as they are about the same chunks as now:
    ``reindex`` may have split the document in another way since."""
    good = []
    for saved, part in zip(work.parts, parts, strict=False):
        if saved["of"] != _identity(work, part):
            break
        good.append(saved)
    return good


def _written(saved: dict[str, Any]) -> Written:
    return Written(saved["text"], [Passage(**passage) for passage in saved["cited"]])


class _Watch:
    """Whether a run is still wanted. It is asked while the model writes, where any other error
    would pass for one of the model: so it raises ``Stopped``."""

    def __init__(self, document_id: UUID, check: Callable[[], None]) -> None:
        self._document_id, self._check = document_id, check
        self._looked = time.monotonic()

    def look(self) -> None:
        try:
            self._check()
        except queue.LostJob:
            raise Stopped from None
        if time.monotonic() - self._looked < LOOK_AT_DOCUMENT_EVERY:
            return
        self._looked = time.monotonic()
        try:
            with session_scope() as session:
                status = session.scalar(
                    select(Document.status).where(Document.id == self._document_id)
                )
        except OperationalError:  # the model does not need the database: go on
            return
        if status is None or status == DocumentStatus.DELETING:
            raise Stopped
