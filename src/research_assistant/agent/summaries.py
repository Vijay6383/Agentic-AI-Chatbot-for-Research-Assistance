"""Summaries and comparisons, as the tool ``summarize_documents`` needs them: which documents are
meant, the wait for the worker that makes the summaries, and what the model reads to compare."""

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from sqlalchemy import Row, select
from sqlalchemy.exc import OperationalError

from research_assistant.agent.citations import MAX_SOURCE_NUMBER, check_citations
from research_assistant.agent.events import ProgressEvent, Source
from research_assistant.agent.evidence import Counter, Selection
from research_assistant.agent.llm import (
    FORMAT_TOKENS,
    OLLAMA_ANSWER_TOKENS,
    OLLAMA_CONTEXT_TOKENS,
)
from research_assistant.agent.prompts import (
    CITE_AGAIN,
    HOW_TO_COMPARE,
    QUESTION_NOW,
    STILL_PROCESSING,
    comparing_prompt,
    cut_to_tokens,
    fit_history,
    numbers_block,
    question_text,
    summary_block,
    without_marks,
)
from research_assistant.agent.sanitize import sanitize
from research_assistant.db.models import (
    Document,
    DocumentStatus,
    Message,
    MessageStatus,
    Summary,
    SummaryStatus,
)
from research_assistant.db.session import session_scope
from research_assistant.db.setup import is_connection_failure
from research_assistant.documents.detect import KNOWN_ENDINGS
from research_assistant.errors import ChatDeleted, UserFacingError
from research_assistant.search.service import SearchHit
from research_assistant.summaries.replies import DOCUMENT_DELETED

MAX_COMPARED = 3
MAX_NAMES = 10  # that the model is told, and that a person is shown to choose from
TOLD_CHARS = 60
LOOK_EVERY_SECONDS = 1.0
HISTORY_TOKENS = 500  # of the chat, for a comparison: only to understand the question
FIRST_TRY_TOKENS = 300  # of a comparison without a source, when it is asked for again

TOO_MANY = "I can compare at most three documents at once."
WHICH_ONE = "Which document do you mean?"
WAITING = "Waiting for the worker"


# ---- which documents -----------------------------------------------------------------------------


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
    A long name is cut when what is left still means this document and no other."""
    ready = [document for document in documents if document.is_ready]
    told = []
    for document in ready[:MAX_NAMES]:
        cut = document.filename[:TOLD_CHARS]
        told.append(cut if _fitting(cut, ready) == [document] else document.filename)
    return told


def choose(documents: list[Named], names: list[str]) -> list[Named] | str:
    """The documents that are meant by these names, or what to say when that is not clear."""
    names = list(dict.fromkeys(name for name in names if name.strip()))
    if len(names) > MAX_COMPARED:
        return TOO_MANY
    ready = [document for document in documents if document.is_ready]
    if not ready:
        return STILL_PROCESSING if documents else DOCUMENT_DELETED
    chosen: list[Named] = []
    for name in names or [""]:
        fitting = _fitting(name, ready)
        if not fitting and _fitting(name, [d for d in documents if not d.is_ready]):
            return STILL_PROCESSING
        if not fitting and len(ready) == 1 and len(names) < 2:
            fitting = ready
        if len(fitting) != 1:
            shown = "\n".join(f"- {shown_name(d.filename)}" for d in (fitting or ready)[:MAX_NAMES])
            return f"{WHICH_ONE}\n\n{shown}"
        chosen += [document for document in fitting if document not in chosen]
    return chosen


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


# ---- the wait for the worker ---------------------------------------------------------------------


@dataclass(frozen=True)
class Summarized:
    document: Named
    text: str
    sources: dict[int, Source]


def wait_for(
    wanted: list[tuple[Named, UUID]],
    tell: Callable[[ProgressEvent], None],
    pause: Callable[[float], None],
    reply_id: UUID | None = None,
) -> list[Summarized]:
    """Wait until the worker has finished these summaries (a document and the ID of its summary
    each), and tell how far they are. No session stays open between two looks. The wait is over,
    with an error, when nobody can fill in the reply any more."""
    told = None
    while True:
        try:
            rows = _look([summary_id for _, summary_id in wanted], reply_id)
        except OperationalError as error:
            if not is_connection_failure(error):
                raise
            rows = None  # away for a moment; the worker goes on, and so does the wait
        if rows is not None:
            if all(row.status == SummaryStatus.READY for row in rows):
                return [_summarized(d, row) for (d, _), row in zip(wanted, rows, strict=True)]
            event = _progress([document for document, _ in wanted], rows)
            if event != told:
                tell(event)
                told = event
        pause(LOOK_EVERY_SECONDS)


def _look(summary_ids: list[UUID], reply_id: UUID | None) -> list[Row[Any]]:
    """How these summaries stand, in this order. Raises when one of them will never be there, or
    when the reply is not waiting any more."""
    query = select(
        Summary.id, Summary.status, Summary.progress, Summary.seconds_left, Summary.error,
        Summary.text, Summary.citations,
    ).where(Summary.id.in_(summary_ids))  # fmt: skip
    with session_scope() as session:
        found = {row.id: row for row in session.execute(query)}
        reply = select(Message.status).where(Message.id == reply_id)
        status = None if reply_id is None else session.scalar(reply)
    for summary_id in summary_ids:
        if summary_id not in found:
            raise UserFacingError(DOCUMENT_DELETED, status=404)
        if found[summary_id].status == SummaryStatus.FAILED:
            raise UserFacingError(found[summary_id].error or "", status=502)
    if reply_id is not None and any(row.status != SummaryStatus.READY for row in found.values()):
        if status is None:
            raise ChatDeleted
        if status != MessageStatus.PENDING:  # the API tells what is saved (``api/asking.py``)
            raise UserFacingError("The answer has ended already.", status=409)
    return [found[summary_id] for summary_id in summary_ids]


def _progress(documents: list[Named], rows: list[Row[Any]]) -> ProgressEvent:
    percent = sum(row.progress for row in rows) // len(rows)
    running = [
        d for d, row in zip(documents, rows, strict=True) if row.status == SummaryStatus.RUNNING
    ]
    if not running:
        return ProgressEvent(percent, WAITING)
    note = f"Summarizing {sanitize(running[0].filename, ())}"
    left = [row.seconds_left for row in rows if row.status != SummaryStatus.READY]
    if None not in left and sum(left) > 60:
        minutes = round(sum(left) / 60)
        note += f". About {minutes} minute{'s' * (minutes > 1)} left"
    return ProgressEvent(percent, note)


def _summarized(document: Named, row: Row[Any]) -> Summarized:
    sources = {}
    for cited in row.citations or []:
        hit = SearchHit(
            chunk_id=UUID(cited["chunk_id"]), document_id=document.id, filename=document.filename,
            text=cited["text"], kind=cited["kind"], page_start=cited["page_start"],
            page_end=cited["page_end"], section=cited["section"], label=cited["label"],
            table_index=None, ranks=None, score=None,
        )  # fmt: skip
        marker = cited["marker"]
        sources[marker] = Source(marker, "document", hit, document.filename, None, hit.text)
    return Summarized(document, row.text or "", sources)


# ---- comparing -----------------------------------------------------------------------------------


def room_to_compare(question: str, key: str, count: Counter) -> int:
    """The tokens for the summaries and the passages, so that all of it fits a local model."""
    room = OLLAMA_CONTEXT_TOKENS - OLLAMA_ANSWER_TOKENS - FORMAT_TOKENS - HISTORY_TOKENS
    room -= FIRST_TRY_TOKENS + count(CITE_AGAIN) + count(HOW_TO_COMPARE)
    return room - count(comparing_prompt(key)) - count(question) - count(QUESTION_NOW)


def comparison(
    question: str,
    history: list[BaseMessage],
    summaries: list[Summarized],
    passages: Selection,
    room: int,
    key: str,
    count: Counter,
) -> tuple[list[BaseMessage], dict[int, Source]]:
    """What the model reads to compare the documents, with its sources by number: the passages
    that a search has found, and those that the summaries cite."""
    sources = dict(passages.sources)
    numbers = {s.hit.chunk_id: number for number, s in sources.items() if s.hit is not None}
    most = (MAX_SOURCE_NUMBER - max(sources, default=0)) // len(summaries)
    renumbered: list[tuple[str, str, dict[int, Source]]] = []
    for summary in summaries:
        new, cited = {}, {}
        for old in check_citations(summary.text, set(summary.sources)).used[:most]:
            hit = summary.sources[old].hit
            assert hit is not None
            following = max((*sources, *numbers.values()), default=0) + 1
            number = new[old] = numbers.setdefault(hit.chunk_id, following)
            cited[number] = Source(number, "document", hit, hit.filename, None, hit.text)
        text = check_citations(summary.text, set(new), new).text
        renumbered.append((summary.document.filename, text, cited))
    # Cut only now: the new numbers can be longer than the old ones, and their list needs room.
    all_cited = {number: source for _, _, cited in renumbered for number, source in cited.items()}
    room -= count(passages.text) + count(_whose(all_cited | sources, key))
    blocks = []
    for name, text, cited in renumbered:
        around = count(summary_block(name, "", key))
        text = cut_to_tokens(text, room // len(renumbered) - around, count)
        blocks.append(summary_block(name, text, key))
        for number in check_citations(text, set(cited)).used:
            sources.setdefault(number, cited[number])
    earlier = fit_history(history, HISTORY_TOKENS, count, key)
    asked = question_text(question, "none", earlier)
    parts = (*blocks, passages.text, _whose(sources, key), asked, HOW_TO_COMPARE)
    text = "\n\n".join(part for part in parts if part)
    return [SystemMessage(comparing_prompt(key)), HumanMessage(text)], sources


def _whose(sources: dict[int, Source], key: str) -> str:
    """The list of the documents with the numbers of their sources."""
    documents: dict[UUID, tuple[str, list[int]]] = {}
    for number, source in sorted(sources.items()):
        if source.hit is not None:
            name = source.hit.filename
            documents.setdefault(source.hit.document_id, (name, []))[1].append(number)
    return numbers_block(list(documents.values()), key) if documents else ""


def ask_for_sources(messages: list[BaseMessage], answer: str, count: Counter) -> list[BaseMessage]:
    """The prompt for the second try, after an answer that names no source."""
    if not answer:
        return messages
    first = AIMessage(cut_to_tokens(answer, FIRST_TRY_TOKENS, count))
    return [*messages, first, HumanMessage(CITE_AGAIN)]
