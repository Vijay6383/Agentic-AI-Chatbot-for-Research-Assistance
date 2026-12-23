"""The fixtures of the tests of summaries. The database, the queue and the index are real; the
language model is scripted."""

import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.orm import Session
from summary_support import LOOKED, Piece, Strong, at_work

from research_assistant.agent import summaries as waiting
from research_assistant.agent.graph import Agent
from research_assistant.agent.llm import ScriptedLLM
from research_assistant.config import get_settings
from research_assistant.db.models import Chunk, Document, User
from research_assistant.documents.chunks import chunk_data
from research_assistant.jobs.handlers import Services
from research_assistant.jobs.worker import run_next
from research_assistant.search.index import ChunkIndex, chunk_id
from research_assistant.search.service import SearchService
from research_assistant.summaries.service import SummaryService


@pytest.fixture(autouse=True)
def _scripted_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "scripted")
    get_settings.cache_clear()


@pytest.fixture
def scripted_llm() -> ScriptedLLM:
    return ScriptedLLM(["Not scripted."])


@pytest.fixture
def alice(make_user: Callable[..., User]) -> UUID:
    return make_user("alice@example.com").id


@pytest.fixture
def add(db: Session, index: ChunkIndex) -> Callable[..., UUID]:
    """``add(user_id, *pieces)`` stores a document that is ready, in Postgres and in the index."""

    def add_document(
        user_id: UUID,
        *pieces: Piece,
        filename: str = "paper.pdf",
        status: str = "ready",
        pages: int | None = None,
        tokens: int = 5,
    ) -> UUID:
        document = Document(
            user_id=user_id, filename=filename, content_hash=uuid4().hex, status=status,
            media_type="application/pdf", size_bytes=1, page_count=pages,
        )  # fmt: skip
        db.add(document)
        db.flush()
        rows = [
            Chunk(
                id=chunk_id(document.id, index.chunker, ordinal), document_id=document.id,
                user_id=user_id, chunker=index.chunker, ordinal=ordinal, kind="text",
                display_text=piece.text, search_text=piece.text, page_start=piece.page,
                page_end=piece.page, section=piece.section, label=piece.label, token_count=tokens,
            )
            for ordinal, piece in enumerate(pieces)
        ]  # fmt: skip
        db.add_all(rows)
        db.commit()
        if status == "ready":
            chunks = [chunk_data(row) for row in rows]
            index.add(user_id=user_id, document_id=document.id, title=filename, chunks=chunks)
        return document.id

    return add_document


@pytest.fixture
def worker(services: Services, scripted_llm: ScriptedLLM) -> Services:
    """What the worker needs, with the scripted model."""
    return replace(services, make_llm=lambda settings: scripted_llm)


@pytest.fixture
def service(index: ChunkIndex, scripted_llm: ScriptedLLM) -> SummaryService:
    return SummaryService(index, get_settings(), lambda settings: scripted_llm)


@pytest.fixture
def agent(index: ChunkIndex, scripted_llm: ScriptedLLM, service: SummaryService) -> Agent:
    return Agent(SearchService(index, Strong()), scripted_llm, None, -9.0, service)


@pytest.fixture(autouse=True)
def _look_often(monkeypatch: pytest.MonkeyPatch) -> None:
    """Look often for the end of a summary, but not for ever: a test must not hang."""
    LOOKED.clear()
    look, deadline = waiting._look, time.monotonic() + 90

    def look_until(summary_ids: list[UUID]) -> Any:
        assert time.monotonic() < deadline, "the summary was never finished"
        try:
            return look(summary_ids)
        finally:
            LOOKED.set()

    monkeypatch.setattr(waiting, "LOOK_EVERY_SECONDS", 0.02)
    monkeypatch.setattr(waiting, "_look", look_until)


@pytest.fixture
def working(worker: Services, db: Session) -> Iterator[None]:
    """The worker, from when the tables are empty (which ``db`` sees to)."""
    with at_work(partial(run_next, worker)):
        yield
