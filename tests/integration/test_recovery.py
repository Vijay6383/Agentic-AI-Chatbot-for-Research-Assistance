"""Documents that fail can be tried again; searches stay exact."""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from service_support import FrozenTime, drain_jobs, waiting_for_a_lock
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from test_api_edges import app_index, count_points
from test_job_worker import wait_for
from test_thin_path import upload

from research_assistant.config import get_settings
from research_assistant.db.models import Chunk, Document, Job, User
from research_assistant.documents.service import DocumentService
from research_assistant.documents.storage import FileStore
from research_assistant.errors import UserFacingError
from research_assistant.jobs.handlers import GENERIC_FAILURE
from research_assistant.search.index import ChunkIndex, chunk_id
from research_assistant.search.service import SearchService


def make_service() -> DocumentService:
    settings = get_settings()
    return DocumentService(FileStore(settings.files_dir), settings)


def fail_adding(monkeypatch: pytest.MonkeyPatch) -> None:
    real_add = ChunkIndex.add

    def add_then_fail(self: ChunkIndex, **kwargs: Any) -> None:
        real_add(self, **kwargs)
        raise RuntimeError("Qdrant broke")

    monkeypatch.setattr(ChunkIndex, "add", add_then_fail)


def fail_for_good(client: TestClient, clock: FrozenTime) -> None:
    """Work off the queue, moving the clock past each retry pause, until nothing is left."""
    while drain_jobs(client.app):  # type: ignore[arg-type]
        clock.advance(121)


# ---- a failed document is retried: same row, no leftovers, one run ----------------------------


def test_a_retry_keeps_the_document_and_the_file_and_leaves_nothing_in_the_index(
    client: TestClient,
    db: Session,
    qdrant: QdrantClient,
    files_dir: Path,
    frozen_time: FrozenTime,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    index = app_index(client)
    real_add = ChunkIndex.add
    fail_adding(monkeypatch)
    first = upload(client, "paper.pdf", two_page_pdf_bytes, work=False)
    fail_for_good(client, frozen_time)
    failed = client.get(f"/documents/{first['id']}").json()
    assert failed["status"] == "failed" and failed["error"] == GENERIC_FAILURE
    assert count_points(qdrant, index, first["id"]) == 0  # the vectors it wrote were removed
    assert db.scalar(select(func.count()).select_from(Chunk)) == 0
    assert [p.name for p in files_dir.iterdir()] == [first["id"]]  # the file stays for a retry

    monkeypatch.setattr(ChunkIndex, "add", real_add)
    retried = client.post(f"/documents/{first['id']}/retry")
    assert retried.status_code == 202 and retried.json()["status"] == "queued"
    drain_jobs(client.app)  # type: ignore[arg-type]
    third = client.get(f"/documents/{first['id']}").json()
    assert third["status"] == "ready" and third["error"] is None
    rows = db.scalar(select(func.count()).select_from(Chunk))
    assert count_points(qdrant, index, first["id"]) == rows
    assert db.scalar(select(func.count()).select_from(Document)) == 1


def test_two_retries_of_the_same_failed_document_at_once_queue_one_job(
    client: TestClient,
    db: Session,
    make_user: Callable[..., User],
    frozen_time: FrozenTime,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    service = make_service()
    document = service.create(user.id, "paper.pdf", two_page_pdf_bytes)
    db.execute(update(Document).values(status="failed", error="x"))
    db.commit()
    jobs_before = db.scalar(select(func.count()).select_from(Job))

    # Both calls read the document before either has changed it, if the row is not locked: the
    # first one waits after reading until the second has read too, or is seen waiting for the lock.
    real_owned = DocumentService._owned
    read: list[int] = []
    order = threading.Lock()

    def owned_and_wait_for_the_other(*args: Any) -> Document:
        document = real_owned(*args)
        with order:
            read.append(threading.get_ident())
            first = len(read) == 1
        if first:
            wait_for(lambda: len(read) == 2 or waiting_for_a_lock(), "the other call")
        return document

    monkeypatch.setattr(DocumentService, "_owned", staticmethod(owned_and_wait_for_the_other))
    results: list[Document] = []
    threads = [
        threading.Thread(target=lambda: results.append(service.retry(user.id, document.id)))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert [r.id for r in results] == [document.id, document.id]
    assert db.scalar(select(func.count()).select_from(Job)) == (jobs_before or 0) + 1


class OrphansFirst:
    """An index whose best matches are vectors that Postgres does not know."""

    def __init__(self, real_ids: list[UUID], orphans: int) -> None:
        self._ids = [uuid4() for _ in range(orphans)] + real_ids
        self.asked_for: int | None = None

    def embed_query(self, query: str) -> list[float]:
        return []

    def search(self, user_id: UUID, *, limit: int, **kwargs: Any) -> tuple[list[UUID], list[UUID]]:
        self.asked_for = limit
        return self._ids[:limit], []


def test_search_asks_for_more_than_it_needs_and_cuts_after_the_check(
    db: Session, make_user: Callable[..., User]
):
    user = make_user()
    document = Document(
        user_id=user.id, filename="a.txt", content_hash="h", media_type="text/plain",
        size_bytes=1, status="ready",
    )  # fmt: skip
    db.add(document)
    db.flush()
    real_ids = []
    for ordinal in range(8):
        real_ids.append(chunk_id(document.id, "fixed-v1", ordinal))
        db.add(
            Chunk(
                id=real_ids[-1], document_id=document.id, user_id=user.id, chunker="fixed-v1",
                ordinal=ordinal, kind="text", display_text=f"text {ordinal}",
                search_text=f"text {ordinal}", page_start=1, page_end=1, token_count=3,
            )
        )  # fmt: skip
    db.commit()
    index = OrphansFirst(real_ids, orphans=6)  # six leftovers push out the real ones
    result = SearchService(index).search(user.id, "q", mode="meaning", limit=6)  # type: ignore[arg-type]
    assert index.asked_for == 18
    assert [hit.text for hit in result.hits] == [f"text {n}" for n in range(6)][:6]
    assert [hit.ranks.final for hit in result.hits] == [1, 2, 3, 4, 5, 6]
    assert len(result.hits) == 6


# ---- point 7 ---------------------------------------------------------------------------------


def test_every_not_found_is_a_new_exception_object(make_user: Callable[..., User]):
    service = make_service()
    user = make_user()
    errors = []
    for _ in range(2):
        with pytest.raises(UserFacingError) as error:
            service.get(user.id, uuid4())
        errors.append(error.value)
    assert errors[0] is not errors[1]
