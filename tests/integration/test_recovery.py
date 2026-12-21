"""Documents that fail or are interrupted can be uploaded again; searches stay exact."""

import threading
import time
from collections.abc import Callable
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from test_api_edges import app_index, count_points
from test_thin_path import upload

from research_assistant.config import get_settings
from research_assistant.db.models import Chunk, Document, User
from research_assistant.documents.service import DocumentService
from research_assistant.documents.storage import FileStore
from research_assistant.errors import UserFacingError
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex, chunk_id
from research_assistant.search.service import SearchService


def make_service(client: TestClient, embedder: Embedder) -> DocumentService:
    settings = get_settings()
    return DocumentService(FileStore(settings.files_dir), app_index(client), embedder, settings)


def fail_adding(monkeypatch: pytest.MonkeyPatch) -> None:
    real_add = ChunkIndex.add

    def add_then_fail(self: ChunkIndex, **kwargs: Any) -> None:
        real_add(self, **kwargs)
        raise RuntimeError("Qdrant broke")

    monkeypatch.setattr(ChunkIndex, "add", add_then_fail)


# ---- point 1: a failed row is always marked, and leftovers are failed at start ------------------


def test_every_cleanup_step_is_tried_and_the_row_is_still_marked_failed(
    client: TestClient,
    db: Session,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
    caplog: pytest.LogCaptureFixture,
):
    fail_adding(monkeypatch)

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError("file is locked")

    def gone(*args: object, **kwargs: object) -> None:
        raise RuntimeError("qdrant gone")

    monkeypatch.setattr(FileStore, "delete", refuse)
    monkeypatch.setattr(ChunkIndex, "remove_document", gone)
    monkeypatch.setattr(DocumentService, "_delete_chunks", lambda *a: gone())
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    assert doc["status"] == "failed" and doc["error"]
    assert "locked" not in str(doc)
    assert "file is locked" in caplog.text  # the failure of each step is logged


def test_leftover_processing_rows_are_failed_when_the_api_starts(
    make_app: Callable[..., Any], db: Session, make_user: Callable[..., User], scripted_llm: Any
):
    user = make_user()
    stuck = Document(
        user_id=user.id, filename="a.pdf", content_hash="h", media_type="application/pdf",
        size_bytes=1, status="processing",
    )  # fmt: skip
    ready = Document(
        user_id=user.id, filename="b.pdf", content_hash="h2", media_type="application/pdf",
        size_bytes=1, status="ready",
    )  # fmt: skip
    db.add_all([stuck, ready])
    db.commit()
    with TestClient(make_app(scripted_llm)):
        pass
    db.refresh(stuck)
    db.refresh(ready)
    assert stuck.status == "failed" and "upload the file again" in (stuck.error or "").lower()
    assert ready.status == "ready"


# ---- point 2: a retry keeps the row, clears the old data, and runs once ----------------------


def test_a_retry_keeps_the_document_and_removes_what_the_failure_left(
    client: TestClient,
    db: Session,
    qdrant: QdrantClient,
    embedder: Embedder,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    index = app_index(client)
    real_add, real_remove = ChunkIndex.add, ChunkIndex.remove_document
    fail_adding(monkeypatch)
    monkeypatch.setattr(ChunkIndex, "remove_document", lambda *a, **k: 1 / 0)  # cannot clean up
    first = upload(client, "paper.pdf", two_page_pdf_bytes)
    assert first["status"] == "failed"
    assert count_points(qdrant, index, first["id"]) > 0  # the vectors are still there

    second = upload(client, "paper.pdf", two_page_pdf_bytes)  # old vectors cannot be removed
    assert second["id"] == first["id"] and second["status"] == "failed"
    assert "old" in second["error"] and "removed" in second["error"]
    assert count_points(qdrant, index, first["id"]) > 0

    monkeypatch.setattr(ChunkIndex, "add", real_add)
    monkeypatch.setattr(ChunkIndex, "remove_document", real_remove)
    third = upload(client, "paper.pdf", two_page_pdf_bytes)
    assert third["id"] == first["id"] and third["status"] == "ready" and third["error"] is None
    rows = db.scalar(select(func.count()).select_from(Chunk))
    assert count_points(qdrant, index, first["id"]) == rows
    assert db.scalar(select(func.count()).select_from(Document)) == 1


def test_two_retries_of_the_same_failed_file_at_once_process_it_once(
    client: TestClient,
    db: Session,
    embedder: Embedder,
    make_user: Callable[..., User],
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    service = make_service(client, embedder)
    real_add = ChunkIndex.add
    fail_adding(monkeypatch)
    failed = service.create(user.id, "paper.pdf", two_page_pdf_bytes)
    assert failed.status == "failed"
    monkeypatch.setattr(ChunkIndex, "add", real_add)

    # Make both calls read the row as "failed" before either claims it.
    both_read = threading.Barrier(2, timeout=10)
    real_find = DocumentService._find_existing
    waited: set[int] = set()

    def find_then_wait(self: DocumentService, *args: Any) -> Document | None:
        found = real_find(self, *args)
        if found is not None and threading.get_ident() not in waited:
            waited.add(threading.get_ident())
            both_read.wait()
        return found

    monkeypatch.setattr(DocumentService, "_find_existing", find_then_wait)
    runs: list[int] = []
    real_process = DocumentService._process

    def slow_process(self: DocumentService, *args: Any, **kwargs: Any) -> None:
        runs.append(1)
        time.sleep(0.5)
        real_process(self, *args, **kwargs)

    monkeypatch.setattr(DocumentService, "_process", slow_process)
    results: list[Document] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(service.create(user.id, "paper.pdf", two_page_pdf_bytes))
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(runs) == 1
    assert [r.id for r in results] == [failed.id, failed.id]


class OrphansFirst:
    """An index whose best matches are vectors that Postgres does not know."""

    def __init__(self, real_ids: list[UUID], orphans: int) -> None:
        self._ids = [uuid4() for _ in range(orphans)] + real_ids
        self.asked_for: int | None = None

    def meaning(self, user_id: UUID, query: str, limit: int, document_ids: Any) -> list[UUID]:
        self.asked_for = limit
        return self._ids[:limit]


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


def test_every_not_found_is_a_new_exception_object(
    client: TestClient, embedder: Embedder, make_user: Callable[..., User]
):
    service = make_service(client, embedder)
    user = make_user()
    errors = []
    for _ in range(2):
        with pytest.raises(UserFacingError) as error:
            service.get(user.id, uuid4())
        errors.append(error.value)
    assert errors[0] is not errors[1]
