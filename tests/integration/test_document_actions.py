"""What the API does with documents now that the worker processes them: the answer is "accepted",
and retrying and deleting are jobs too."""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException
from service_support import FrozenTime, drain_jobs
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from test_jobs import NOTE, job_of, make_service, new_document
from test_thin_path import ask, upload

from research_assistant.agent.llm import ScriptedLLM
from research_assistant.api import deps
from research_assistant.config import get_settings
from research_assistant.db.models import Document, Job, User
from research_assistant.documents.service import STILL_DELETING, DocumentService
from research_assistant.errors import UserFacingError
from research_assistant.jobs import queue
from research_assistant.search.index import ChunkIndex


def job_count(db: Session) -> int:
    db.expire_all()
    return db.scalar(select(func.count()).select_from(Job)) or 0


# ---- adding -----------------------------------------------------------------------------------


def test_adding_a_file_answers_202_straight_away_for_a_new_file_and_for_one_already_there(
    client: TestClient, db: Session
):
    first = client.post("/documents", files={"file": ("a.txt", NOTE)})
    assert first.status_code == 202
    assert first.json()["status"] == "queued" and first.json()["progress"] == 0
    again = client.post("/documents", files={"file": ("other-name.txt", NOTE)})
    assert again.status_code == 202 and again.json()["id"] == first.json()["id"]
    assert job_count(db) == 1  # the same file is not queued twice


def test_a_file_name_keeps_its_letters_on_its_whole_way(
    client: TestClient, scripted_llm: ScriptedLLM
):
    """Into the list, to the model, and into the source of an answer."""
    names = [
        "Résumé.txt",
        "paper – final.txt",
        "论文.txt",
        "отчёт.txt",
        "🎲 rules.txt",
        'a "b".txt',
    ]
    for number, name in enumerate(names):
        document = upload(client, name, NOTE + b"%d" % number)
        assert (document["filename"], document["status"]) == (name, "ready")
        scripted_llm.calls.clear()
        answer = ask(client, "What dropout rate was used?", document_ids=[document["id"]])
        assert [source["filename"] for source in answer["sources"]] == [name]
        assert name in "".join(str(message.content) for message in scripted_llm.calls[-1])
    assert [document["filename"] for document in client.get("/documents").json()] == names[::-1]


def test_a_document_stays_queued_while_no_worker_runs(client: TestClient):
    posted = client.post("/documents", files={"file": ("a.txt", NOTE)}).json()
    assert client.get(f"/documents/{posted['id']}").json()["status"] == "queued"
    assert [d["status"] for d in client.get("/documents").json()] == ["queued"]


def test_the_api_needs_neither_the_embedder_nor_qdrant_to_add_list_show_retry_or_delete(
    client: TestClient, db: Session
):
    app: FastAPI = client.app  # type: ignore[assignment]

    def unavailable() -> None:
        raise ResponseHandlingException(ConnectionError("refused"))

    app.dependency_overrides[deps.get_index] = unavailable
    app.dependency_overrides[deps.get_embedder] = unavailable
    app.dependency_overrides[deps.get_qdrant] = unavailable
    posted = client.post("/documents", files={"file": ("a.txt", NOTE)})
    assert posted.status_code == 202
    document_id = posted.json()["id"]
    db.execute(update(Document).values(status="failed", error="x"))
    db.commit()
    assert client.get("/documents").status_code == 200
    assert client.get(f"/documents/{document_id}").status_code == 200
    assert client.post(f"/documents/{document_id}/retry").status_code == 202
    assert client.delete(f"/documents/{document_id}").status_code == 202


def test_two_uploads_at_the_same_time_cannot_both_pass_the_limit_or_take_one_name(
    db: Session,
    make_user: Callable[..., User],
    files_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("MAX_DOCUMENTS", "1")
    get_settings.cache_clear()
    user = make_user()
    service = make_service()
    both_started = threading.Barrier(2, timeout=10)
    real_lock = DocumentService._lock_user
    started: set[int] = set()

    def lock_after_both_started(session: Session, user_id: UUID) -> None:
        if threading.get_ident() not in started:
            started.add(threading.get_ident())
            both_started.wait()
        real_lock(session, user_id)

    monkeypatch.setattr(DocumentService, "_lock_user", staticmethod(lock_after_both_started))
    outcomes: list[str] = []

    def add(data: bytes) -> None:
        try:
            service.create(user.id, "same.txt", data)
            outcomes.append("added")
        except UserFacingError as error:
            outcomes.append(error.message)

    threads = [threading.Thread(target=add, args=(data,)) for data in (b"One.\n", b"Two.\n")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert sorted(outcomes) == sorted(
        ["added", "You have reached the limit of 1 documents. Delete one before adding another."]
    )
    assert db.scalar(select(func.count()).select_from(Document)) == 1


def test_two_uploads_at_the_same_time_with_one_name_get_two_names(
    db: Session, make_user: Callable[..., User], files_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    user = make_user()
    service = make_service()
    both_started = threading.Barrier(2, timeout=10)
    real_lock = DocumentService._lock_user
    started: set[int] = set()

    def lock_after_both_started(session: Session, user_id: UUID) -> None:
        if threading.get_ident() not in started:
            started.add(threading.get_ident())
            both_started.wait()
        real_lock(session, user_id)

    monkeypatch.setattr(DocumentService, "_lock_user", staticmethod(lock_after_both_started))
    names: list[str] = []
    threads = [
        threading.Thread(
            target=lambda data=data: names.append(
                service.create(user.id, "same.txt", data).filename
            )
        )
        for data in (b"One.\n", b"Two.\n")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert sorted(names) == ["same (2).txt", "same.txt"]


# ---- retrying ---------------------------------------------------------------------------------


def test_retry_queues_a_failed_document_again_and_a_second_click_changes_nothing(
    client: TestClient, db: Session, frozen_time: FrozenTime
):
    posted = client.post("/documents", files={"file": ("a.txt", NOTE)}).json()
    db.execute(update(Document).values(status="failed", progress=0, error="It broke."))
    db.commit()
    assert job_count(db) == 1

    retried = client.post(f"/documents/{posted['id']}/retry")
    assert retried.status_code == 202
    assert (retried.json()["status"], retried.json()["error"]) == ("queued", None)
    assert job_count(db) == 2
    again = client.post(f"/documents/{posted['id']}/retry")  # already queued: nothing to retry
    assert again.status_code == 202 and again.json()["status"] == "queued"
    assert job_count(db) == 2

    drain_jobs(client.app)  # type: ignore[arg-type]
    assert client.get(f"/documents/{posted['id']}").json()["status"] == "ready"
    done = client.post(f"/documents/{posted['id']}/retry")  # ready: returned as it is
    assert done.status_code == 202 and done.json()["status"] == "ready" and job_count(db) == 2


# ---- deleting ---------------------------------------------------------------------------------


def test_delete_hides_the_document_at_once_and_queues_one_delete_job_even_when_repeated(
    client: TestClient, db: Session
):
    posted = client.post("/documents", files={"file": ("a.txt", NOTE)}).json()
    first = client.delete(f"/documents/{posted['id']}")
    assert first.status_code == 202 and first.json() == {"id": posted["id"], "status": "deleting"}
    assert client.get("/documents").json() == []  # hidden at once
    assert client.get(f"/documents/{posted['id']}").status_code == 404
    assert client.post(f"/documents/{posted['id']}/retry").status_code == 404
    kinds = sorted(j.kind for j in db.scalars(select(Job)))
    assert kinds == ["delete", "process"]  # in the same transaction as the change of status

    again = client.delete(f"/documents/{posted['id']}")  # repeated: no error, no second job
    assert again.status_code == 202
    assert job_count(db) == 2

    drain_jobs(client.app)  # type: ignore[arg-type]
    assert db.scalar(select(func.count()).select_from(Document)) == 0
    assert client.delete(f"/documents/{posted['id']}").status_code == 404  # gone now


def test_the_same_file_uploaded_while_it_is_being_deleted_is_refused_for_now(
    client: TestClient, db: Session
):
    posted = client.post("/documents", files={"file": ("a.txt", NOTE)}).json()
    client.delete(f"/documents/{posted['id']}")
    refused = client.post("/documents", files={"file": ("a.txt", NOTE)})
    assert refused.status_code == 409
    assert refused.json() == {"message": "This file is still being deleted. Try again in a moment."}
    assert STILL_DELETING == refused.json()["message"]
    drain_jobs(client.app)  # type: ignore[arg-type]
    assert client.post("/documents", files={"file": ("a.txt", NOTE)}).status_code == 202


def test_a_delete_job_never_gives_up_and_the_document_stays_hidden(
    client: TestClient,
    db: Session,
    frozen_time: FrozenTime,
    monkeypatch: pytest.MonkeyPatch,
    files_dir: Path,
):
    posted = upload(client, "a.txt", NOTE)
    real_remove = ChunkIndex.remove_document
    monkeypatch.setattr(
        ChunkIndex, "remove_document", lambda self, i: (_ for _ in ()).throw(RuntimeError("down"))
    )
    client.delete(f"/documents/{posted['id']}")
    for _ in range(queue.MAX_ATTEMPTS):
        assert drain_jobs(client.app) == 1  # type: ignore[arg-type]
        frozen_time.advance(121)
    document = Document(id=UUID(posted["id"]))
    job = job_of(db, document, "delete")
    assert job.status == "queued" and job.attempts == 3  # not failed: tried again, later
    assert (job.run_after - queue.now()).total_seconds() > 120
    assert client.get(f"/documents/{posted['id']}").status_code == 404  # still hidden
    assert drain_jobs(client.app) == 0  # type: ignore[arg-type]

    monkeypatch.setattr(ChunkIndex, "remove_document", real_remove)  # Qdrant works again
    frozen_time.advance(queue.DELETE_LATER_PAUSE)
    assert drain_jobs(client.app) == 1  # type: ignore[arg-type]
    db.expire_all()
    assert db.scalar(select(func.count()).select_from(Document)) == 0
    assert list(files_dir.iterdir()) == []


def test_deleting_removes_a_half_written_file_too(
    db: Session, make_user: Callable[..., User], services: Any, files_dir: Path
):
    from research_assistant.jobs.worker import work_until_idle

    user = make_user()
    document = new_document(user)
    leftover = files_dir / f"{document.id}.partial"
    leftover.write_bytes(b"half")
    make_service().delete(user.id, document.id)
    work_until_idle(services)
    assert list(files_dir.iterdir()) == []
    db.expire_all()
    assert db.get(Document, document.id) is None
