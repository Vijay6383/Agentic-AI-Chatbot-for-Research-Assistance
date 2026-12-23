"""The API's failure paths: errors, other users, failed processing, races, services down."""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException
from service_support import FrozenTime, drain_jobs
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from test_thin_path import ask, upload

from research_assistant.agent.llm import ScriptedLLM
from research_assistant.api import deps
from research_assistant.api.app import create_app
from research_assistant.api.deps import current_user
from research_assistant.config import get_settings
from research_assistant.db.migrate import _MIGRATION_LOCK_KEY, upgrade_database_locked
from research_assistant.db.models import Chunk, Document, Job, User
from research_assistant.db.session import get_engine
from research_assistant.documents.service import DocumentService
from research_assistant.documents.storage import FileStore
from research_assistant.errors import UserFacingError
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex
from research_assistant.search.service import SearchService


def count_points(qdrant: QdrantClient, index: ChunkIndex, document_id: str) -> int:
    only_this = models.Filter(
        must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
    )
    return qdrant.count(index.collection, count_filter=only_this, exact=True).count


def app_index(client: TestClient) -> ChunkIndex:
    """The index the API under test uses."""
    app: FastAPI = client.app  # type: ignore[assignment]
    index: ChunkIndex = app.dependency_overrides[deps.get_index]()
    return index


def only_message(response: httpx.Response) -> str:
    body = response.json()
    assert list(body) == ["message"] and isinstance(body["message"], str) and body["message"]
    return str(body["message"])


# ---- errors have one shape ------------------------------------------------------------------


def test_every_kind_of_error_has_the_same_shape(client: TestClient, client_without_llm: TestClient):
    chat_id = client.post("/chats").json()["id"]
    responses = {
        404: client.get(f"/documents/{uuid4()}"),
        405: client.delete("/documents"),
        "no such address": client.get("/nowhere"),
        "bad id": client.get("/documents/not-a-uuid"),
        "no question": client.post(f"/chats/{chat_id}/messages", json={}),
        "blank question": client.post(f"/chats/{chat_id}/messages", json={"question": "  "}),
        "no file": client.post("/documents", files={"other": ("x.txt", b"x")}),
        "not a form": client.post("/documents", json={"a": 1}),
        "unsupported": client.post("/documents", files={"file": ("a.bin", b"\x00\x01\x02")}),
        "no model": client_without_llm.post(
            f"/chats/{client_without_llm.post('/chats').json()['id']}/messages",
            json={"question": "Hello?"},
        ),
    }
    statuses = {key: response.status_code for key, response in responses.items()}
    assert statuses == {
        404: 404,
        405: 405,
        "no such address": 404,
        "bad id": 422,
        "no question": 422,
        "blank question": 422,
        "no file": 422,
        "not a form": 415,
        "unsupported": 400,
        "no model": 503,
    }
    for response in responses.values():
        only_message(response)
    assert "question" in only_message(responses["no question"])  # names the field in plain words


@pytest.mark.parametrize("body", [b'{"question": "Why?"', b"Why?", b'{"question": "\xff"}'])
def test_a_body_that_is_not_json_is_explained_in_plain_words(client: TestClient, body: bytes):
    address = f"/chats/{client.post('/chats').json()['id']}/messages"
    response = client.post(address, content=body, headers={"Content-Type": "application/json"})
    assert response.status_code in (400, 422)
    assert only_message(response) == (
        "The request could not be read: its body is not valid JSON. Correct it and send it again."
    )


def test_a_wrong_method_is_answered_with_the_ones_there_are(client: TestClient):
    response = client.put(f"/documents/{uuid4()}/retry")
    assert response.status_code == 405 and only_message(response) == "Method Not Allowed."
    assert response.headers["Allow"] == "POST"


def test_an_unexpected_error_shows_one_generic_sentence_and_logs_the_rest(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("password=hunter2 in /srv/secret/path")

    monkeypatch.setattr(DocumentService, "list", explode)
    response = client.get("/documents")
    assert response.status_code == 500
    assert only_message(response) == "Something went wrong on our side. Try again in a moment."
    assert "hunter2" not in response.text
    assert "hunter2" in caplog.text


# ---- other people's things ------------------------------------------------------------------


def test_another_users_document_and_chat_give_404(
    client: TestClient, make_user: Callable[..., User], two_page_pdf_bytes: bytes
):
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    chat_id = client.post("/chats").json()["id"]
    ask(client, "What dropout rate was used?", chat_id)

    other = make_user("other@example.com")
    app: FastAPI = client.app  # type: ignore[assignment]
    app.dependency_overrides[current_user] = lambda: other

    assert client.get(f"/documents/{doc['id']}").status_code == 404
    assert client.get("/documents").json() == []
    assert only_message(client.get(f"/chats/{chat_id}")) == "Chat not found."
    asked = client.post(f"/chats/{chat_id}/messages", json={"question": "What dropout?"})
    assert asked.status_code == 404
    # The other person's own questions never see the first person's documents.
    own_chat = client.post("/chats").json()["id"]
    assert ask(client, "What dropout rate was used?", own_chat)["citations"] == []
    # An identical file is a separate document for them, not the first person's.
    assert upload(client, "paper.pdf", two_page_pdf_bytes)["id"] != doc["id"]


def test_the_index_may_return_ids_that_postgres_does_not_confirm(
    client: TestClient,
    db: Session,
    make_user: Callable[..., User],
):
    """Vectors with no matching ready chunk for this user are dropped, never shown."""
    user = make_user("owner@example.com")
    intruder = make_user("intruder@example.com")
    orphan_document = uuid4()
    chunker = get_settings().chunker
    from research_assistant.chunking.model import Chunk as ChunkData

    chunk = ChunkData(
        0, "text", "Dropout was 0.1.", "Dropout was 0.1.", 1, 1, None, None, None, None, 5
    )
    fixed = app_index(client)
    fixed.add(user_id=user.id, document_id=orphan_document, title="ghost.txt", chunks=[chunk])
    assert fixed.meaning(user.id, "dropout", 5, None)  # the index does hold it

    search = SearchService(fixed)
    assert search.search(user.id, "dropout", mode="meaning").hits == []  # no row in Postgres

    # A real chunk of the owner, whose document is still processing, and a stranger's search.
    document = Document(
        user_id=user.id, filename="a.txt", content_hash="h", media_type="text/plain",
        size_bytes=1, status="processing",
    )  # fmt: skip
    db.add(document)
    db.flush()
    from research_assistant.search.index import chunk_id

    db.add(
        Chunk(
            id=chunk_id(document.id, chunker, 0), document_id=document.id, user_id=user.id,
            chunker=chunker, ordinal=0, kind="text", display_text="Dropout was 0.1.",
            search_text="Dropout was 0.1.", page_start=1, page_end=1, token_count=5,
        )
    )  # fmt: skip
    db.commit()
    fixed.add(user_id=user.id, document_id=document.id, title="a.txt", chunks=[chunk])
    assert search.search(user.id, "dropout", mode="meaning").hits == []  # not ready yet
    document.status = "ready"
    db.commit()
    hits = search.search(user.id, "dropout", mode="meaning").hits
    assert [hit.text for hit in hits] == ["Dropout was 0.1."]
    assert hits[0].ranks.meaning == 1 and hits[0].filename == "a.txt"
    assert search.search(intruder.id, "dropout", mode="meaning").hits == []


# ---- the model fails ------------------------------------------------------------------------


def test_a_model_timeout_gives_a_plain_message_not_a_500(
    client: TestClient,
    scripted_llm: ScriptedLLM,
    two_page_pdf_bytes: bytes,
    caplog: pytest.LogCaptureFixture,
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    scripted_llm.responses[:] = [httpx.ReadTimeout("timed out after 180 s")]
    response = client.post(
        f"/chats/{client.post('/chats').json()['id']}/messages", json={"question": "Dropout?"}
    )
    assert response.status_code == 504
    assert "took too long" in only_message(response)
    assert "180" not in response.text
    assert "did not answer in time (ReadTimeout)" in caplog.text  # logged, without its text
    assert "180" not in caplog.text


# ---- processing fails -----------------------------------------------------------------------


def test_a_processing_failure_leaves_no_chunks_or_vectors_and_a_retry_works(
    client: TestClient,
    db: Session,
    files_dir: Path,
    qdrant: QdrantClient,
    frozen_time: FrozenTime,
    two_page_pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
):
    real_add = ChunkIndex.add
    written: list[str] = []

    def add_then_fail(self: ChunkIndex, **kwargs: Any) -> None:
        real_add(self, **kwargs)  # the vectors are in Qdrant when it fails
        written.append(str(kwargs["document_id"]))
        raise RuntimeError("Qdrant broke at /secret/place")

    monkeypatch.setattr(ChunkIndex, "add", add_then_fail)
    doc = upload(client, "paper.pdf", two_page_pdf_bytes, work=False)
    while drain_jobs(client.app):  # type: ignore[arg-type]
        frozen_time.advance(121)  # past the pause before the next attempt
    doc = client.get(f"/documents/{doc['id']}").json()
    assert doc["status"] == "failed"
    assert doc["error"] == "Something went wrong while reading this file. You can try again."
    assert "secret" not in str(doc)
    assert written == [doc["id"]] * 3  # three attempts

    index = app_index(client)
    assert db.scalar(select(func.count()).select_from(Chunk)) == 0
    assert count_points(qdrant, index, doc["id"]) == 0
    assert [p.name for p in files_dir.rglob("*") if p.is_file()] == [doc["id"]]  # kept for retry
    assert db.scalar(select(func.count()).select_from(Document)) == 1

    monkeypatch.setattr(ChunkIndex, "add", real_add)
    again = upload(client, "paper.pdf", two_page_pdf_bytes)  # the same file tries again
    assert again["status"] == "ready" and again["id"] == doc["id"]  # the same row
    assert db.scalar(select(func.count()).select_from(Document)) == 1


def test_a_file_with_no_text_fails_with_a_plain_message(client: TestClient):
    from pdf_builder import build_pdf

    doc = upload(client, "blank.pdf", build_pdf([[]]))
    assert doc["status"] == "failed"
    assert doc["error"] == "This PDF is scanned, so it has no readable text."


def test_a_damaged_pdf_fails_with_a_plain_message(client: TestClient):
    doc = upload(client, "broken.pdf", b"%PDF-1.4\nthis is not a pdf at all")
    assert doc["status"] == "failed"
    assert doc["error"] == "This file is damaged and can't be opened."


def test_two_identical_uploads_at_the_same_time_give_one_document_and_one_job(
    db: Session,
    make_user: Callable[..., User],
    two_page_pdf_bytes: bytes,
    files_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    user = make_user()
    settings = get_settings()
    service = DocumentService(FileStore(settings.files_dir), settings)
    results: list[Document] = []
    both_started = threading.Barrier(2, timeout=10)
    real_lock = DocumentService._lock_user
    started: set[int] = set()

    def lock_after_both_started(session: Session, user_id: UUID) -> None:
        if threading.get_ident() not in started:
            started.add(threading.get_ident())
            both_started.wait()  # both requests are here before either takes its turn
        real_lock(session, user_id)

    monkeypatch.setattr(DocumentService, "_lock_user", staticmethod(lock_after_both_started))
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
    assert len(results) == 2 and results[0].id == results[1].id
    assert db.scalar(select(func.count()).select_from(Document)) == 1
    assert db.scalar(select(func.count()).select_from(Job)) == 1


# ---- services down ---------------------------------------------------------------------------


class FlakyQdrant:
    """The real Qdrant client, which can be switched off: then every call fails the way a
    refused connection does."""

    def __init__(self, real: QdrantClient) -> None:
        self._real = real
        self.down = True

    def __getattr__(self, name: str) -> Any:
        if self.down:
            raise ResponseHandlingException(ConnectionError("connection refused"))
        return getattr(self._real, name)


def test_the_api_starts_while_qdrant_is_down_and_sets_up_the_index_when_it_is_back(
    make_app: Callable[..., FastAPI],
    qdrant: QdrantClient,
    embedder: Embedder,
    scripted_llm: ScriptedLLM,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
    sign_up: Callable[..., dict[str, str]],
):
    flaky = FlakyQdrant(qdrant)
    real_get_qdrant, real_get_embedder = deps.get_qdrant, deps.get_embedder
    deps.reset()
    app = make_app(scripted_llm)
    app.dependency_overrides.pop(deps.get_index)  # the real index wiring, on the flaky client
    app.dependency_overrides[deps.get_qdrant] = lambda: flaky
    try:
        with monkeypatch.context() as patch:
            patch.setattr(deps, "get_qdrant", lambda: flaky)
            patch.setattr(deps, "get_embedder", lambda: embedder)
            with TestClient(app, raise_server_exceptions=False) as client:  # the start works
                client.headers.update(sign_up(client))
                health = client.get("/health/ready")
                assert health.status_code == 503
                assert health.json()["ready"] is False
                assert health.json()["checks"]["postgres"]["ok"] is True
                assert health.json()["checks"]["qdrant"]["ok"] is False
                assert "Qdrant" in health.json()["checks"]["qdrant"]["detail"]

                chat_id = client.post("/chats").json()["id"]
                asked = client.post(f"/chats/{chat_id}/messages", json={"question": "Dropout?"})
                assert asked.status_code == 503 and "Qdrant" in only_message(asked)

                flaky.down = False  # Qdrant is back
                assert client.get("/health/ready").status_code == 200
                doc = upload(client, "paper.pdf", two_page_pdf_bytes)
                assert doc["status"] == "ready"
                assert ask(client, "What dropout rate was used?")["citations"]
    finally:
        deps.reset()
    assert (real_get_qdrant, real_get_embedder) == (deps.get_qdrant, deps.get_embedder)


class CountingEvent(threading.Event):
    """An event that tells how many threads are waiting for it."""

    waiting = 0
    all_waiting = threading.Event()
    expected = 0

    def wait(self, timeout: float | None = None) -> bool:
        type(self).waiting += 1
        if type(self).waiting >= type(self).expected:
            type(self).all_waiting.set()
        return super().wait(timeout)


def test_requests_do_not_queue_behind_each_other_while_the_index_cannot_be_set_up(
    qdrant: QdrantClient,
    embedder: Embedder,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    deps.reset()
    entered, release = threading.Event(), threading.Event()
    attempts: list[int] = []

    def slow_failing_ensure(self: ChunkIndex) -> None:
        attempts.append(1)
        entered.set()
        assert release.wait(30)
        raise ResponseHandlingException(ConnectionError("password=hunter2"))

    monkeypatch.setattr(ChunkIndex, "ensure", slow_failing_ensure)
    monkeypatch.setattr(deps, "get_qdrant", lambda: qdrant)
    monkeypatch.setattr(deps, "get_embedder", lambda: embedder)
    CountingEvent.waiting, CountingEvent.expected = 0, 4
    CountingEvent.all_waiting.clear()
    monkeypatch.setattr(deps, "_Attempt", type("Attempt", (deps._Attempt,), {}))
    original_init = deps._Attempt.__init__

    def init_with_counting_event(self: Any) -> None:
        original_init(self)
        self.done = CountingEvent()

    monkeypatch.setattr(deps._Attempt, "__init__", init_with_counting_event)
    errors: list[BaseException] = []

    def ask_for_the_index() -> None:
        try:
            deps.get_index()
        except BaseException as error:
            errors.append(error)

    try:
        leader = threading.Thread(target=ask_for_the_index)
        leader.start()
        assert entered.wait(30)
        others = [threading.Thread(target=ask_for_the_index) for _ in range(4)]
        for thread in others:
            thread.start()
        assert CountingEvent.all_waiting.wait(30)  # all four wait for the leader's attempt
        release.set()
        for thread in [leader, *others]:
            thread.join(30)
    finally:
        release.set()
        monkeypatch.undo()  # the real functions back, so reset() can clear their caches
        deps.reset()
    assert len(attempts) == 1  # one attempt, not five one after the other
    assert sorted(type(e).__name__ for e in errors) == ["AttemptFailed"] * 4 + [
        "ResponseHandlingException"
    ]
    assert caplog.text.count("The search index cannot be set up") == 1  # said once
    assert "hunter2" not in caplog.text  # the kind of error, not its text


def test_a_request_that_shared_a_failed_attempt_is_answered_like_the_one_that_made_it():
    app = create_app()

    @app.get("/shared")
    def shared() -> None:
        raise deps.AttemptFailed(ResponseHandlingException(ConnectionError("x")))

    response = TestClient(app, raise_server_exceptions=False).get("/shared")
    assert response.status_code == 503
    assert (
        only_message(response)
        == "The search index (Qdrant) is not reachable. Start it and try again."
    )


def test_an_unexpected_answer_from_qdrant_is_logged_with_its_traceback(
    caplog: pytest.LogCaptureFixture,
):
    from httpx import Headers
    from qdrant_client.http.exceptions import UnexpectedResponse

    app = create_app()

    @app.get("/leader")
    def leader() -> None:
        raise UnexpectedResponse(503, "Error", b"Service internal error", Headers())

    TestClient(app, raise_server_exceptions=False).get("/leader")
    [record] = [r for r in caplog.records if r.getMessage() == "Qdrant did not answer"]
    assert record.exc_info is not None and record.exc_info[2] is not None  # a traceback
    assert isinstance(record.exc_info[1], UnexpectedResponse)  # of the error itself


def test_an_unexpected_answer_from_qdrant_gives_the_same_503_to_the_request_that_tried():
    """The request that sets the index up gets the error itself, the ones that waited for it get
    ``AttemptFailed``: both are answered the same way."""
    from httpx import Headers
    from qdrant_client.http.exceptions import UnexpectedResponse

    app = create_app()

    @app.get("/leader")
    def leader() -> None:
        raise UnexpectedResponse(503, "Error", b"Service internal error", Headers())

    @app.get("/follower")
    def follower() -> None:
        raise deps.AttemptFailed(UnexpectedResponse(503, "Error", b"x", Headers()))

    client = TestClient(app, raise_server_exceptions=False)
    answers = [
        (r.status_code, only_message(r)) for r in (client.get("/leader"), client.get("/follower"))
    ]
    assert (
        answers[0]
        == answers[1]
        == (
            503,
            "The search index (Qdrant) is not reachable. Start it and try again.",
        )
    )


def test_programs_that_start_together_take_turns_migrating(db: Session):
    holder = get_engine().connect().execution_options(isolation_level="AUTOCOMMIT")
    holder.execute(text("SELECT pg_advisory_lock(:key)"), {"key": _MIGRATION_LOCK_KEY})
    finished = threading.Event()

    def start() -> None:
        upgrade_database_locked()
        finished.set()

    thread = threading.Thread(target=start)
    thread.start()
    try:
        assert not finished.wait(timeout=1.0)  # waiting for the lock
    finally:
        holder.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": _MIGRATION_LOCK_KEY})
        holder.close()
    assert finished.wait(timeout=30)
    thread.join()


def test_unknown_document_gives_404_with_a_message(client: TestClient):
    response = client.get(f"/documents/{UUID(int=0)}")
    assert response.status_code == 404 and only_message(response) == "Document not found."


def test_user_facing_errors_may_ask_to_retry_later():
    full = create_app()

    @full.get("/busy")
    def busy() -> None:
        raise UserFacingError("Busy.", status=429, retry_after=7)

    response = TestClient(full).get("/busy")
    assert response.status_code == 429 and response.headers["Retry-After"] == "7"
    assert response.json() == {"message": "Busy."}
