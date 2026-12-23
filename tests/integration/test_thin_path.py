"""Upload a file and ask about it through the API: the real database, index and embedder."""

from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from reading_support import FIXTURES
from service_support import drain_jobs, events_of
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from research_assistant.agent.llm import ScriptedLLM
from research_assistant.agent.prompts import NOT_FOUND
from research_assistant.config import get_settings
from research_assistant.db.models import Chunk, Document, Message


def upload(
    client: TestClient, filename: str, data: bytes, expect: int = 202, *, work: bool = True
) -> dict[str, Any]:
    """Add a file. The worker then runs inside the test until no job is due (``work=False``
    leaves the file queued), and the document is read again, so the caller sees its end state."""
    response = client.post("/documents", files={"file": (filename, data)})
    assert response.status_code == expect, response.text
    body: dict[str, Any] = response.json()
    if expect == 202 and work:
        drain_jobs(client.app)  # type: ignore[arg-type]
        body = client.get(f"/documents/{body['id']}").json()
    return body


def stream(
    client: TestClient, chat_id: str, question: str = "Hi?", **extra: Any
) -> list[tuple[str, dict[str, Any]]]:
    """Ask, and give the events of the answer when all are there."""
    response = client.post(f"/chats/{chat_id}/messages", json={"question": question, **extra})
    assert response.status_code == 200, response.text
    return events_of(response.text)


def ask(
    client: TestClient, question: str, chat_id: str | None = None, **extra: Any
) -> dict[str, Any]:
    """Ask, in a new chat if none is given, and give the whole answer."""
    chat_id = chat_id or client.post("/chats").json()["id"]
    name, data = stream(client, chat_id, question, **extra)[-1]
    assert name == "result", data
    return data


def ask_in_vain(client: TestClient, question: str, chat_id: str | None = None) -> str:
    """Ask, and give the message of the error that ends the answer."""
    chat_id = chat_id or client.post("/chats").json()["id"]
    name, data = stream(client, chat_id, question)[-1]
    assert name == "error", data
    return str(data["message"])


def test_upload_then_ask_returns_cited_answer(
    client: TestClient, scripted_llm: ScriptedLLM, two_page_pdf_bytes: bytes
):
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    assert doc["status"] == "ready" and doc["page_count"] == 2 and doc["progress"] == 100
    body = ask(client, "What dropout rate was used?")
    assert body["text"] == "The dropout rate was 0.1 [1]."
    assert body["label"] == "documents"
    assert body["sources"][0] | {"document_id": doc["id"], "page_start": 2} == body["sources"][0]
    assert "dropout rate of 0.1" in body["sources"][0]["excerpt"]
    assert body["sources"][0]["filename"] == "paper.pdf"
    assert set(body["timings_ms"]) >= {"embed", "search", "load", "rerank", "model", "total"}


def test_the_answer_and_its_citations_are_saved_with_the_chat(
    client: TestClient, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    chat_id = client.post("/chats", json={"title": "Birds"}).json()["id"]
    answer = ask(client, "What dropout rate was used?", chat_id)
    chat = client.get(f"/chats/{chat_id}").json()
    assert chat["title"] == "Birds"
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["messages"][0]["text"] == "What dropout rate was used?"
    reply = chat["messages"][1]
    assert answer == {"message_id": reply["id"]} | {
        key: reply[key] for key in answer if key in reply
    }


def test_only_the_sources_the_answer_uses_are_cited(
    client: TestClient, scripted_llm: ScriptedLLM, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    scripted_llm.responses[:] = ["Dropout was 0.1 [1], as another source says [99]."]
    body = ask(client, "What dropout rate was used?")
    assert body["text"] == "Dropout was 0.1 [1], as another source says."
    assert [c["marker"] for c in body["sources"]] == [1]


def test_stored_path_ignores_user_filename(
    client: TestClient, files_dir: Path, two_page_pdf_bytes: bytes
):
    doc = upload(client, "../../evil.pdf", two_page_pdf_bytes)
    stored = list(files_dir.rglob("*"))
    assert [p.name for p in stored if p.is_file()] == [doc["id"]]
    assert all(p.resolve().is_relative_to(files_dir) for p in stored)
    assert doc["filename"] == "evil.pdf"


def test_same_upload_returns_existing_document(
    client: TestClient, db: Session, two_page_pdf_bytes: bytes
):
    first = upload(client, "paper.pdf", two_page_pdf_bytes)
    second = upload(client, "renamed.pdf", two_page_pdf_bytes)
    assert second["id"] == first["id"] and second["filename"] == "paper.pdf"
    assert db.scalar(select(func.count()).select_from(Document)) == 1
    assert len(client.get("/documents").json()) == 1


def test_same_name_different_content_gets_a_distinct_name(client: TestClient):
    names = [
        upload(client, "report.txt", b"one")["filename"],
        upload(client, "report.txt", b"two")["filename"],
    ]
    assert names == ["report.txt", "report (2).txt"]


def test_limits_have_clear_messages(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAX_FILE_MB", "1")  # the default is 50; a smaller file keeps this quick
    monkeypatch.setenv("MAX_DOCUMENTS", "2")
    get_settings.cache_clear()
    too_big = client.post("/documents", files={"file": ("big.txt", b"x" * (1024 * 1024 + 1))})
    assert too_big.status_code == 413
    assert too_big.json() == {"message": "This file is larger than the 1 MB limit."}
    upload(client, "a.txt", b"first")
    upload(client, "b.txt", b"second")
    third = client.post("/documents", files={"file": ("c.txt", b"third")})
    assert third.status_code == 409
    assert third.json() == {
        "message": "You have reached the limit of 2 documents. Delete one before adding another."
    }
    assert upload(client, "again.txt", b"first")["filename"] == "a.txt"  # not a new document


def test_the_default_size_limit_is_fifty_megabytes():
    assert get_settings().max_file_mb == 50 and get_settings().max_documents == 200


def test_no_model_configured_explains_what_to_do(
    client_without_llm: TestClient, two_page_pdf_bytes: bytes
):
    upload(client_without_llm, "paper.pdf", two_page_pdf_bytes)  # uploads work without a model
    message = ask_in_vain(client_without_llm, "What dropout rate was used?")
    assert "GROQ_API_KEY" in message and "Ollama" in message and "qwen3:8b" in message


def test_health_ready_reports_each_dependency(client: TestClient, client_without_llm: TestClient):
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json() == {
        "ready": True,
        "checks": {
            "postgres": {"ok": True, "detail": None},
            "qdrant": {"ok": True, "detail": None},
            "model": {"ok": True, "detail": None},
        },
    }
    no_model = client_without_llm.get("/health/ready")
    assert no_model.status_code == 200  # uploads still work, so the service is ready
    assert no_model.json()["ready"] is True
    assert no_model.json()["checks"]["model"]["ok"] is False
    assert "GROQ_API_KEY" in no_model.json()["checks"]["model"]["detail"]


def test_without_documents_the_model_answers_and_searches_nothing(
    client: TestClient, scripted_llm: ScriptedLLM
):
    scripted_llm.responses[:] = ["Upload a document first."]
    body = ask(client, "Anything about birds?")
    assert body["text"] == "Upload a document first."
    assert body["sources"] == [] and body["label"] == "general"
    assert scripted_llm.offered == [[]]


def test_the_sentence_for_not_found_is_labelled_so(
    client: TestClient, scripted_llm: ScriptedLLM, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    scripted_llm.responses[:] = ["Your documents don't cover this question"]
    body = ask(client, "What colour were the birds?")
    assert body["text"] == NOT_FOUND == "Your documents don't cover this question."
    assert body["label"] == "not_found" and body["sources"] == []


def test_documents_that_are_not_ready_are_not_searched(
    client: TestClient,
    scripted_llm: ScriptedLLM,
    db: Session,
    two_page_pdf_bytes: bytes,
):
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    document = db.get(Document, UUID(doc["id"]))
    assert document is not None
    document.status = "failed"
    db.commit()
    assert ask(client, "What dropout rate was used?")["sources"] == []
    assert scripted_llm.offered == [[]]  # there is nothing to search


def test_the_model_reads_the_documents_own_numbers_changed_but_the_excerpt_keeps_them(
    client: TestClient, scripted_llm: ScriptedLLM
):
    text = "Dropout regularisation (Srivastava et al. [2]) used a rate of 0.1 in our model."
    upload(client, "refs.txt", text.encode())
    body = ask(client, "What dropout rate was used?")
    prompt = str(scripted_llm.calls[1][-1].content)
    assert "(Srivastava et al. (ref. 2))" in prompt and "[2]" not in prompt
    assert body["sources"][0]["excerpt"] == text


def test_a_text_file_that_mentions_the_pdf_header_is_stored_as_text(client: TestClient):
    doc = upload(client, "pdf-notes.txt", b"Every PDF starts with %PDF- and a version number.")
    assert doc["status"] == "ready" and doc["media_type"] == "text/plain"
    assert doc["page_count"] is None


@pytest.mark.real_reading
def test_a_word_file_is_accepted_and_read_with_docling(client: TestClient):
    doc = upload(client, "report.docx", (FIXTURES / "tables.docx").read_bytes())
    assert doc["status"] == "ready" and doc["progress"] == 100 and doc["error"] is None
    assert doc["page_count"] is None and doc["note"] is None
    assert doc["media_type"].endswith("wordprocessingml.document")


def test_a_word_file_that_cannot_be_read_fails_with_a_plain_message(client: TestClient):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "word/document.xml", "<w/>"
        )  # a zip with the right name, and nothing in it
    doc = upload(client, "a.docx", buffer.getvalue())
    assert doc["status"] == "failed"
    assert doc["error"] == "This file is damaged and can't be opened."


def test_a_pdf_that_docling_could_not_read_is_ready_with_a_note(
    client: TestClient, two_page_pdf_bytes: bytes
):
    doc = upload(client, "paper.pdf", two_page_pdf_bytes)  # here the plain reader takes over
    assert doc["status"] == "ready" and doc["note"] == "Tables may be incomplete."


def test_a_zip_that_is_not_a_word_file_is_refused(client: TestClient):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("notes.txt", "hello")
    response = client.post("/documents", files={"file": ("a.docx", buffer.getvalue())})
    assert response.status_code == 400
    assert "not supported" in response.json()["message"]


def test_chunks_use_the_ids_the_index_returns(
    client: TestClient, db: Session, two_page_pdf_bytes: bytes
):
    from research_assistant.search.index import chunk_id

    doc = upload(client, "paper.pdf", two_page_pdf_bytes)
    rows = db.scalars(select(Chunk).order_by(Chunk.ordinal)).all()
    assert len(rows) >= 2
    assert [row.id for row in rows] == [
        chunk_id(UUID(doc["id"]), "structural-v1", row.ordinal) for row in rows
    ]
    assert {row.chunker for row in rows} == {"structural-v1"}


def test_a_question_whose_answer_fails_is_kept_with_the_reason(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    scripted_llm.responses[:] = [RuntimeError("secret internals")]
    message = ask_in_vain(client, "Dropout?")
    assert "secret internals" not in message
    saved = db.scalars(select(Message).order_by(Message.created_at)).all()
    assert [(m.status, m.content) for m in saved] == [("done", "Dropout?"), ("failed", message)]
