"""Summaries through the API: the stream, a page that is closed, a document that is deleted."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from service_support import drain_jobs, serving, stream, upload, wait_until
from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from summary_support import LOOKED, at_work, says, summarize_call

from research_assistant.agent.llm import ScriptedLLM
from research_assistant.db.models import Chat, Document, Job, Message, Summary
from research_assistant.errors import UserFacingError
from research_assistant.summaries.replies import DOCUMENT_DELETED
from research_assistant.summaries.service import end_in_failure


@contextmanager
def working_for(client: TestClient) -> Iterator[None]:
    app: FastAPI = client.app  # type: ignore[assignment]
    with at_work(lambda stop: drain_jobs(app)):
        yield


def test_a_summary_comes_through_the_stream_and_is_saved(
    client: TestClient, scripted_llm: ScriptedLLM
):
    document = upload(client, "notes.txt", b"Sparrows were counted.")
    chat = client.post("/chats").json()["id"]
    says(scripted_llm, summarize_call("notes"), "Sparrows were counted [1].")
    with working_for(client):
        events = stream(client, chat, "Summarize my notes.")
    assert ("progress", {"percent": 0, "note": "Waiting for the worker"}) in events
    name, result = events[-1]
    assert name == "result" and result["text"] == "Sparrows were counted [1]."
    [source] = result["sources"]
    assert (source["document_id"], source["filename"]) == (document["id"], "notes.txt")
    assert source["ranks"] is None and "Sparrows" in source["excerpt"]
    reply = client.get(f"/chats/{chat}").json()["messages"][-1]
    assert reply["status"] == "done" and reply["sources"] == result["sources"]
    assert result == {"message_id": reply["id"], **{k: reply[k] for k in result if k in reply}}
    # The second time the summary is there before the reply is linked.
    says(scripted_llm, summarize_call("notes"))
    again = stream(client, chat, "Once more.")
    assert {n for n, _ in again} == {"tool", "result"} and again[-1][1]["sources"] == [source]


def test_a_summary_that_fails_ends_the_stream_with_the_reason(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session
):
    upload(client, "notes.txt", b"Sparrows were counted.")
    chat = client.post("/chats").json()["id"]
    failure = UserFacingError("No more today.", status=429)
    says(scripted_llm, summarize_call("notes"), failure)
    with working_for(client):
        events = stream(client, chat, "Summarize my notes.")
    assert events[-1] == ("error", {"message": "No more today.", "retry_after": None})
    reply = client.get(f"/chats/{chat}").json()["messages"][-1]
    assert (reply["status"], reply["text"]) == ("failed", "No more today.")
    assert db.scalar(select(Summary.error)) == "No more today."  # it was the worker that failed


@contextmanager
def waited_for(client: TestClient, scripted_llm: ScriptedLLM) -> Iterator[list[Any]]:
    """The question for a summary waits, and no worker runs. When the block ends, the test waits
    for the last event of the stream, which is then in the list."""
    upload(client, "notes.txt", b"Sparrows were counted.")
    chat = client.post("/chats").json()["id"]
    says(scripted_llm, summarize_call("notes"))
    LOOKED.clear()
    last: list[Any] = []
    with ThreadPoolExecutor(1) as pool:
        asked = pool.submit(stream, client, chat, "Summarize my notes.")
        assert LOOKED.wait(60)
        yield last
        last.append(asked.result(60)[-1])


def test_a_reply_that_has_failed_is_not_filled_in_later(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session
):
    """The worker has given up, and the summary is asked for again in the same moment."""
    with waited_for(client, scripted_llm) as last:
        summary = db.scalars(select(Summary)).one()
        assert end_in_failure(db, summary.id, "No more today.")
        summary.status = "queued"
        db.commit()
        summary.status, summary.text, summary.citations = "ready", "Late.", []
        db.commit()
    assert last == [("error", {"message": "No more today.", "retry_after": None})]
    reply = db.scalars(select(Message).where(Message.role == "assistant")).one()
    db.refresh(reply)
    assert (reply.status, reply.content) == ("failed", "No more today.")


def test_a_reply_that_is_finished_is_the_answer_whatever_comes_next(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session
):
    """The document is deleted right after its summary was made."""
    with waited_for(client, scripted_llm) as last:
        reply = db.scalars(select(Message).where(Message.role == "assistant")).one()
        reply.status, reply.content, reply.label = "done", "Sparrows.", "documents"
        db.execute(delete(Document))
        db.commit()
    [(name, result)] = last
    assert name == "result" and (result["text"], result["label"]) == ("Sparrows.", "documents")


def test_nobody_waits_for_a_reply_whose_chat_is_deleted(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session
):
    with waited_for(client, scripted_llm) as last:
        assert client.delete(f"/chats/{db.scalar(select(Chat.id))}").status_code == 204
    assert last == [("error", {"message": "This chat was deleted.", "retry_after": None})]
    app: FastAPI = client.app  # type: ignore[assignment]
    assert app.state.places.taken == 0
    assert db.scalar(select(Summary.status)) == "queued"  # it is made all the same


@pytest.fixture
def leaver(
    client: TestClient, sign_up: Callable[..., dict[str, str]]
) -> Iterator[Callable[[str], str]]:
    """``leaver(question)`` asks over a real connection, leaves when the first progress comes,
    waits until the API has noticed, and gives the chat's ID."""
    app: FastAPI = client.app  # type: ignore[assignment]
    with serving(app) as address, httpx.Client(base_url=address, timeout=20) as http:
        http.headers.update(sign_up(http))

        def ask_and_leave(question: str) -> str:
            chat = str(http.post("/chats").json()["id"])
            body = {"question": question}
            with http.stream("POST", f"/chats/{chat}/messages", json=body) as response:
                seen = []
                for line in response.iter_lines():
                    seen.append(line)
                    if line == "event: progress":
                        break
            assert seen[-1] == "event: progress", seen
            wait_until(lambda: app.state.places.taken == 0, "the end of the stream")
            return chat

        yield ask_and_leave


def test_closing_the_page_still_delivers_the_summary(
    client: TestClient, scripted_llm: ScriptedLLM, leaver: Callable[[str], str]
):
    upload(client, "notes.txt", b"Sparrows were counted.")
    says(scripted_llm, summarize_call("notes"), "Sparrows were counted [1].")
    chat = leaver("Summarize my notes.")

    def reply() -> dict[str, Any]:
        found: dict[str, Any] = client.get(f"/chats/{chat}").json()["messages"][-1]
        return found

    # Whoever reads the chat, or asks the next question in it, does not end this reply.
    assert reply()["status"] == "pending"
    scripted_llm.responses.insert(1, "Hello.")
    stream(client, chat, "Hi?")
    assert client.get(f"/chats/{chat}").json()["messages"][1]["status"] == "pending"
    drain_jobs(client.app)  # type: ignore[arg-type]
    first = client.get(f"/chats/{chat}").json()["messages"][1]
    assert (first["status"], first["text"]) == ("done", "Sparrows were counted [1].")
    assert first["label"] == "documents" and len(first["sources"]) == 1


def test_leaving_a_comparison_interrupts_it_and_keeps_the_summaries(
    client: TestClient, scripted_llm: ScriptedLLM, leaver: Callable[[str], str], db: Session
):
    upload(client, "birds.txt", b"Sparrows were counted.")
    upload(client, "boats.txt", b"Boats were counted.")
    compare = summarize_call("birds", "boats")
    says(scripted_llm, compare, "One [1].", "Two [1].", compare, "Both count [1][2].")
    chat = leaver("Compare birds and boats.")
    assert client.get(f"/chats/{chat}").json()["messages"][-1]["status"] == "interrupted"
    drain_jobs(client.app)  # type: ignore[arg-type]
    assert set(db.scalars(select(Summary.status))) == {"ready"}
    events = stream(client, chat, "Compare birds and boats.")
    assert not any(name == "progress" for name, _ in events)
    assert events[-1][1]["text"] == "Both count [1][2]."


def test_deleting_the_document_deletes_its_summary(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session, leaver: Callable[[str], str]
):
    document = upload(client, "notes.txt", b"Sparrows were counted.")
    says(scripted_llm, summarize_call("notes"), "Sparrows were counted [1].")
    done = client.post("/chats").json()["id"]
    with working_for(client):
        stream(client, done, "Summarize my notes.")
    other = upload(client, "more.txt", b"Finches were counted.")
    says(scripted_llm, summarize_call("more"))
    waits = leaver("Summarize more.")
    for one in (document, other):
        assert client.delete(f"/documents/{one['id']}").status_code in (202, 204)
    drain_jobs(client.app)  # type: ignore[arg-type]
    assert db.scalars(select(Summary)).all() == []
    finished = client.get(f"/chats/{done}").json()["messages"][-1]
    assert finished["status"] == "done" and finished["sources"][0]["excerpt"] is None
    waited = client.get(f"/chats/{waits}").json()["messages"][-1]
    assert (waited["status"], waited["text"]) == ("failed", DOCUMENT_DELETED)
    kept = [str(job.payload) + str(job.error) for job in db.scalars(select(Job))]
    assert "Sparrows" not in "".join(kept) and "notes" not in "".join(kept)
