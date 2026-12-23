"""Saved chats, and the stream that answers a question in one."""

import base64
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from anyio.to_thread import current_default_thread_limiter
from fake_groq import FakeGroq, error
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from service_support import (
    Endless,
    Held,
    events_of,
    serving,
    wait_until,
    waiting_for_a_lock,
)
from sqlalchemy import delete, event, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.sql.selectable import ForUpdateArg
from test_thin_path import ask, stream, upload

from research_assistant.agent.events import (
    AgentResult,
    Event,
    ProgressEvent,
    ResultEvent,
    TokenEvent,
    WaitingEvent,
)
from research_assistant.agent.graph import Agent, AgentRequest
from research_assistant.agent.llm import ScriptedLLM
from research_assistant.api import asking, deps, messages
from research_assistant.api.asking import Places
from research_assistant.api.deps import AttemptFailed
from research_assistant.db.models import (
    Base,
    Chat,
    Citation,
    Message,
    MessageImage,
    MessageStatus,
    Summary,
    User,
)
from research_assistant.db.session import get_engine
from research_assistant.db.setup import DatabaseSetup
from research_assistant.documents.service import DocumentService
from research_assistant.errors import UserFacingError

PNG = b"\x89PNG\r\n\x1a\nnot really a picture"


def new_chat(client: TestClient, **body: str) -> str:
    response = client.post("/chats", json=body)
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def rows(db: Session, table: type[Base]) -> int:
    db.expire_all()
    return db.scalar(select(func.count()).select_from(table)) or 0


# ---- the chats of a person -------------------------------------------------------------------


def test_chats_are_listed_without_messages_the_one_with_the_newest_message_first(
    client: TestClient,
):
    first, second, third = (new_chat(client, title=name) for name in ("one", "two", "three"))
    ask(client, "Anything?", first)
    listed = client.get("/chats").json()
    assert [chat["id"] for chat in listed] == [first, third, second]
    assert set(listed[0]) == {"id", "title", "web_enabled", "created_at"}
    assert [chat["title"] for chat in listed] == ["one", "three", "two"]


def test_web_setting_is_kept_per_chat(
    make_app: Callable[..., FastAPI],
    sign_up: Callable[..., dict[str, str]],
    scripted_llm: ScriptedLLM,
):
    app = make_app(scripted_llm)
    app.dependency_overrides[deps.get_web_search] = lambda: object()  # there is one
    with TestClient(app, raise_server_exceptions=False) as client:
        client.headers.update(sign_up(client))
        on, off = new_chat(client), new_chat(client)
        changed = client.patch(f"/chats/{off}", json={"web_enabled": False})
        assert changed.status_code == 200
        assert (changed.json()["id"], changed.json()["web_enabled"]) == (off, False)
        assert client.get(f"/chats/{off}").json()["web_enabled"] is False
        assert client.get(f"/chats/{on}").json()["web_enabled"] is True
        for chat in (off, on):
            ask(client, "What is dropout?", chat)
        assert scripted_llm.offered == [[], ["web_search"]]
        assert client.patch(f"/chats/{off}", json={}).status_code == 422


def test_deleting_a_chat_removes_messages_citations_and_images(
    client: TestClient, db: Session, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    chat, other = new_chat(client), new_chat(client)
    for chat_id in (chat, other):
        ask(client, "What dropout rate was used?", chat_id)
    for message in db.scalars(select(Message).where(Message.role == "assistant")):
        db.add(MessageImage(message_id=message.id, png=PNG))
    db.commit()
    tables = (Chat, Message, Citation, MessageImage)
    assert [rows(db, table) for table in tables] == [2, 4, 2, 2]

    deleted = client.delete(f"/chats/{chat}")
    assert (deleted.status_code, deleted.content) == (204, b"")
    assert client.get(f"/chats/{chat}").status_code == 404
    assert [c["id"] for c in client.get("/chats").json()] == [other]
    assert [rows(db, table) for table in tables] == [1, 2, 1, 1]


def test_a_message_has_its_sources_with_their_ranks_and_its_images(
    client: TestClient, db: Session, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    chat = new_chat(client)
    reply = ask(client, "What dropout rate was used?", chat)
    [source] = reply["sources"]
    assert set(source["ranks"]) == {"meaning", "keyword", "fused", "reranked", "final"}
    assert source["ranks"]["final"] >= 1
    message = db.scalars(select(Message).where(Message.role == "assistant")).one()
    for png in (PNG, PNG + b"2"):
        db.add(MessageImage(message_id=message.id, png=png))
        db.commit()
    question, answer = client.get(f"/chats/{chat}").json()["messages"]
    assert [base64.b64decode(image) for image in answer["images"]] == [PNG, PNG + b"2"]
    assert answer["sources"] == reply["sources"] and answer["id"] == str(message.id)
    assert (question["role"], question["status"], question["text"]) == (
        "user", "done", "What dropout rate was used?",
    )  # fmt: skip
    assert question["sources"] == question["images"] == [] and question["label"] is None


@pytest.mark.parametrize("method", ["GET", "PATCH", "DELETE"])
def test_a_chat_that_is_not_there_is_not_found(client: TestClient, method: str):
    response = client.request(method, f"/chats/{UUID(int=0)}", json={"web_enabled": True})
    assert (response.status_code, response.json()) == (404, {"message": "Chat not found."})


@pytest.mark.parametrize(("method", "path"), [("PATCH", ""), ("DELETE", ""), ("POST", "/messages")])
def test_nobody_waits_for_the_lock_of_a_chat_that_is_not_theirs(
    client: TestClient,
    sign_up: Callable[..., dict[str, str]],
    in_thread: ThreadPoolExecutor,
    method: str,
    path: str,
):
    """How long a request takes would say that this chat exists, and is being used."""
    chat, other = new_chat(client), sign_up(client, "other@example.com")
    body = {"web_enabled": True, "question": "Hi?"}
    with Session(get_engine()) as owner:  # in the middle of a change
        owner.get_one(Chat, UUID(chat), with_for_update=ForUpdateArg(key_share=True))
        answer = in_thread.submit(
            client.request, method, f"/chats/{chat}{path}", json=body, headers=other
        )
        response = answer.result(10)
    assert (response.status_code, response.json()) == (404, {"message": "Chat not found."})


# ---- the stream ------------------------------------------------------------------------------


def saved(client: TestClient, chat_id: str) -> list[tuple[str, str, str]]:
    messages = client.get(f"/chats/{chat_id}").json()["messages"]
    return [(m["role"], m["status"], m["text"]) for m in messages]


def in_database(db: Session) -> list[str]:
    """How all messages stand, oldest first. Unlike ``saved``, this only looks: the API ends
    what nobody works on when it reads a chat."""
    db.rollback()  # see what others have committed
    return list(db.scalars(select(Message.status).order_by(Message.created_at, Message.id)))


def places(client: TestClient) -> Places:
    app: FastAPI = client.app  # type: ignore[assignment]
    found: Places = app.state.places
    return found


def test_answer_streams_then_matches_saved_message(
    client: TestClient, scripted_llm: ScriptedLLM, two_page_pdf_bytes: bytes
):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    scripted_llm.responses[:] = ["The rate was 0.1 [1]. It was the same in every layer [1]."]
    chat = new_chat(client)
    response = client.post(f"/chats/{chat}/messages", json={"question": "What dropout rate?"})
    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith("text/event-stream")
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Accel-Buffering"] == "no"

    events = events_of(response.text)
    assert events[:2] == [
        ("tool", {"name": "search_documents", "state": "started"}),
        ("tool", {"name": "search_documents", "state": "finished"}),
    ]
    assert {name for name, _ in events[2:-1]} == {"token"} and len(events) > 4
    name, result = events[-1]
    assert name == "result" and result["text"] == scripted_llm.responses[0]
    assert "".join(data["text"] for _, data in events[2:-1]) == result["text"]

    question, reply = client.get(f"/chats/{chat}").json()["messages"]
    assert (question["status"], question["text"]) == ("done", "What dropout rate?")
    assert (reply.pop("role"), reply.pop("status")) == ("assistant", "done")
    assert reply.pop("created_at") > question["created_at"]
    assert {"message_id": reply.pop("id"), **reply} == result


def test_the_other_events_and_the_images_of_a_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def run(self: Agent, *_: Any) -> Iterator[Event]:
        yield WaitingEvent(12)
        yield ProgressEvent(40, "Reading section 2")
        yield TokenEvent("a \u2028 b \u0085 c")  # httpx takes both for the end of a line
        yield ResultEvent(AgentResult("Here.", "general", [], [PNG, PNG + b"2"], {"total": 1}))

    monkeypatch.setattr(Agent, "run", run)
    chat = new_chat(client)
    response = client.post(f"/chats/{chat}/messages", json={"question": "Draw it"})
    *events, (_, result) = events_of(response.text)
    assert response.text.isascii()
    assert events == [
        ("waiting", {"seconds": 12}),
        ("progress", {"percent": 40, "note": "Reading section 2"}),
        ("token", {"text": "a \u2028 b \u0085 c"}),
    ]
    assert [base64.b64decode(image) for image in result["images"]] == [PNG, PNG + b"2"]
    assert client.get(f"/chats/{chat}").json()["messages"][1]["images"] == result["images"]


def test_a_comment_is_sent_while_the_agent_is_silent(
    client: TestClient,
    scripted_llm: ScriptedLLM,
    monkeypatch: pytest.MonkeyPatch,
    in_thread: ThreadPoolExecutor,
):
    monkeypatch.setattr(asking, "COMMENT_SECONDS", 0.05)
    held = Held("One ", "two.")
    scripted_llm.responses[:] = [held]

    def go_on() -> None:
        assert held.begun.wait(20)  # the silence begins here, however long the request took
        time.sleep(1.0)
        held.go_on.set()

    in_thread.submit(go_on)
    response = client.post(f"/chats/{new_chat(client)}/messages", json={"question": "Hi?"})
    blocks = response.text.removesuffix("\n\n").split("\n\n")
    comments = [block for block in blocks if block.startswith(":")]
    assert len(comments) >= 5 and all("\n" not in comment for comment in comments)
    first = next(n for n, block in enumerate(blocks) if "One" in block)
    assert blocks[first + 1].startswith(":")  # between the words
    assert events_of(response.text)[-1][1]["text"] == "One two."


def test_a_comment_comes_every_five_seconds():
    """The screen can be left within that time (see ``ui/app.py``)."""
    assert asking.COMMENT_SECONDS == 5


@pytest.fixture
def in_thread() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(12) as pool:
        yield pool


# ---- the title -------------------------------------------------------------------------------

LONG = "What dropout rate was used for the base model of the paper on birds?"


@pytest.mark.parametrize(
    ("question", "title"),
    [
        ("  What \n\n dropout\trate?  ", "What dropout rate?"),
        ("x" * 60, "x" * 60),
        ("x" * 61, "x" * 59 + "\u2026"),
        (LONG, "What dropout rate was used for the base model of the paper\u2026"),
        ("a" * 59 + " b", "a" * 59 + "\u2026"),
        ("a" * 58 + " bc", "a" * 58 + "\u2026"),
    ],
)
def test_chat_title_is_first_question_shortened(client: TestClient, question: str, title: str):
    chat = new_chat(client)
    assert client.get(f"/chats/{chat}").json()["title"] == "New chat"
    stream(client, chat, question)
    stream(client, chat, "And another question?")
    assert client.get(f"/chats/{chat}").json()["title"] == title and len(title) <= 60


def test_a_chat_that_has_a_name_keeps_it(client: TestClient):
    chat = new_chat(client, title="Birds")
    stream(client, chat)
    assert client.get(f"/chats/{chat}").json()["title"] == "Birds"


# ---- earlier messages ------------------------------------------------------------------------


def test_history_is_used_and_trimmed(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session, monkeypatch: pytest.MonkeyPatch
):
    chat = new_chat(client)
    scripted_llm.responses[:] = ["Blue.", RuntimeError("x"), "Yes."]
    stream(client, chat, "What colour is the sky?")
    stream(client, chat, "Why does this fail?")
    for status in ("pending", "interrupted", "failed"):
        db.add(Message(chat_id=UUID(chat), role="assistant", content="NOT THIS", status=status))
    db.commit()
    stream(client, chat, "Always?")
    prompt = str(scripted_llm.calls[-1][-1].content)
    assert "Person: What colour is the sky?\nYou: Blue.\nPerson: Why does this fail?\n" in prompt
    assert "NOT THIS" not in prompt and prompt.count("Always?") == 1

    asked: list[AgentRequest] = []
    real = Agent.run

    def run(self: Agent, request: AgentRequest, *others: Any) -> Iterator[Event]:
        asked.append(request)
        return real(self, request, *others)

    monkeypatch.setattr(Agent, "run", run)
    for number in range(messages.HISTORY_MESSAGES):
        db.add(Message(chat_id=UUID(chat), role="user", content=f"number {number}"))
        db.commit()
    stream(client, chat, "The last one?")
    texts = [message.text for message in asked[0].history]
    assert texts == [f"number {n}" for n in range(messages.HISTORY_MESSAGES)]


def test_two_questions_at_once_stay_beside_their_own_answers(
    client: TestClient, scripted_llm: ScriptedLLM, in_thread: ThreadPoolExecutor
):
    chat = new_chat(client)
    held = Held("First ", "answer.")
    scripted_llm.responses[:] = [held, "Second answer."]
    first = in_thread.submit(stream, client, chat, "First?")
    assert held.begun.wait(20)
    assert saved(client, chat) == [("user", "done", "First?"), ("assistant", "pending", "")]
    stream(client, chat, "Second?")
    held.go_on.set()
    assert first.result(20)[-1][1]["text"] == "First answer."
    assert saved(client, chat) == [
        ("user", "done", "First?"),
        ("assistant", "done", "First answer."),
        ("user", "done", "Second?"),
        ("assistant", "done", "Second answer."),
    ]


def test_a_question_waits_until_the_one_before_it_in_the_chat_is_saved(
    client: TestClient, in_thread: ThreadPoolExecutor
):
    chat = new_chat(client, title="Birds")  # so that no question gives it its title
    with Session(get_engine()) as other:  # in the middle of saving another question
        locked = other.get_one(Chat, UUID(chat), with_for_update=ForUpdateArg(key_share=True))
        reply_id = uuid4()
        messages.save_question(other, locked, "First?", reply_id)
        second = in_thread.submit(stream, client, chat, "Second?")
        wait_until(waiting_for_a_lock, "the second question waiting")
        assert saved(client, chat) == []  # who only reads the chat does not wait
        other.commit()
    assert second.result(20)[-1][0] == "result"
    messages.save_ending(reply_id, MessageStatus.INTERRUPTED, "")
    assert [(role, status) for role, status, _ in saved(client, chat)] == [
        ("user", "done"), ("assistant", "interrupted"), ("user", "done"), ("assistant", "done"),
    ]  # fmt: skip


# ---- errors ----------------------------------------------------------------------------------


def test_failure_mid_answer_sends_error_event_and_saves_failed(
    client: TestClient, scripted_llm: ScriptedLLM
):
    chat = new_chat(client)
    scripted_llm.responses[:] = [["One ", "two ", RuntimeError("secret internals")]]
    response = client.post(f"/chats/{chat}/messages", json={"question": "Hi?"})
    assert response.status_code == 200 and "secret internals" not in response.text
    *words, last = events_of(response.text)
    assert [name for name, _ in words] == ["token", "token"]
    message = "The language model could not answer. Wait a moment and ask again."
    assert last == ("error", {"message": message, "retry_after": None})
    assert saved(client, chat) == [("user", "done", "Hi?"), ("assistant", "failed", message)]
    assert places(client).taken == 0


def test_an_error_says_when_to_try_again(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    def run(self: Agent, *_: Any) -> Iterator[Event]:
        raise UserFacingError("Try again in 90 seconds.", status=429, retry_after=90)
        yield

    monkeypatch.setattr(Agent, "run", run)
    expected = [("error", {"message": "Try again in 90 seconds.", "retry_after": 90})]
    assert stream(client, new_chat(client)) == expected


def raise_it(error: Exception) -> Any:
    raise error


def refused(sqlstate: str | None = None) -> OperationalError:
    """The database is not there (or, with a state, a query failed)."""
    cause = Exception("password=hunter2")
    cause.sqlstate = sqlstate  # type: ignore[attr-defined]
    return OperationalError("connect", {}, cause)


@pytest.mark.parametrize(
    "error",
    [
        UserFacingError("Plain words.", status=503),
        ResponseHandlingException(ConnectionError("password=hunter2")),
        UnexpectedResponse(503, "Error", b"password=hunter2", httpx.Headers()),
        refused(),
        RuntimeError("password=hunter2"),
        AttemptFailed(ResponseHandlingException(ConnectionError("password=hunter2"))),
        AttemptFailed(UserFacingError("The model is missing.", status=503)),
    ],
    ids=lambda error: type(error).__name__,
)
def test_an_error_has_the_same_words_in_a_stream_as_in_an_ordinary_answer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, error: Exception
):
    def fail(*_: Any, **__: Any) -> Any:
        raise error

    chat = new_chat(client)
    with monkeypatch.context() as patch:
        patch.setattr(DocumentService, "list", fail)
        ordinary = client.get("/documents").json()["message"]
    monkeypatch.setattr(Agent, "run", fail)
    [(name, data)] = stream(client, chat)
    assert (name, data["message"]) == ("error", ordinary) and "hunter2" not in ordinary
    assert saved(client, chat)[1] == ("assistant", "failed", ordinary)


@pytest.mark.parametrize("what", ["chat", "account"])
def test_a_chat_that_is_deleted_meanwhile_ends_the_stream_and_saves_nothing(
    client: TestClient,
    scripted_llm: ScriptedLLM,
    db: Session,
    in_thread: ThreadPoolExecutor,
    caplog: pytest.LogCaptureFixture,
    what: str,
):
    chat, held = new_chat(client), Held("One ", "two.")
    scripted_llm.responses[:] = [held]
    answer = in_thread.submit(stream, client, chat)
    assert held.begun.wait(20)
    if what == "chat":
        assert client.delete(f"/chats/{chat}").status_code == 204
    else:
        db.execute(delete(User))
        db.commit()
    held.go_on.set()
    deleted = {"message": "This chat was deleted.", "retry_after": None}
    assert answer.result(20)[-1] == ("error", deleted)
    assert [rows(db, table) for table in (Chat, Message, Citation)] == [0, 0, 0]
    assert places(client).taken == 0
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_failure_in_a_deleted_chat_says_that_it_was_deleted(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    chat = new_chat(client)

    def run(self: Agent, *_: Any) -> Iterator[Event]:
        assert client.delete(f"/chats/{chat}").status_code == 204
        yield TokenEvent("One ")
        raise UserFacingError("Something else.")

    monkeypatch.setattr(Agent, "run", run)
    assert stream(client, chat)[-1][1]["message"] == "This chat was deleted."
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_database_that_comes_back_soon_costs_no_answer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Otherwise the answer would be lost, although it is ready."""
    monkeypatch.setattr(asking, "SAVE_AGAIN_AFTER", (0.0, 0.0))
    real, failures = messages.save_answer, [refused(), refused("57P01")]

    def save(*arguments: Any) -> Any:
        if failures:
            raise failures.pop()
        return real(*arguments)

    monkeypatch.setattr(messages, "save_answer", save)
    chat = new_chat(client)
    assert stream(client, chat)[-1][0] == "result"
    assert [status for _, status, _ in saved(client, chat)] == ["done", "done"]


def test_an_answer_that_cannot_be_saved_ends_as_failed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    tried: list[int] = []

    def save(*_: Any) -> Any:
        tried.append(1)
        raise refused("22P05")  # the query failed, and will fail again

    monkeypatch.setattr(messages, "save_answer", save)
    chat = new_chat(client)
    name, data = stream(client, chat)[-1]
    assert name == "error" and "database" in data["message"] and len(tried) == 1
    assert saved(client, chat)[1] == ("assistant", "failed", data["message"])


def test_a_database_that_stays_away_still_ends_the_stream_and_gives_the_place_back(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(asking, "SAVE_AGAIN_AFTER", (0.0, 0.0))

    def save(*_: Any) -> Any:
        raise refused()

    monkeypatch.setattr(messages, "save_answer", save)
    monkeypatch.setattr(messages, "save_ending", save)
    name, data = stream(client, new_chat(client))[-1]
    assert (name, data["message"]) == (
        "error", "The database is not reachable. Start Postgres and try again.",
    )  # fmt: skip
    assert places(client).taken == 0


def test_an_answer_that_was_saved_already_is_not_saved_twice(
    client: TestClient, db: Session, two_page_pdf_bytes: bytes, monkeypatch: pytest.MonkeyPatch
):
    """The connection can end after the database has saved it and before it has said so."""
    monkeypatch.setattr(asking, "SAVE_AGAIN_AFTER", (0.0,))
    upload(client, "paper.pdf", two_page_pdf_bytes)
    real, failures = messages.save_answer, [refused()]

    def save(*arguments: Any) -> Any:
        answer = real(*arguments)
        if failures:
            raise failures.pop()
        return answer

    monkeypatch.setattr(messages, "save_answer", save)
    chat = new_chat(client)
    name, result = stream(client, chat, "What dropout rate was used?")[-1]
    assert name == "result" and len(result["sources"]) == 1 == rows(db, Citation)


# ---- replies that nobody finishes ------------------------------------------------------------


def test_replies_of_an_earlier_process_are_interrupted_at_the_start_but_not_those_of_the_worker(
    client: TestClient,
    make_app: Callable[..., FastAPI],
    db: Session,
    two_page_pdf_bytes: bytes,
):
    document = upload(client, "paper.pdf", two_page_pdf_bytes)
    summary = Summary(document_id=UUID(document["id"]), model="m")
    db.add(summary)
    db.flush()
    chat = new_chat(client)
    for summary_id in (None, summary.id):
        db.add(
            Message(
                chat_id=UUID(chat), role="assistant", content="", status="pending",
                summary_id=summary_id,
            )
        )  # fmt: skip
        db.flush()
    db.commit()
    with TestClient(make_app(None)):  # the API starts again
        assert in_database(db) == ["interrupted", "pending"]


def test_the_worker_does_not_touch_the_replies_when_it_sets_up_the_database(
    client: TestClient, db: Session
):
    chat = new_chat(client)
    db.add(Message(chat_id=UUID(chat), role="assistant", content="", status="pending"))
    db.commit()
    DatabaseSetup().ensure()  # as ``jobs/worker.py`` does
    assert in_database(db) == ["pending"]


@pytest.mark.parametrize("then", ["the chat is read", "a question is asked"])
def test_a_reply_whose_end_could_not_be_saved_is_interrupted_when_its_chat_is_used(
    client: TestClient, db: Session, monkeypatch: pytest.MonkeyPatch, then: str
):
    monkeypatch.setattr(asking, "SAVE_AGAIN_AFTER", (0.0,))
    chat, other = new_chat(client), new_chat(client)
    with monkeypatch.context() as away:
        for name in ("save_answer", "save_ending"):
            away.setattr(messages, name, lambda *_: raise_it(refused()))
        assert stream(client, chat)[-1][0] == "error"
    assert in_database(db) == ["done", "pending"]
    saved(client, other)
    stream(client, other)  # another chat: that would mean a search through all messages
    assert in_database(db)[:2] == ["done", "pending"]
    if then == "the chat is read":
        assert saved(client, chat)[1] == ("assistant", "interrupted", "")
    else:
        assert stream(client, chat)[-1][0] == "result"
    assert in_database(db)[:2] == ["done", "interrupted"]


def test_a_reply_that_is_worked_on_stays_pending_from_the_moment_it_can_be_seen(
    client: TestClient, scripted_llm: ScriptedLLM, db: Session, in_thread: ThreadPoolExecutor
):
    chat, held = new_chat(client), Held("One ", "two.")
    scripted_llm.responses[:] = [held, "Another."]
    pending = [("user", "done", "What is dropout?"), ("assistant", "pending", "")]
    seen: list[Any] = []
    looking = threading.Lock()  # the reading ends with a commit too

    def look(session: Session) -> None:
        if not seen and looking.acquire(blocking=False):
            seen.extend(in_thread.submit(saved, client, chat).result(20))
            looking.release()

    try:
        event.listen(Session, "after_commit", look)  # the earliest moment for anybody else
        try:
            answer = in_thread.submit(stream, client, chat, "What is dropout?")
            assert held.begun.wait(20)
        finally:
            event.remove(Session, "after_commit", look)
        assert seen == pending
        assert saved(client, chat) == pending
        stream(client, chat, "And now?")  # saves a question in the same chat
        assert saved(client, chat)[:2] == pending
    finally:
        held.go_on.set()
    assert answer.result(20)[-1][0] == "result"
    assert [status for _, status, _ in saved(client, chat)] == ["done"] * 4


def left_behind(chat: str) -> None:
    """A pending reply that nobody works on."""
    with Session(get_engine()) as session:
        session.add(Message(chat_id=UUID(chat), role="assistant", content="", status="pending"))
        session.commit()


def test_an_end_that_is_saved_in_this_very_moment_is_kept(client: TestClient):
    chat = new_chat(client)
    left_behind(chat)

    class Ending:
        def __contains__(self, reply_id: Any) -> bool:
            messages.save_ending(reply_id, MessageStatus.FAILED, "Why.")
            return False  # and nobody works on it any more

    with Session(get_engine()) as session:
        messages.end_abandoned(session, UUID(chat), Ending())
        session.commit()
    assert saved(client, chat) == [("assistant", "failed", "Why.")]


def test_a_reply_is_ended_in_the_order_in_which_a_chat_is_deleted(
    client: TestClient, in_thread: ThreadPoolExecutor
):
    """The chat first, then its messages: otherwise each could wait for the other for ever."""
    chat = new_chat(client)
    left_behind(chat)
    with Session(get_engine()) as other:
        other.get_one(Chat, UUID(chat), with_for_update=True)
        reading = in_thread.submit(saved, client, chat)
        wait_until(waiting_for_a_lock, "the reading waiting for the chat")
        other.scalars(select(Message).with_for_update(nowait=True)).all()  # they are free
        other.commit()
    assert reading.result(20) == [("assistant", "interrupted", "")]


def test_the_replies_of_the_worker_are_left_alone(
    client: TestClient, db: Session, two_page_pdf_bytes: bytes
):
    document = upload(client, "paper.pdf", two_page_pdf_bytes)
    chat, summary = new_chat(client), Summary(document_id=UUID(document["id"]), model="m")
    db.add(summary)
    db.flush()
    db.add(
        Message(
            chat_id=UUID(chat), role="assistant", content="", status="pending",
            summary_id=summary.id,
        )
    )  # fmt: skip
    db.commit()
    assert saved(client, chat) == [("assistant", "pending", "")]
    stream(client, chat)
    assert in_database(db) == ["pending", "done", "done"]


def test_reading_a_chat_writes_nothing_and_waits_for_nobody(client: TestClient):
    """Only a reply that nobody works on is written, once."""
    chat = new_chat(client)
    stream(client, chat)
    written: list[str] = []

    def watch(*arguments: Any) -> None:
        statement = arguments[2]
        if not statement.startswith("SELECT") or " FOR " in statement:
            written.append(statement)

    event.listen(get_engine(), "before_cursor_execute", watch)
    try:
        assert len(saved(client, chat)) == 2 and written == []
        left_behind(chat)
        for _ in range(2):
            written.clear()
            assert saved(client, chat)[2] == ("assistant", "interrupted", "")
        assert written == []
    finally:
        event.remove(get_engine(), "before_cursor_execute", watch)


# ---- how many at once ------------------------------------------------------------------------


def test_a_fourth_question_at_once_is_refused_and_nothing_of_it_is_saved(
    client: TestClient,
    scripted_llm: ScriptedLLM,
    db: Session,
    in_thread: ThreadPoolExecutor,
    sign_up: Callable[..., dict[str, str]],
):
    chat, held = new_chat(client), [Held("One ", "two.") for _ in range(4)]
    scripted_llm.responses[:] = held
    running = []
    for one in held[:3]:
        running.append(in_thread.submit(stream, client, chat))
        assert one.begun.wait(20)
    before = saved(client, chat)
    refused = client.post(f"/chats/{chat}/messages", json={"question": "Me too?"})
    assert refused.status_code == 429 and int(refused.headers["Retry-After"]) > 0
    assert refused.json() == {"message": asking.TOO_MANY_OF_YOURS}
    assert saved(client, chat) == before

    other = sign_up(client, "other@example.com")  # is not held up by this person
    theirs = client.post("/chats", headers=other).json()["id"]
    held[3].go_on.set()
    asked = client.post(f"/chats/{theirs}/messages", json={"question": "Hi?"}, headers=other)
    assert asked.status_code == 200 and events_of(asked.text)[-1][0] == "result"

    for one, answer in zip(held, running, strict=False):
        one.go_on.set()
        answer.result(20)
    assert places(client).taken == 0
    assert stream(client, chat)[-1][0] == "result"


def test_twelve_questions_at_once_each_get_their_own_answer_or_a_clear_429(
    make_app: Callable[..., FastAPI],
    sign_up: Callable[..., dict[str, str]],
    in_thread: ThreadPoolExecutor,
):
    may_answer, writing = threading.Event(), threading.Semaphore(0)

    class Echo(ScriptedLLM):
        def _pieces(self, prompt: Any, tools: Any) -> Any:
            writing.release()
            assert may_answer.wait(60)
            question = str(prompt[-1].content).split("The question now:\n")[-1]
            yield AIMessageChunk(f"You asked: {question}")

    app = make_app(Echo(["x"]))
    with TestClient(app, raise_server_exceptions=False) as client:
        people = [sign_up(client, f"p{n}@example.com") for n in range(3)]
        chats = [client.post("/chats", headers=person).json()["id"] for person in people]

        def ask_it(number: int) -> httpx.Response:
            who = number % 3
            body = {"question": f"number {number} of person {who}"}
            address = f"/chats/{chats[who]}/messages"
            response: Any = client.post(address, json=body, headers=people[who])
            return response

        answers = [in_thread.submit(ask_it, number) for number in range(12)]
        for _ in range(asking.MAX_AT_ONCE):
            assert writing.acquire(timeout=20)
        wait_until(lambda: sum(a.done() for a in answers) == 4, "four refusals")
        assert app.state.places.taken == 8
        may_answer.set()
        refused = 0
        for number, answer in enumerate(answers):
            response = answer.result(60)
            if response.status_code == 429:
                refused += 1
                words = (asking.TOO_MANY_OF_YOURS, asking.TOO_MANY)
                assert response.json()["message"] in words and "Retry-After" in response.headers
            else:
                expected = f"You asked: number {number} of person {number % 3}"
                assert events_of(response.text)[-1][1]["text"] == expected
        assert refused == 4 and app.state.places.taken == 0
        for who, person in enumerate(people):
            texts = [
                m["text"]
                for m in client.get(f"/chats/{chats[who]}", headers=person).json()["messages"]
            ]
            assert len(texts) % 2 == 0 and 2 <= len(texts) <= 6
            for question, reply in zip(texts[::2], texts[1::2], strict=True):
                assert reply == f"You asked: {question}" and f"person {who}" in question


def test_the_limits():
    assert (asking.MAX_AT_ONCE, asking.MAX_FOR_ONE_PERSON) == (8, 3)


def test_a_question_that_cannot_be_saved_gives_its_place_back(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def fail(*_: Any) -> None:
        raise RuntimeError("password=hunter2")

    chat = new_chat(client)
    monkeypatch.setattr(messages, "save_question", fail)
    response = client.post(f"/chats/{chat}/messages", json={"question": "Hi?"})
    assert response.status_code == 500 and "hunter2" not in response.text
    assert places(client).taken == 0 and saved(client, chat) == []


def test_a_question_for_which_there_is_no_thread_ends_as_failed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    class NoThread(threading.Thread):
        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    chat = new_chat(client)
    with monkeypatch.context() as patch:
        patch.setattr(asking, "threading", SimpleNamespace(Thread=NoThread, Event=threading.Event))
        [(name, data)] = stream(client, chat)
    assert name == "error" and data["message"].startswith("Something went wrong")
    assert saved(client, chat)[1] == ("assistant", "failed", data["message"])
    assert places(client).taken == 0


# ---- over a real connection ------------------------------------------------------------------


class Reader:
    """A person who reads an answer as it comes, and can leave at any time."""

    def __init__(self, address: str, sign_up: Callable[..., dict[str, str]]) -> None:
        self.http = httpx.Client(base_url=address, timeout=20)
        self.http.headers.update(sign_up(self.http))
        self.chat = self.http.post("/chats").json()["id"]

    def ask(self) -> AbstractContextManager[httpx.Response]:
        body = {"question": "What dropout rate was used?"}
        return self.http.stream("POST", f"/chats/{self.chat}/messages", json=body)

    def reply(self) -> dict[str, Any]:
        found: dict[str, Any] = self.http.get(f"/chats/{self.chat}").json()["messages"][-1]
        return found


@pytest.fixture
def reader(client: TestClient, sign_up: Callable[..., dict[str, str]]) -> Iterator[Reader]:
    with serving(client.app) as address:  # type: ignore[arg-type]
        someone = Reader(address, sign_up)
        yield someone
        someone.http.close()


def threads_of_answers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("answer-")]


def test_closing_the_stream_marks_message_interrupted(
    client: TestClient, scripted_llm: ScriptedLLM, reader: Reader
):
    upload(client, "notes.txt", b"The dropout rate used for training was 0.1.")
    endless = Endless("It was 0.1 [1], and ")
    scripted_llm.responses[:] = [endless]
    with reader.ask() as response:
        assert response.headers["Cache-Control"] == "no-store"
        lines = response.iter_lines()
        while "0.1 [1]" not in next(lines):  # it comes while the model still writes
            pass
        assert reader.reply()["status"] == "pending"
        [working] = threads_of_answers()
        assert working.daemon and places(client).taken == 1
    wait_until(lambda: reader.reply()["status"] != "pending", "the end of the reply")
    reply = reader.reply()
    assert reply["status"] == "interrupted" and reply["sources"] == [] and reply["label"] is None
    # The number has no source any more.
    assert re.fullmatch(r"It was 0\.1, and( more)*\s?", reply["text"])
    assert endless.closed.wait(5)  # a model is not left writing for nobody
    wait_until(lambda: not threads_of_answers(), "the end of the thread")
    assert places(client).taken == 0


def test_closing_the_stream_ends_a_wait_for_the_model(
    client: TestClient, reader: Reader, monkeypatch: pytest.MonkeyPatch
):
    groq = FakeGroq()
    groq.replies = [(429, {"retry-after": "29"}, error("Rate limit reached"))]
    app: FastAPI = client.app  # type: ignore[assignment]
    app.dependency_overrides[deps.get_llm] = groq.model
    try:
        with reader.ask() as response:
            assert next(response.iter_lines()) == "event: waiting"
        started = time.monotonic()
        wait_until(lambda: reader.reply()["status"] == "interrupted", "the end of the reply")
        assert time.monotonic() - started < 10 and reader.reply()["text"] == ""
        assert places(client).taken == 0 and len(groq.requests) == 1
    finally:
        groq.stop()


def test_closing_the_stream_before_the_first_word_is_noticed(
    client: TestClient, scripted_llm: ScriptedLLM, reader: Reader
):
    """While the model is silent no event is sent, so only the closed connection itself tells."""
    upload(client, "notes.txt", b"The dropout rate used for training was 0.1.")
    # The words are held back until they cite a source, and these never do.
    scripted_llm.responses[:] = [Endless("It was ")]
    with reader.ask() as response:
        assert next(response.iter_lines()) == "event: tool"
    wait_until(lambda: reader.reply()["status"] == "interrupted", "the end of the reply")
    assert reader.reply()["text"] == ""


def test_an_answer_that_is_ready_when_the_person_leaves_is_saved(
    client: TestClient, reader: Reader, monkeypatch: pytest.MonkeyPatch
):
    left = threading.Event()

    def run(self: Agent, _: AgentRequest, stopped: threading.Event) -> Iterator[Event]:
        yield TokenEvent("Draft")
        assert stopped.wait(20)
        left.set()
        yield ResultEvent(AgentResult("The whole answer.", "general", [], [], {}))

    monkeypatch.setattr(Agent, "run", run)
    with reader.ask() as response:
        assert next(response.iter_lines()) == "event: token"
    assert left.wait(20)
    wait_until(lambda: reader.reply()["status"] != "pending", "the end of the reply")
    assert (reader.reply()["status"], reader.reply()["text"]) == ("done", "The whole answer.")


def test_an_open_stream_keeps_no_thread_from_the_other_requests(
    client: TestClient, scripted_llm: ScriptedLLM, reader: Reader
):
    app: FastAPI = client.app  # type: ignore[assignment]

    async def only_one_thread() -> None:
        current_default_thread_limiter().total_tokens = 1

    app.add_api_route("/only-one-thread", only_one_thread)
    assert reader.http.get("/only-one-thread").status_code == 200
    held = Held("One ", "two.")
    scripted_llm.responses[:] = [held]
    with reader.ask() as response:
        assert held.begun.wait(20)
        assert reader.http.get("/documents").status_code == 200
        held.go_on.set()
        assert events_of(response.read().decode())[-1][1]["text"] == "One two."
