"""Saved chats, and the stream that answers a question in one."""

import base64
from collections.abc import Callable
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from test_thin_path import ask, upload

from research_assistant.agent.llm import ScriptedLLM
from research_assistant.api import deps
from research_assistant.db.models import Base, Chat, Citation, Message, MessageImage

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
