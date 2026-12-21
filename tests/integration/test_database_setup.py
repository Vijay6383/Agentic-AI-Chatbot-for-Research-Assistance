"""The database is set up at start if it can be reached, otherwise on first use."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from research_assistant.api import database as database_module
from research_assistant.db import migrate as migrate_module
from research_assistant.db import session as session_module
from research_assistant.db.models import Document, User


class Switch:
    """The real engine, which can be switched off so that connecting fails."""

    def __init__(self) -> None:
        self.down = True
        self.real = session_module.get_engine

    def __call__(self) -> Any:
        if self.down:
            raise OperationalError("connect", {}, Exception("connection refused"))
        return self.real()


@pytest.fixture
def switch(monkeypatch: pytest.MonkeyPatch, db: Session) -> Switch:
    switch = Switch()
    monkeypatch.setattr(session_module, "get_engine", switch)
    monkeypatch.setattr(migrate_module, "get_engine", switch)
    monkeypatch.setattr(database_module, "get_engine", switch)
    return switch


def add_processing(db: Session, user: User, name: str) -> Document:
    document = Document(
        user_id=user.id, filename=name, content_hash=name, media_type="text/plain",
        size_bytes=1, status="processing",
    )  # fmt: skip
    db.add(document)
    db.commit()
    return document


def test_a_database_that_is_down_at_start_is_set_up_when_it_is_back(
    make_app: Callable[..., FastAPI],
    switch: Switch,
    db: Session,
    make_user: Callable[..., User],
    scripted_llm: Any,
    caplog: pytest.LogCaptureFixture,
):
    user = make_user()
    first = add_processing(db, user, "first.txt")
    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as client:
        down = client.get("/documents")
        assert down.status_code == 503 and "database" in down.json()["message"].lower()
        assert list(down.json()) == ["message"]
        health = client.get("/health/ready")
        assert health.status_code == 503 and health.json()["checks"]["postgres"]["ok"] is False

        switch.down = False  # Postgres is back; no restart
        assert client.get("/documents").status_code == 200
        db.refresh(first)
        assert first.status == "failed"

        second = add_processing(db, user, "second.txt")  # processing now, by this process
        assert client.get("/documents").status_code == 200
        db.refresh(second)
        assert second.status == "processing"  # the setup ran once, not again


def test_a_migration_that_really_fails_stops_the_start_with_the_real_error(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    scripted_llm: Any,
    caplog: pytest.LogCaptureFixture,
):
    def broken() -> None:
        raise RuntimeError("migration 0002 failed: column x already exists")

    monkeypatch.setattr(database_module, "upgrade_database_locked", broken)
    caplog.set_level(logging.WARNING)
    with pytest.raises(RuntimeError, match="migration 0002"):
        with TestClient(make_app(scripted_llm)):
            pass
    assert "migration 0002 failed: column x already exists" in caplog.text


def test_two_first_requests_at_once_set_the_database_up_once(
    make_app: Callable[..., FastAPI],
    switch: Switch,
    monkeypatch: pytest.MonkeyPatch,
    scripted_llm: Any,
):
    runs: list[int] = []
    real = database_module.upgrade_database_locked

    def slow() -> None:
        runs.append(1)
        time.sleep(0.5)
        real()

    monkeypatch.setattr(database_module, "upgrade_database_locked", slow)
    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as client:
        switch.down = False
        runs.clear()  # the failed try at start does not count
        codes: list[int] = []
        threads = [
            threading.Thread(target=lambda: codes.append(client.get("/documents").status_code))
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
    assert codes == [200, 200] and len(runs) == 1
