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
    sign_up: Callable[..., dict[str, str]],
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
        headers = sign_up(client)  # the first thing that works sets the database up
        assert client.get("/documents", headers=headers).status_code == 200
        db.refresh(first)
        # The API does not touch documents at start: another API (or the worker) may be
        # processing them. A job whose worker died is recovered by the job queue.
        assert first.status == "processing"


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
    # 401: the setup worked, and these requests carry no sign-in.
    assert codes == [401, 401] and len(runs) == 1


# ---- why the database refuses, and requests that share one attempt ---------------------------

UNUSABLE_MESSAGE = (
    "The database can't be used right now. Check that Postgres is running and that "
    "DATABASE_URL in .env is right, then try again."
)


def url_with(**changes: str) -> str:
    from sqlalchemy.engine import make_url

    from research_assistant.config import get_settings

    url = make_url(get_settings().database_url)
    return url.set(**changes).render_as_string(hide_password=False)


def reset_engine() -> None:
    """Close the connections of the engine and make the next one from the current settings."""
    session_module.get_engine().dispose()
    session_module.get_engine.cache_clear()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"password": "wrong-pw-123"}, "password authentication failed"),
        ({"database": "no_such_database_xyz"}, "does not exist"),
    ],
)
def test_the_reason_a_database_refuses_is_logged_and_the_password_is_not(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    scripted_llm: Any,
    caplog: pytest.LogCaptureFixture,
    changes: dict[str, str],
    reason: str,
):
    from research_assistant.config import get_settings

    app = make_app(scripted_llm)
    good_url = get_settings().database_url
    monkeypatch.setenv("DATABASE_URL", url_with(**changes))
    get_settings.cache_clear()
    reset_engine()
    caplog.set_level(logging.WARNING)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:  # it still starts
            response = client.get("/documents")
    finally:
        monkeypatch.setenv("DATABASE_URL", good_url)
        get_settings.cache_clear()
        reset_engine()
    assert response.status_code == 503 and response.json() == {"message": UNUSABLE_MESSAGE}
    assert reason in caplog.text
    if "password" in changes:
        assert changes["password"] not in caplog.text + response.text
    assert "assistant:assistant" not in caplog.text + response.text
    assert "5433" not in response.text and "127.0.0.1" not in caplog.text


def test_requests_that_arrive_during_one_attempt_share_it(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    scripted_llm: Any,
    sign_up: Callable[..., dict[str, str]],
):
    attempts: list[int] = []
    real = database_module.upgrade_database_locked

    def slow_and_down() -> None:
        attempts.append(1)
        time.sleep(1.5)
        raise OperationalError("connect", {}, Exception("connection refused"))

    monkeypatch.setattr(database_module, "upgrade_database_locked", slow_and_down)
    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as client:
        attempts.clear()
        codes: list[int] = []
        threads = [
            threading.Thread(target=lambda: codes.append(client.get("/documents").status_code))
            for _ in range(20)
        ]
        started = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        elapsed = time.perf_counter() - started
        assert codes == [503] * 20
        assert elapsed < 6.0 and len(attempts) <= 3  # one attempt, not twenty in a row

        monkeypatch.setattr(database_module, "upgrade_database_locked", real)  # it is back
        headers = sign_up(client)
        assert client.get("/documents", headers=headers).status_code == 200


def test_an_empty_driver_message_does_not_break_the_reason():
    from research_assistant.api.database import connection_failure_reason

    for empty in ["", "\n", "   "]:
        reason = connection_failure_reason(OperationalError("connect", {}, Exception(empty)))
        assert reason and "\n" not in reason


def test_a_request_that_waited_for_an_attempt_raises_its_own_error(monkeypatch: pytest.MonkeyPatch):
    from research_assistant.api.database import DatabaseSetup, SetupFailed, is_connection_failure

    started, release = threading.Event(), threading.Event()
    failure = OperationalError("connect", {}, Exception("connection refused"))

    def slow_and_down() -> None:
        started.set()
        release.wait(timeout=30)
        raise failure

    monkeypatch.setattr(database_module, "upgrade_database_locked", slow_and_down)
    setup = DatabaseSetup()
    raised: list[BaseException] = []

    def attempt() -> None:
        try:
            setup.ensure()
        except BaseException as error:
            raised.append(error)

    leader = threading.Thread(target=attempt)
    leader.start()
    assert started.wait(timeout=30)
    waiters = [threading.Thread(target=attempt) for _ in range(3)]
    for waiter in waiters:
        waiter.start()
    time.sleep(0.3)  # they are waiting for the leader's attempt
    release.set()
    for thread in [leader, *waiters]:
        thread.join(timeout=30)
    assert len(raised) == 4 and len({id(error) for error in raised}) == 4  # no shared object
    assert sum(error is failure for error in raised) == 1  # the leader gets the real error
    assert all(is_connection_failure(error) for error in raised)
    assert sum(isinstance(error, SetupFailed) for error in raised) == 3


# ---- the health check says when the database goes away, once ---------------------------------


def test_the_health_check_logs_why_the_database_went_away_once_and_when_it_is_back(
    make_app: Callable[..., FastAPI],
    switch: Switch,
    scripted_llm: Any,
    caplog: pytest.LogCaptureFixture,
):
    switch.down = False
    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as client:
        assert client.get("/health/ready").status_code == 200  # a good setup
        caplog.set_level(logging.INFO)
        caplog.clear()
        switch.down = True
        for _ in range(3):  # the container asks every few seconds
            assert client.get("/health/ready").status_code == 503
        gone = [r for r in caplog.records if "database" in r.getMessage().lower()]
        assert len(gone) == 1 and "connection refused" in gone[0].getMessage()

        caplog.clear()
        switch.down = False
        for _ in range(2):
            assert client.get("/health/ready").status_code == 200
        back = [r for r in caplog.records if "database" in r.getMessage().lower()]
        assert len(back) == 1 and "back" in back[0].getMessage()
        # The program sets up no logging, so only warnings and worse are shown: "back" must be
        # at the level of the message that the database was gone.
        assert back[0].levelno == gone[0].levelno == logging.WARNING

        caplog.clear()
        switch.down = True  # and goes away again: that is worth saying again
        client.get("/health/ready")
        assert len([r for r in caplog.records if "refused" in r.getMessage()]) == 1


def test_a_database_that_is_down_from_the_start_is_reported_once_and_again_when_it_is_back(
    make_app: Callable[..., FastAPI],
    switch: Switch,
    scripted_llm: Any,
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO)
    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as client:
        for _ in range(4):  # the container asks every few seconds
            assert client.get("/health/ready").status_code == 503
        assert client.get("/documents").status_code == 503
        assert caplog.text.count("The database is not reachable") == 1
        switch.down = False
        assert client.get("/health/ready").status_code == 200
        assert client.get("/health/ready").status_code == 200
    assert caplog.text.count("The database is back") == 1
