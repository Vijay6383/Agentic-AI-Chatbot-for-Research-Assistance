"""Registering, signing in and what a token does."""

import logging
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from research_assistant.api.routes import auth as auth_routes
from research_assistant.auth import passwords, tokens
from research_assistant.db.models import User

PASSWORD = "correct horse battery"


def register(client: TestClient, email: str = "ann@example.com", password: str = PASSWORD) -> Any:
    return client.post("/auth/register", json={"email": email, "password": password})


def login(client: TestClient, email: str = "ann@example.com", password: str = PASSWORD) -> Any:
    return client.post("/auth/login", json={"email": email, "password": password})


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def anonymous(make_app: Callable[..., FastAPI], scripted_llm: Any) -> Iterator[TestClient]:
    """The API with nobody signed in and no account yet."""
    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as test_client:
        yield test_client


def message(response: httpx.Response) -> str:
    body = response.json()
    assert list(body) == ["message"] and isinstance(body["message"], str) and body["message"]
    return str(body["message"])


# ---- registering and signing in -------------------------------------------------------------


def test_register_then_login(anonymous: TestClient):
    registered = register(anonymous)
    assert registered.status_code == 201
    assert set(registered.json()) == {"token", "email"} and registered.json()["email"] == (
        "ann@example.com"
    )
    assert anonymous.get("/documents").status_code == 401

    signed_in = login(anonymous)
    assert signed_in.status_code == 200
    token = signed_in.json()["token"]
    assert anonymous.get("/documents", headers=bearer(token)).json() == []
    assert (
        anonymous.get("/documents", headers=bearer(registered.json()["token"])).status_code == 200
    )


def test_neither_the_password_nor_its_hash_is_stored_or_returned(
    anonymous: TestClient, db: Session
):
    response = register(anonymous)
    user = db.scalars(select(User).where(User.email == "ann@example.com")).one()
    assert user.password_hash.startswith("$argon2id$") and PASSWORD not in user.password_hash
    assert PASSWORD not in response.text and user.password_hash not in response.text
    assert PASSWORD not in login(anonymous).text


def test_wrong_password_and_unknown_email_look_the_same(
    anonymous: TestClient, monkeypatch: pytest.MonkeyPatch
):
    register(anonymous)
    checks: list[str] = []
    real = passwords.verify_password
    monkeypatch.setattr(auth_routes, "verify_password", lambda p, h: checks.append(h) or real(p, h))
    wrong = login(anonymous, password="not the password")
    unknown = login(anonymous, email="nobody@example.com")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert wrong.headers["WWW-Authenticate"] == unknown.headers["WWW-Authenticate"] == "Bearer"
    assert len(checks) == 2  # an unknown email still costs one password check
    assert checks[1].startswith("$argon2id$")


def test_the_fixed_local_user_cannot_sign_in(anonymous: TestClient, db: Session):
    db.add(User(email="local@localhost", password_hash="!"))
    db.commit()
    for password in ["!", PASSWORD, "a password that is long enough"]:
        response = login(anonymous, email="local@localhost", password=password)
        assert response.status_code == 401
        assert response.json() == login(anonymous, email="nobody@example.com").json()


def test_email_is_case_insensitive(anonymous: TestClient, db: Session):
    assert register(anonymous, "  Ann@Example.COM ").status_code == 201
    assert login(anonymous, "ann@example.com").status_code == 200
    assert login(anonymous, "ANN@EXAMPLE.COM").status_code == 200
    assert login(anonymous, " ann@example.com\t").status_code == 200
    assert register(anonymous, "ANN@example.com").status_code == 409  # the same account
    assert db.scalars(select(User.email)).all() == ["ann@example.com"]


def test_registering_an_email_that_exists_gives_409_with_a_plain_message(anonymous: TestClient):
    register(anonymous)
    again = register(anonymous, password="a different password")
    assert again.status_code == 409
    assert "already" in message(again) and "Traceback" not in again.text
    # The old password still works; the second registration changed nothing.
    assert login(anonymous).status_code == 200
    assert login(anonymous, password="a different password").status_code == 401


def test_two_registrations_of_one_email_at_once_give_one_201_and_one_409(
    anonymous: TestClient, monkeypatch: pytest.MonkeyPatch
):
    both_have_checked = threading.Barrier(2, timeout=20)
    real = passwords.hash_password

    def hash_after_both_checked(password: str) -> str:
        both_have_checked.wait()  # neither inserts before both found the email free
        return real(password)

    monkeypatch.setattr(auth_routes, "hash_password", hash_after_both_checked)
    codes: list[int] = []
    threads = [
        threading.Thread(target=lambda: codes.append(register(anonymous).status_code))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert sorted(codes) == [201, 409]


def test_short_password_is_refused(anonymous: TestClient, db: Session):
    short = register(anonymous, password="123456789")  # 9 characters
    assert short.status_code == 422 and "10" in short.json()["message"]
    assert PASSWORD not in short.text and "123456789" not in short.text
    assert db.scalars(select(User)).all() == []
    assert register(anonymous, password="1234567890").status_code == 201


def test_a_huge_password_is_refused_before_it_is_hashed(
    anonymous: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def never(_: str) -> str:
        raise AssertionError("a password that is too long was hashed")

    monkeypatch.setattr(auth_routes, "hash_password", never)
    assert register(anonymous, password="x" * 129).status_code == 422
    assert login(anonymous, password="x" * 129).status_code == 422
    monkeypatch.undo()
    assert register(anonymous, password="x" * 128).status_code == 201


@pytest.mark.parametrize(
    "email", ["nobody", "a@", "@b.com", "a@@b.com", "a@b@c.com", "", "   ", "x" * 250 + "@b.com"]
)
def test_an_email_that_is_not_one_is_refused(anonymous: TestClient, email: str):
    response = register(anonymous, email)
    assert response.status_code == 422 and "email" in response.json()["message"]


def test_a_nul_character_gives_422_everywhere_text_is_taken(
    client: TestClient, anonymous: TestClient
):
    chat = client.post("/chats").json()["id"]
    answers = [
        register(anonymous, "a\u0000b@example.com"),
        register(anonymous, password="a long password\u0000 with a NUL"),
        login(anonymous, "a\u0000b@example.com"),
        login(anonymous, password="a\u0000"),
        client.post("/chats", json={"title": "bad\u0000title"}),
        client.post(f"/chats/{chat}/messages", json={"question": "what\u0000 is it?"}),
    ]
    for response in answers:
        assert response.status_code == 422, response.text
        assert "NUL" in message(response)


# ---- tokens ---------------------------------------------------------------------------------


def test_expired_and_altered_tokens_are_refused(anonymous: TestClient, db: Session):
    register(anonymous)
    user = db.scalars(select(User).where(User.email == "ann@example.com")).one()
    expired = tokens.issue_token(user.id, now=datetime.now(UTC) - timedelta(minutes=61))
    good = tokens.issue_token(user.id)
    altered = good[:-3] + ("AAA" if not good.endswith("AAA") else "BBB")
    for bad in [expired, altered, "garbage", tokens.issue_token(user.id) + "x"]:
        response = anonymous.get("/documents", headers=bearer(bad))
        assert response.status_code == 401, bad
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert list(response.json()) == ["message"]
    assert anonymous.get("/documents", headers=bearer(good)).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer"}, {"Authorization": "Basic YTpi"}, {"Authorization": ""}],
)
def test_a_missing_or_wrong_kind_of_header_gives_401(
    anonymous: TestClient, headers: dict[str, str]
):
    response = anonymous.get("/documents", headers=headers)
    assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "Bearer"
    assert "Sign in" in message(response)


def test_a_token_of_a_user_who_no_longer_exists_gives_401(anonymous: TestClient, db: Session):
    token = register(anonymous).json()["token"]
    assert anonymous.get("/documents", headers=bearer(token)).status_code == 200
    db.execute(delete(User).where(User.email == "ann@example.com"))
    db.commit()
    response = anonymous.get("/documents", headers=bearer(token))
    assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "Bearer"
    assert tokens.read_token(token)  # the token itself was fine; the user is gone
    assert (
        anonymous.get("/documents", headers=bearer(tokens.issue_token(uuid4()))).status_code == 401
    )


def test_with_the_database_down_the_answer_is_503_not_401(client: TestClient):
    class Down:
        ready = False

        def ensure(self) -> None:
            raise OperationalError("connect", {}, Exception("connection refused"))

    app: FastAPI = client.app  # type: ignore[assignment]
    app.state.database = Down()
    for headers in [{"Authorization": ""}, bearer("garbage"), dict(client.headers)]:
        response = client.get("/documents", headers=headers)
        assert response.status_code == 503 and "database" in message(response).lower()
    assert client.post("/auth/login", json={"email": "a@b.c", "password": "x"}).status_code == 503


def test_the_health_routes_need_no_sign_in(anonymous: TestClient):
    assert anonymous.get("/health/live").status_code == 200
    ready = anonymous.get("/health/ready")
    assert ready.status_code == 200 and "@" not in ready.text


def test_health_live_answers_without_checking_anything(
    anonymous: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("health/live touched something")

    from research_assistant.api import database

    monkeypatch.setattr(database.DatabaseSetup, "ensure", fail)
    assert anonymous.get("/health/live").status_code == 200


def test_a_secret_that_is_too_short_stops_the_api_from_being_made(
    make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch, scripted_llm: Any
):
    from research_assistant.config import get_settings

    monkeypatch.setenv("JWT_SECRET", "too short")
    get_settings.cache_clear()
    with pytest.raises(SystemExit, match="JWT_SECRET is too short"):  # a plain exit, no trace
        make_app(scripted_llm)


def test_a_lone_surrogate_gives_422_not_500(anonymous: TestClient):
    """JSON can carry \\ud800, which is not text that can be stored or hashed."""
    for path in ["/auth/register", "/auth/login"]:
        body = b'{"email": "\\ud800a@example.com", "password": "a long enough password"}'
        response = anonymous.post(path, content=body, headers={"Content-Type": "application/json"})
        assert response.status_code == 422, (path, response.text)
        assert "valid text" in message(response)
    body = b'{"email": "a@example.com", "password": "a long \\udfff password"}'
    response = anonymous.post(
        "/auth/register", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def test_a_database_error_during_registration_logs_no_hash_password_or_token(
    anonymous: TestClient, caplog: pytest.LogCaptureFixture
):
    """SQLAlchemy puts the parameters of a failed statement into its error text, and the API
    logs that text. The engine must not keep them."""
    import psycopg
    from sqlalchemy import event

    from research_assistant.db.session import get_engine

    engine = get_engine()

    def break_the_insert(conn: Any, cursor: Any, statement: str, *rest: Any) -> None:
        if statement.startswith("INSERT INTO users"):
            raise psycopg.OperationalError("server closed the connection unexpectedly")

    event.listen(engine, "before_cursor_execute", break_the_insert)
    caplog.set_level(logging.DEBUG)
    try:
        response = register(anonymous, "ann@example.com", "my secret password 99")
    finally:
        event.remove(engine, "before_cursor_execute", break_the_insert)
    assert response.status_code == 503
    logged = caplog.text
    assert "server closed the connection" in logged  # the failure itself is logged
    assert "$argon2" not in logged and "my secret password 99" not in logged
    assert "ann@example.com" not in logged  # the parameters are hidden, e-mail included
    assert "token" not in logged.lower().replace("tokens.py", "")
