"""A password written into an address (OLLAMA_BASE_URL, QDRANT_URL, DATABASE_URL) never shows
up in the public health answer or in the log, whether the service works or not."""

import logging
import os
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fake_ollama import FakeOllama
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

from research_assistant.agent import llm as llm_module
from research_assistant.api import app as app_module
from research_assistant.api import deps
from research_assistant.config import get_settings
from research_assistant.db import session as session_module

SECRET = "s3cret-pw"


def with_login(url: str) -> str:
    scheme, rest = url.split("://", 1)
    return f"{scheme}://me:{SECRET}@{rest.split('@')[-1]}"


@pytest.fixture
def fake_ollama() -> Iterator[FakeOllama]:
    llm_module._working_ollama.clear()
    fake = FakeOllama()
    yield fake
    fake.stop()
    llm_module._working_ollama.clear()


def health(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    changes: dict[str, str],
    real_wiring: tuple[Any, ...],
) -> Any:
    app = make_app(None)
    for dependency in real_wiring:
        app.dependency_overrides.pop(dependency)
    before = {name: os.environ.get(name) for name in changes}
    for name, value in changes.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    deps.reset()
    session_module.get_engine().dispose()
    session_module.get_engine.cache_clear()
    monkeypatch.setattr(app_module, "warm_up_in_background", lambda model: None)
    caplog.set_level(logging.DEBUG)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            return client.get("/health/ready")
    finally:
        for name, value in before.items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        get_settings.cache_clear()
        deps.reset()
        session_module.get_engine().dispose()
        session_module.get_engine.cache_clear()


def check(response: Any, caplog: pytest.LogCaptureFixture) -> None:
    for where, text in [("answer", response.text), ("log", caplog.text)]:
        assert SECRET not in text, where
        assert "me:" not in text, where


def test_ollama_address_with_a_password_unhealthy(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    response = health(
        make_app, monkeypatch, caplog,
        {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": f"http://me:{SECRET}@127.0.0.1:9"},
        (deps.get_llm,),
    )  # fmt: skip
    detail = response.json()["checks"]["model"]
    assert detail["ok"] is False and "http://127.0.0.1:9" in detail["detail"]
    check(response, caplog)


def test_ollama_address_with_a_password_healthy(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fake_ollama: FakeOllama,
):
    response = health(
        make_app, monkeypatch, caplog,
        {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": with_login(fake_ollama.url)},
        (deps.get_llm,),
    )  # fmt: skip
    assert response.json()["checks"]["model"]["ok"] is True  # the login is not in the way
    check(response, caplog)


def test_qdrant_address_with_a_password_unhealthy(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    response = health(
        make_app, monkeypatch, caplog,
        {"QDRANT_URL": f"http://me:{SECRET}@127.0.0.1:9"},
        (deps.get_qdrant,),
    )  # fmt: skip
    assert response.status_code == 503 and response.json()["checks"]["qdrant"]["ok"] is False
    check(response, caplog)


def test_qdrant_address_with_a_password_healthy(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    response = health(
        make_app, monkeypatch, caplog,
        {"QDRANT_URL": with_login(get_settings().qdrant_url)},
        (deps.get_qdrant,),
    )  # fmt: skip
    assert response.json()["checks"]["qdrant"]["ok"] is True
    check(response, caplog)


def test_database_address_with_a_password_unhealthy(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    url = make_url(get_settings().database_url).set(password=SECRET)
    response = health(
        make_app, monkeypatch, caplog,
        {"DATABASE_URL": url.render_as_string(hide_password=False)}, (),
    )  # fmt: skip
    assert response.json()["checks"]["postgres"]["ok"] is False
    check(response, caplog)


def test_database_address_healthy(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    real = make_url(get_settings().database_url)
    response = health(make_app, monkeypatch, caplog, {}, ())
    assert response.json()["checks"]["postgres"]["ok"] is True
    assert real.password and real.password not in response.text + caplog.text
    check(response, caplog)


ENCODED = "Zq7a%2FZq7b%40Zq7c%3F%23"  # a password with / @ ? and # in it, written the right way


def test_a_password_with_special_characters_in_all_three_addresses_never_shows(
    make_app: Callable[..., FastAPI],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    database = make_url(get_settings().database_url)
    changes = {
        "LLM_PROVIDER": "ollama",
        "OLLAMA_BASE_URL": f"http://me:{ENCODED}@127.0.0.1:9",
        "QDRANT_URL": f"http://me:{ENCODED}@127.0.0.1:9",
        "DATABASE_URL": f"postgresql+psycopg://me:{ENCODED}@{database.host}:{database.port}/x",
    }
    response = health(make_app, monkeypatch, caplog, changes, (deps.get_llm, deps.get_qdrant))
    for where, text in [("answer", response.text), ("log", caplog.text)]:
        assert "Zq7" not in text, where
