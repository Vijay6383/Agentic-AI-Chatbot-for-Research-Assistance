"""The health check reports what is true now, not what was true when the API started."""

from collections.abc import Callable, Iterator

import pytest
from fake_ollama import FakeOllama
from fastapi import FastAPI
from fastapi.testclient import TestClient

from research_assistant.agent import llm as llm_module
from research_assistant.api import app as app_module
from research_assistant.api import deps
from research_assistant.config import get_settings


@pytest.fixture
def fake_ollama() -> Iterator[FakeOllama]:
    llm_module._working_ollama.clear()
    fake = FakeOllama()
    yield fake
    fake.stop()
    llm_module._working_ollama.clear()


@pytest.fixture
def client_with_ollama(
    make_app: Callable[..., FastAPI], fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    app = make_app(None)
    app.dependency_overrides.pop(deps.get_llm)  # the real wiring, on the stand-in for Ollama
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", fake_ollama.url)
    get_settings.cache_clear()
    monkeypatch.setattr(app_module, "warm_up_in_background", lambda model: None)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_the_model_check_follows_ollama_while_the_api_keeps_running(
    client_with_ollama: TestClient, fake_ollama: FakeOllama
):
    first = client_with_ollama.get("/health/ready").json()
    assert first["checks"]["model"] == {"ok": True, "detail": None}

    fake_ollama.stop()  # Ollama is closed; the API was not restarted
    stopped = client_with_ollama.get("/health/ready")
    assert stopped.status_code == 200 and stopped.json()["ready"] is True  # uploads still work
    model = stopped.json()["checks"]["model"]
    assert model["ok"] is False and "ollama pull qwen3:8b" in model["detail"]


def test_the_model_check_notices_a_model_that_was_removed(
    client_with_ollama: TestClient, fake_ollama: FakeOllama
):
    assert client_with_ollama.get("/health/ready").json()["checks"]["model"]["ok"] is True
    fake_ollama.models = []
    assert client_with_ollama.get("/health/ready").json()["checks"]["model"]["ok"] is False
    fake_ollama.models = ["qwen3:8b"]
    assert client_with_ollama.get("/health/ready").json()["checks"]["model"]["ok"] is True


def test_an_odd_reply_from_ollama_does_not_stop_the_api_from_starting(
    make_app: Callable[..., FastAPI], fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
):
    fake_ollama.raw_body = b'{"models": null}'
    app = make_app(None)
    app.dependency_overrides.pop(deps.get_llm)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", fake_ollama.url)
    get_settings.cache_clear()
    with TestClient(app, raise_server_exceptions=False) as client:  # the start works
        checks = client.get("/health/ready").json()["checks"]
    assert checks["model"]["ok"] is False
    assert checks["postgres"]["ok"] is True
