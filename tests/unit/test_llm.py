import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from research_assistant.agent import llm as llm_module
from research_assistant.agent.ask import no_model_message
from research_assistant.agent.llm import DEFAULT_SCRIPTED_ANSWER, ScriptedLLM, make_llm
from research_assistant.config import Settings


@pytest.fixture(autouse=True)
def _forget_working_models() -> None:
    llm_module._working_ollama.clear()
    llm_module._groq_models.clear()


class FakeOllama:
    """A stand-in for Ollama's model list, on a local port."""

    def __init__(self) -> None:
        self.models: list[str] = ["qwen3:8b"]
        self.requests = 0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.requests += 1
                body = json.dumps({"models": [{"name": n} for n in owner.models]}).encode()
                self.send_response(200 if self.path == "/api/tags" else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def settings(self, **extra: object) -> Settings:
        return Settings(llm_provider="ollama", ollama_base_url=self.url, **extra)  # type: ignore[arg-type]


@pytest.fixture
def fake_ollama() -> Iterator[FakeOllama]:
    fake = FakeOllama()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def test_scripted_model_gives_its_answers_in_order_and_keeps_every_prompt():
    model = ScriptedLLM(["one", "two"])
    assert model.invoke([HumanMessage("a")]).content == "one"
    assert model.invoke([HumanMessage("b")]).content == "two"
    assert model.invoke([HumanMessage("c")]).content == "two"  # the last one repeats
    assert [call[0].content for call in model.calls] == ["a", "b", "c"]


def test_scripted_model_without_answers_cites_the_first_source():
    assert ScriptedLLM().invoke("hi").content == DEFAULT_SCRIPTED_ANSWER
    assert "[1]" in DEFAULT_SCRIPTED_ANSWER


def test_scripted_model_raises_an_exception_it_was_given():
    with pytest.raises(TimeoutError):
        ScriptedLLM([TimeoutError("slow")]).invoke("hi")


def test_scripted_model_is_refused_outside_tests(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APP_ENV", "local")
    llm_module.get_settings.cache_clear()
    with pytest.raises(RuntimeError, match="APP_ENV"):
        ScriptedLLM()


def test_scripted_provider_makes_the_scripted_model():
    assert isinstance(make_llm(Settings(llm_provider="scripted")), ScriptedLLM)


def test_groq_without_a_key_gives_none():
    assert make_llm(Settings(llm_provider="groq")) is None


def test_groq_runs_with_low_reasoning_effort_and_a_timeout():
    model = make_llm(Settings(llm_provider="groq", groq_api_key="k-test"))  # type: ignore[arg-type]
    assert isinstance(model, ChatGroq)
    assert model.reasoning_effort == "low"
    assert model.request_timeout == 60


def test_ollama_model_is_set_up_for_short_grounded_answers(fake_ollama: FakeOllama):
    model = make_llm(fake_ollama.settings())
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3:8b"
    assert model.reasoning is False
    assert model.num_ctx == 8192
    assert model.keep_alive == "24h"
    assert model.client_kwargs == {"timeout": 180}


def test_ollama_without_the_model_gives_none_and_is_asked_again_later(fake_ollama: FakeOllama):
    fake_ollama.models = ["llama3:8b"]
    assert make_llm(fake_ollama.settings()) is None
    fake_ollama.models.append("qwen3:8b")  # the owner pulls the model; no restart
    assert make_llm(fake_ollama.settings()) is not None


def test_a_working_ollama_model_is_made_once(fake_ollama: FakeOllama):
    first = make_llm(fake_ollama.settings())
    assert make_llm(fake_ollama.settings()) is first
    assert fake_ollama.requests == 1


def test_a_model_name_without_a_tag_matches_latest(fake_ollama: FakeOllama):
    fake_ollama.models = ["mistral:latest"]
    assert make_llm(fake_ollama.settings(ollama_model="mistral")) is not None


def test_ollama_that_does_not_answer_gives_none():
    closed = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = closed.server_port
    closed.server_close()
    settings = Settings(llm_provider="ollama", ollama_base_url=f"http://127.0.0.1:{port}")
    assert make_llm(settings) is None


def test_warming_up_asks_the_model_once_and_survives_a_failure():
    quiet = ScriptedLLM(["ready"])
    llm_module.warm_up_in_background(quiet).join(timeout=5)
    assert len(quiet.calls) == 1
    llm_module.warm_up_in_background(ScriptedLLM([RuntimeError("down")])).join(timeout=5)


def test_one_groq_client_is_kept_per_model_and_key_and_the_key_is_never_shown():
    settings = Settings(llm_provider="groq", groq_api_key="k-secret-1")  # type: ignore[arg-type]
    first = make_llm(settings)
    assert make_llm(settings) is first
    other_key = Settings(llm_provider="groq", groq_api_key="k-secret-2")  # type: ignore[arg-type]
    assert make_llm(other_key) is not first
    other_model = Settings(
        llm_provider="groq",
        groq_api_key="k-secret-1",
        groq_model="llama-3.3-70b-versatile",  # type: ignore[arg-type]
    )
    assert make_llm(other_model) is not first
    assert "k-secret" not in repr(llm_module._groq_models)


def test_the_no_model_message_names_only_what_the_settings_allow():
    auto = no_model_message(Settings(llm_provider="auto", ollama_model="qwen3:8b"))
    assert "GROQ_API_KEY" in auto and "ollama pull qwen3:8b" in auto and "restart" in auto
    groq = no_model_message(Settings(llm_provider="groq"))
    assert "GROQ_API_KEY" in groq and "restart" in groq and "Ollama" not in groq
    ollama = no_model_message(Settings(llm_provider="ollama", ollama_model="mistral:7b"))
    assert "ollama pull mistral:7b" in ollama and "GROQ_API_KEY" not in ollama
    assert "qwen3" not in ollama
