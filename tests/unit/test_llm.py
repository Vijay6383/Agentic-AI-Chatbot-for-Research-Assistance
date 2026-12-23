from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fake_ollama import FakeOllama
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from research_assistant.agent import llm as llm_module
from research_assistant.agent.llm import (
    DEFAULT_SCRIPTED_ANSWER,
    ScriptedLLM,
    make_llm,
    no_model_message,
)
from research_assistant.agent.prompts import question_text
from research_assistant.config import Settings


@pytest.fixture(autouse=True)
def _forget_working_models() -> None:
    llm_module._working_ollama.clear()
    llm_module._groq_models.clear()


@pytest.fixture
def fake_ollama() -> Iterator[FakeOllama]:
    fake = FakeOllama()
    yield fake
    fake.stop()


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


SEARCH = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Search.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
}


def test_scripted_model_streams_its_answer_in_pieces():
    model = ScriptedLLM(["The rate was 0.1 [1].", ["It ", "bro", RuntimeError("cut off")]])
    pieces = [str(chunk.content) for chunk in model.stream("a")]
    assert len(pieces) > 3 and "".join(pieces) == "The rate was 0.1 [1]."
    seen: list[str] = []
    with pytest.raises(RuntimeError, match="cut off"):
        for chunk in model.stream("b"):
            seen.append(str(chunk.content))
    assert seen == ["It ", "bro"]


def test_scripted_model_asks_for_tools_and_keeps_which_it_was_offered():
    wanted = {
        "name": "search_documents",
        "args": {"query": "rate"},
        "id": "c1",
        "type": "tool_call",
    }
    broken = {"name": "x", "args": "no", "id": "c2", "error": None, "type": "invalid_tool_call"}
    model = ScriptedLLM(
        [AIMessage("", tool_calls=[wanted]), AIMessage("", invalid_tool_calls=[broken]), "Done."]
    )
    whole = None
    for chunk in model.bind_tools([SEARCH]).stream("a"):
        whole = chunk if whole is None else whole + chunk
    assert whole is not None and whole.tool_calls == [wanted]
    reply = model.bind_tools([SEARCH]).invoke("b")
    assert [c["name"] for c in reply.invalid_tool_calls] == ["x"]
    assert model.invoke("c").content == "Done."
    assert model.offered == [["search_documents"], ["search_documents"], []]


def test_scripted_model_without_answers_searches_first_when_it_can():
    """What the Docker smoke test relies on: a real search, then a sentence that cites [1]."""
    model = ScriptedLLM()
    asked = [HumanMessage("Earlier?"), HumanMessage(question_text("Rate?", "ready"))]
    first = model.bind_tools([SEARCH]).invoke(asked)
    assert [(c["name"], c["args"]) for c in first.tool_calls] == [
        ("search_documents", {"query": "Rate?"})
    ]
    found = [HumanMessage("Rate?"), first, ToolMessage("[1] ...", tool_call_id="x")]
    assert model.bind_tools([SEARCH]).invoke(found).content == DEFAULT_SCRIPTED_ANSWER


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
    assert model.max_retries == 0  # the app waits itself, and tells the person
    assert model.max_tokens == 1500


def test_ollama_model_is_set_up_for_short_grounded_answers(fake_ollama: FakeOllama):
    model = make_llm(fake_ollama.settings())
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3:8b"
    assert model.reasoning is False
    assert model.num_ctx == 8192
    assert model.num_predict == 1000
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


@pytest.mark.parametrize(
    "body",
    [
        b'{"models": null}',
        b'{"models": "qwen3:8b"}',
        b'{"models": {"name": "qwen3:8b"}}',
        b'{"models": [null, 5, "qwen3:8b", {"name": 3}, {"name": null}, {}]}',
        b'{"models": [{"name": ["qwen3:8b"]}]}',
        b'{"models": [{"name": {"a": 1}}, {"name": ["x"]}]}',
        b"null",
        b"[]",
        b'"qwen3:8b"',
        b"7",
        b"not json at all",
        b"",
    ],
)
def test_an_odd_reply_from_ollama_means_no_model_and_never_an_error(
    fake_ollama: FakeOllama, body: bytes
):
    fake_ollama.raw_body = body
    assert make_llm(fake_ollama.settings()) is None


def test_the_check_for_a_model_asks_ollama_every_time(fake_ollama: FakeOllama):
    settings = fake_ollama.settings()
    assert make_llm(settings) is not None  # kept from now on
    assert llm_module.model_still_available(settings) is True
    assert fake_ollama.requests == 2
    fake_ollama.models = []  # the model is removed
    assert llm_module.model_still_available(settings) is False
    fake_ollama.models = ["qwen3:8b"]
    assert llm_module.model_still_available(settings) is True


def test_a_stopped_ollama_makes_the_check_fail_and_forgets_the_kept_model(
    fake_ollama: FakeOllama,
):
    settings = fake_ollama.settings()
    assert make_llm(settings) is not None
    fake_ollama.stop()
    assert llm_module.model_still_available(settings) is False
    assert make_llm(settings) is None  # not the kept model: Ollama is asked again


def test_the_check_has_nothing_to_say_about_other_providers():
    assert llm_module.model_still_available(Settings(llm_provider="groq")) is True
    assert llm_module.model_still_available(Settings(llm_provider="scripted")) is True


@pytest.mark.parametrize(
    "raw",
    [
        b'HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"models": [',  # cut off early
        b"this is not an HTTP reply\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
        b"",  # hangs up without a word
    ],
)
def test_a_broken_http_reply_from_ollama_means_no_model_and_never_an_error(
    fake_ollama: FakeOllama, raw: bytes
):
    fake_ollama.raw_http = raw
    assert make_llm(fake_ollama.settings()) is None
    assert llm_module.model_still_available(fake_ollama.settings()) is False
