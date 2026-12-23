"""What is done when the model can't answer: wait for a short limit, else a plain message."""

import logging
import socket
import threading
from collections.abc import Iterator

import httpx
import ollama
import pytest
from fake_groq import KEY, FakeGroq, error, text_events
from langchain_core.exceptions import OutputParserException
from langchain_ollama import ChatOllama

from research_assistant.agent import model_call
from research_assistant.agent.model_call import (
    BrokenToolCall,
    Patience,
    Stopped,
    model_error,
)
from research_assistant.errors import UserFacingError


@pytest.fixture
def groq() -> Iterator[FakeGroq]:
    fake = FakeGroq()
    yield fake
    fake.stop()


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds waited, without waiting."""
    seconds: list[float] = []

    def pause(wait: float, stopped: threading.Event) -> None:
        seconds.append(wait)

    monkeypatch.setattr(model_call, "pause", pause)
    return seconds


def ask(groq: FakeGroq, told: list[int] | None = None) -> str:
    """One question to the stand-in, read as a stream the way the agent reads it."""
    patience = Patience(threading.Event(), (told if told is not None else []).append)
    return patience.ask(lambda: "".join(str(c.content) for c in groq.model().stream("SECRET-9?")))


def failure(groq: FakeGroq) -> UserFacingError:
    with pytest.raises(UserFacingError) as caught:
        ask(groq)
    return caught.value


# ---- the limit of the free plan ----------------------------------------------------------------


def test_a_short_limit_is_waited_for_and_the_person_is_told(groq: FakeGroq, waits: list[float]):
    limited = (429, {"retry-after": "7.2"}, error("Rate limit reached"))
    groq.replies = [limited, limited, (200, {}, text_events("It was ", "0.1."))]
    told: list[int] = []
    assert ask(groq, told) == "It was 0.1."
    assert told == [8, 8] and waits == [8, 8]


@pytest.mark.parametrize(
    ("header", "seconds", "words"),
    [
        ("31", 31, "in 31 seconds"),
        ("290", 290, "in about 5 minutes"),
        ("7000", 7000, "in about 2 hours"),
        ("3601", 3601, "in about 1 hour"),
    ],
)
def test_a_long_limit_is_not_waited_for(
    groq: FakeGroq, waits: list[float], header: str, seconds: int, words: str
):
    groq.replies = [(429, {"retry-after": header}, error("Rate limit reached"))]
    problem = failure(groq)
    assert (problem.status, problem.retry_after) == (429, seconds)
    assert "limit" in problem.message and words in problem.message
    assert waits == [] and len(groq.requests) == 1  # the library does not try again by itself


@pytest.mark.parametrize(
    "headers", [{}, *({"retry-after": v} for v in ("soon", "-3", "nan", "inf"))]
)
def test_a_limit_without_a_usable_time_is_not_waited_for(
    groq: FakeGroq, waits: list[float], headers: dict[str, str]
):
    groq.replies = [(429, headers, error("Rate limit reached"))]
    assert failure(groq).retry_after == 60
    assert waits == []


def test_one_question_waits_a_minute_at_most(groq: FakeGroq, waits: list[float]):
    groq.replies = [(429, {"retry-after": "25"}, error("Rate limit reached"))]
    problem = failure(groq)
    assert waits == [25, 25]  # a third would make 75
    assert problem.retry_after == 25


def test_a_wait_of_no_seconds_cannot_go_on_for_ever(groq: FakeGroq, waits: list[float]):
    groq.replies = [(429, {"retry-after": "0"}, error("Rate limit reached"))]
    failure(groq)
    assert sum(waits) <= 60 and len(waits) <= 60


def test_waiting_ends_at_once_when_nobody_waits_for_the_answer():
    stopped = threading.Event()
    threading.Timer(0.05, stopped.set).start()
    with pytest.raises(Stopped):
        model_call.pause(30, stopped)


# ---- everything else ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "words"),
    [
        (401, "invalid_api_key", "GROQ_API_KEY"),
        (403, "forbidden", "GROQ_API_KEY"),
        (413, "request_too_large", "too long"),
        (400, "context_length_exceeded", "too long"),
        (500, "internal_server_error", "could not answer"),
        (503, "over_capacity", "could not answer"),
        (400, "other", "could not answer"),
    ],
)
def test_each_failure_of_groq_has_its_own_words(
    groq: FakeGroq,
    waits: list[float],
    caplog: pytest.LogCaptureFixture,
    status: int,
    code: str,
    words: str,
):
    caplog.set_level(logging.DEBUG, "research_assistant")
    groq.replies = [(status, {"retry-after": "1"}, error(f"no: SECRET-9 with {KEY}", code))]
    problem = failure(groq)
    assert words in problem.message
    assert problem.status >= 400 and waits == [] and len(groq.requests) == 1
    for shown in (problem.message, caplog.text):
        assert "SECRET-9" not in shown and KEY not in shown


def test_an_error_in_the_middle_of_an_answer_is_a_plain_failure(groq: FakeGroq):
    groq.replies = [(200, {}, [*text_events("It")[:1], error("SECRET-9", "server_error")])]
    assert "could not answer" in failure(groq).message


def test_no_connection_is_told_apart(groq: FakeGroq):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        groq.url = f"http://127.0.0.1:{free.getsockname()[1]}"
    assert "can't be reached" in failure(groq).message


def test_a_stopped_ollama_is_told_apart():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        address = f"http://127.0.0.1:{free.getsockname()[1]}"
    with pytest.raises(UserFacingError, match="can't be reached"):
        model = ChatOllama(model="m", base_url=address)
        Patience(threading.Event(), lambda _: None).ask(lambda: model.invoke("hi"))


@pytest.mark.parametrize(
    ("problem", "status", "words"),
    [
        (httpx.ReadTimeout("x"), 504, "took too long"),
        (TimeoutError("x"), 504, "took too long"),
        (httpx.ConnectTimeout("x"), 503, "can't be reached"),
        (ollama.ResponseError("model 'qwen3:8b' not found", 404), 503, "ollama pull"),
        (ollama.ResponseError("out of memory", 500), 502, "could not answer"),
        (RuntimeError("x"), 502, "could not answer"),
    ],
)
def test_other_failures_have_their_own_words(problem: Exception, status: int, words: str):
    shown = model_error(problem)
    assert shown.status == status and words in shown.message


@pytest.mark.parametrize("in_the_stream", [True, False])
def test_a_tool_call_that_groq_could_not_read_is_told_apart(groq: FakeGroq, in_the_stream: bool):
    broken = error("Failed to call a function", "tool_use_failed")
    groq.replies = [(200, {}, [broken]) if in_the_stream else (400, {}, broken)]
    with pytest.raises(BrokenToolCall):
        ask(groq)


@pytest.mark.parametrize(
    "problem",
    [
        OutputParserException("not valid JSON: SECRET-9"),
        ollama.ResponseError("error parsing tool call: raw='SECRET-9'", 500),
    ],
)
def test_a_tool_call_that_ollama_could_not_read_is_told_apart(problem: Exception):
    def call() -> str:
        raise problem

    with pytest.raises(BrokenToolCall) as caught:
        Patience(threading.Event(), lambda _: None).ask(call)
    assert "SECRET-9" not in str(caught.value)


def test_an_error_that_is_already_plain_passes_unchanged():
    def call() -> str:
        raise UserFacingError("No room left.", status=507)

    with pytest.raises(UserFacingError, match="No room left."):
        Patience(threading.Event(), lambda _: None).ask(call)
