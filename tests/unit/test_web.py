"""The web search: what is sent to Tavily, and what is taken from its reply."""

import logging
import time
from collections.abc import Iterator

import pytest
from fake_tavily import KEY, FakeTavily, result

from research_assistant.agent import web
from research_assistant.agent.llm import ScriptedLLM
from research_assistant.agent.web import WebResult, WebSearchFailed, write_web_query


@pytest.fixture
def tavily() -> Iterator[FakeTavily]:
    fake = FakeTavily()
    yield fake
    fake.stop()


# ---- Tavily ------------------------------------------------------------------------------------


def test_the_query_goes_out_and_the_results_come_back(tavily: FakeTavily):
    tavily.results = [result("Dropout", "https://good.example/a", "Dropout is a method.")]
    assert tavily.client().search("what is dropout") == [
        WebResult("Dropout", "https://good.example/a", "Dropout is a method.")
    ]
    path, headers, body = tavily.requests[0]
    assert path == "/search" and body == {"query": "what is dropout", "max_results": 5}
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in path and KEY not in str(body)  # an address can end up in a log


def test_only_web_addresses_are_taken_and_five_at_most(tavily: FakeTavily):
    bad = ["javascript:alert(1)", "file:///etc/passwd", "ftp://a.example/x", "//a.example", "", 7,
           "https://", "https://me:pw@a.example/", "https://a.example/\nx", "https://[bad/",
           "https://a.example/" + "x" * 2000]  # fmt: skip
    good = [f"https://good.example/{n}" for n in range(9)]
    tavily.results = [result("t", url, "text") for url in [*bad, *good]]  # type: ignore[arg-type]
    assert [found.url for found in tavily.client().search("q")] == good[:5]


def test_odd_entries_are_skipped_and_the_same_address_comes_once(tavily: FakeTavily):
    url = "http://good.example/a"
    tavily.results = [
        None,
        "text",
        {"url": url},  # nothing to read
        {"url": url, "content": "a\x00b\x1b[0m\u202e", "title": None},
        result("again", url, "again"),
    ]
    assert tavily.client().search("q") == [WebResult(url, url, "ab[0m")]


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, b'{"detail": "bad key ' + KEY.encode() + b'"}'),
        (429, b"{}"),
        (500, b"broken"),
        (200, b"not json"),
        (200, b"[]"),
        (200, b'{"results": null}'),
        (200, b"\xff\xfe"),
        (200, b'{"results": [], "x": "' + b"a" * 3_000_000 + b'"}'),
    ],
)
def test_a_failure_says_nothing_but_that_it_failed(
    tavily: FakeTavily, caplog: pytest.LogCaptureFixture, status: int, body: bytes
):
    caplog.set_level(logging.DEBUG)
    tavily.status, tavily.raw_body = status, body
    with pytest.raises(WebSearchFailed) as caught:
        tavily.client().search("SECRET-9")
    assert str(caught.value) == "the web search failed"
    assert "The web search failed" in caplog.text
    assert KEY not in caplog.text and "SECRET-9" not in caplog.text


def test_a_redirect_is_not_followed(tavily: FakeTavily):
    tavily.status, tavily.headers = 307, {"Location": tavily.url + "/elsewhere"}
    with pytest.raises(WebSearchFailed):
        tavily.client().search("q")
    assert len(tavily.requests) == 1  # the key is not sent to another address


def test_a_reply_that_drips_in_is_given_up(tavily: FakeTavily, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(web, "TIMEOUT_SECONDS", 0.3)
    tavily.pause = 0.05
    started = time.monotonic()
    with pytest.raises(WebSearchFailed):
        tavily.client().search("q")
    assert time.monotonic() - started < 5


def test_no_connection_is_a_failure(tavily: FakeTavily):
    client = tavily.client()
    tavily.stop()
    with pytest.raises(WebSearchFailed):
        client.search("q")


def test_the_key_is_not_shown(tavily: FakeTavily):
    assert KEY not in repr(tavily.client()) and KEY not in str(vars(tavily.client()))


# ---- the query ---------------------------------------------------------------------------------


def query_for(reply: str, messages: list[str]) -> tuple[str, str]:
    llm = ScriptedLLM([reply])
    query = write_web_query(llm, messages)
    return query, "\n".join(str(message.content) for message in llm.calls[0])


def test_the_query_is_written_from_the_messages_of_the_user():
    query, prompt = query_for("dropout large model", ["What is dropout?", "And the large one?"])
    assert query == "dropout large model"
    earlier, last = prompt.split("Question to search for:")
    assert "What is dropout?" in earlier and "And the large one?" in last
    assert "Message 1" not in prompt  # a model goes on with a numbered list


@pytest.mark.parametrize(
    ("reply", "query"),
    [
        ('"dropout rate"', "dropout rate"),
        ("\n\n  dropout\t rate \nIt is a good query.", "dropout rate"),
        ("Query: `dropout rate`", "dropout rate"),
        ("dropout\x00 ra\u202ete", "dropout rate"),
        ("Search query:\ndropout rate", "dropout rate"),
        ("Message 2:", "And the large one?"),  # qwen3:8b wrote this once
        ("", "And the large one?"),
        ('  ""  ', "And the large one?"),
    ],
)
def test_the_query_is_one_clean_line(reply: str, query: str):
    assert query_for(reply, ["What is dropout?", "And the\nlarge one?"])[0] == query


def test_the_query_has_300_characters_at_most():
    assert len(query_for("word " * 200, ["q"])[0]) <= 300
    assert len(query_for("x" * 1000, ["q"])[0]) == 300
    assert len(query_for("", ["long question " * 200])[0]) <= 300


def test_a_long_chat_is_cut_from_its_beginning():
    question = "the question " * 300  # 3,900 characters
    _, prompt = query_for("q", ["OLDEST " + "x" * 900, *["y" * 3000] * 40, "NEWEST", question])
    assert question.strip() in prompt and "NEWEST" in prompt and "OLDEST" not in prompt
    assert len(prompt) < 9000
