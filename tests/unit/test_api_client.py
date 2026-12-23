"""``ApiClient`` against a local stand-in for the API."""

import json
import socket
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from api_client import (
    Answer,
    AnswerFailed,
    ApiClient,
    ApiError,
    Event,
    Progress,
    StillWorking,
    ToolUse,
    Waiting,
    Words,
)
from stub_api import COMMENT, StubApi, event, json_reply, stream_reply


@pytest.fixture
def api() -> Iterator[StubApi]:
    stub = StubApi()
    yield stub
    stub.stop()


def closed_address() -> str:
    """An address where nothing listens."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_upload_sends_the_file_in_the_form_field_file_and_returns_the_document(api: StubApi):
    document = ApiClient(api.url).upload("paper.pdf", b"%PDF-1.4 hello")
    assert document.filename == "paper.pdf" and document.status == "ready"
    assert document.page_count == 2
    sent = api.requests[-1]
    assert sent.method == "POST" and sent.path == "/documents"
    assert 'name="file"; filename="paper.pdf"' in sent.body.decode("latin-1")
    assert b"%PDF-1.4 hello" in sent.body


def test_documents_lists_what_the_api_holds(api: StubApi):
    client = ApiClient(api.url)
    assert client.documents() == []
    client.upload("a.pdf", b"x")
    client.upload("b.txt", b"y")
    assert [d.filename for d in client.documents()] == ["a.pdf", "b.txt"]


def test_a_failed_document_keeps_its_reason(api: StubApi):
    api.documents.append(
        {
            "id": "1",
            "filename": "bad.pdf",
            "status": "failed",
            "error": "No text found.",
            "page_count": None,
            "size_bytes": 3,
        }
    )
    [document] = ApiClient(api.url).documents()
    assert document.status == "failed" and document.error == "No text found."


def streamed(api: StubApi, *parts: bytes) -> list[Event]:
    """What the client makes of an answer with these parts."""
    api.route("POST", r"/chats/[^/]+/messages", lambda r: stream_reply(iter(parts)))
    return list(ApiClient(api.url).ask("c1", "Q?"))


def test_ask_gives_what_happens_and_at_last_the_answer_which_is_then_in_the_chat(api: StubApi):
    client = ApiClient(api.url)
    client.upload("paper.pdf", b"x")
    chat_id = client.new_chat()
    assert client.chat(chat_id).messages == []
    *events, answer = client.ask(chat_id, "What dropout rate was used?")
    assert events[:2] == [
        ToolUse("search_documents", "started"),
        ToolUse("search_documents", "finished"),
    ]
    assert "".join(e.text for e in events if isinstance(e, Words)) == api.answer_text
    assert isinstance(answer, Answer) and answer.text == "The dropout rate was 0.1 [1]."
    [citation] = answer.citations
    assert (citation.marker, citation.filename, citation.page_start, citation.page_end) == (
        1,
        "paper.pdf",
        2,
        2,
    )
    assert "dropout rate of 0.1" in (citation.excerpt or "")

    question, reply = client.chat(chat_id).messages
    assert (question.role, question.text) == ("user", "What dropout rate was used?")
    assert (reply.id, reply.status, reply.text) == (answer.message_id, "done", answer.text)
    assert reply.citations == answer.citations


def test_ask_sends_the_question_and_the_chosen_documents(api: StubApi):
    client = ApiClient(api.url)
    chat_id = client.new_chat()
    list(client.ask(chat_id, "Why?", document_ids=["7d1f6a52-0000-4000-8000-000000000001"]))
    body = json.loads(api.requests[-1].body)
    assert body == {"question": "Why?", "document_ids": ["7d1f6a52-0000-4000-8000-000000000001"]}
    list(client.ask(chat_id, "Why?"))
    assert json.loads(api.requests[-1].body) == {"question": "Why?"}


END = event("result", message_id="m1", text="Done.", label=None, sources=[])


def test_every_event_is_given_also_that_nothing_happens_and_unknown_ones_are_left_out(
    api: StubApi,
):
    assert streamed(
        api,
        event("waiting", seconds=12),
        COMMENT,
        event("progress", percent=40, note="Reading section 2"),
        event("later", something="new"),
        event("token", text="one \u2028 line\n"),
        END,
    ) == [
        Waiting(12),
        StillWorking(),
        Progress(40, "Reading section 2"),
        Words("one \u2028 line\n"),
        Answer("m1", "Done.", None, []),
    ]


def test_an_error_in_the_middle_of_an_answer_is_raised_in_its_own_words(api: StubApi):
    api.failure = "The model is away."
    client = ApiClient(api.url)
    events = []
    with pytest.raises(AnswerFailed, match=r"^The model is away\.$"):
        for told in client.ask(client.new_chat(), "Q?"):
            events.append(told)
    assert any(isinstance(e, Words) for e in events)


def test_an_error_before_the_answer_has_its_message_and_its_status(api: StubApi):
    refusal = json_reply(429, {"message": "Too many questions."})
    api.route("POST", r"/chats/[^/]+/messages", lambda r: refusal)
    with pytest.raises(ApiError) as caught:
        list(ApiClient(api.url).ask("c1", "Q?"))
    assert (str(caught.value), caught.value.status) == ("Too many questions.", 429)
    assert not isinstance(caught.value, AnswerFailed)


def test_a_connection_that_ends_before_the_answer_does_not_say_that_the_question_is_saved(
    api: StubApi,
):
    def hang_up(request: Any) -> Any:
        raise ConnectionError

    api.route("POST", r"/chats/[^/]+/messages", hang_up)
    with pytest.raises(ApiError, match="was lost") as caught:
        list(ApiClient(api.url).ask("c1", "Q?"))
    assert not isinstance(caught.value, AnswerFailed)


@pytest.mark.parametrize("parts", [[], [event("token", text="One ")], [COMMENT]])
def test_an_answer_without_an_end_is_a_lost_connection(api: StubApi, parts: list[bytes]):
    with pytest.raises(AnswerFailed, match="connection to the API .* was lost"):
        streamed(api, *parts)


@pytest.mark.parametrize(
    "part",
    [
        b"event: token\ndata: not json\n\n",
        event("token", words="x"),
        event("result", text="no more than that"),
        b"event: token\ndata: 5\n\n",
    ],
)
def test_an_event_that_cannot_be_read_is_reported_not_raised_as_a_crash(api: StubApi, part: bytes):
    with pytest.raises(AnswerFailed, match="did not understand"):
        streamed(api, part)


def test_closing_the_iterator_ends_the_connection(api: StubApi):
    gone = threading.Event()

    def events() -> Iterator[bytes]:
        try:
            while True:
                yield COMMENT
                gone.wait(0.01)
        finally:
            gone.set()

    api.route("POST", r"/chats/[^/]+/messages", lambda r: stream_reply(events()))
    answer = ApiClient(api.url).ask("c1", "Q?")
    assert next(answer) == StillWorking()
    assert not gone.is_set()
    answer.close()
    assert gone.wait(10)


def test_the_token_is_sent_as_a_bearer_token_and_only_when_there_is_one(api: StubApi):
    ApiClient(api.url, token="secret-token").documents()
    assert api.requests[-1].headers["authorization"] == "Bearer secret-token"
    ApiClient(api.url).documents()
    assert "authorization" not in api.requests[-1].headers


def test_a_trailing_slash_in_the_address_is_fine(api: StubApi):
    assert ApiClient(api.url + "/").documents() == []
    assert api.requests[-1].path == "/documents"


def test_the_message_of_an_api_error_is_shown_as_it_is(api: StubApi):
    api.route("POST", "/documents", lambda r: json_reply(415, {"message": "Not supported."}))
    with pytest.raises(ApiError) as caught:
        ApiClient(api.url).upload("a.bin", b"\x00")
    assert str(caught.value) == "Not supported." and caught.value.status == 415


@pytest.mark.parametrize("status", [500, 502, 503])
def test_an_error_without_a_message_still_says_something_plain(api: StubApi, status: int):
    api.route("GET", "/documents", lambda r: (status, b"<html>Bad Gateway</html>", {}))
    with pytest.raises(ApiError) as caught:
        ApiClient(api.url).documents()
    assert f"HTTP {status}" in str(caught.value)
    assert "<html>" not in str(caught.value)


def test_a_success_the_screen_cannot_read_is_reported_not_raised_as_a_crash(api: StubApi):
    api.route("GET", "/documents", lambda r: (200, b"not json", {}))
    with pytest.raises(ApiError, match="did not understand"):
        ApiClient(api.url).documents()
    api.route("GET", "/documents", lambda r: json_reply(200, {"unexpected": True}))
    with pytest.raises(ApiError, match="did not understand"):
        ApiClient(api.url).documents()
    api.route("GET", "/chats/c1", lambda r: json_reply(200, {"id": "c1", "title": "x"}))
    with pytest.raises(ApiError, match="did not understand"):
        ApiClient(api.url).chat("c1")


def test_an_api_that_is_down_is_named_with_its_address():
    address = closed_address()
    for call in (
        lambda c: c.documents(),
        lambda c: c.upload("a.txt", b"x"),
        lambda c: list(c.ask("c1", "Q?")),
    ):
        with pytest.raises(ApiError) as caught:
            call(ApiClient(address))
        assert address in str(caught.value) and "not reachable" in str(caught.value)
        assert caught.value.status is None


def test_an_api_that_stops_while_the_screen_is_open_gives_the_same_message(api: StubApi):
    client = ApiClient(api.url)
    assert client.documents() == []
    api.stop()
    with pytest.raises(ApiError, match="not reachable"):
        client.documents()


def test_a_slow_answer_ends_with_a_plain_message_after_the_timeout(api: StubApi):
    api.delay = 2
    with pytest.raises(ApiError, match="did not answer in time"):
        list(ApiClient(api.url, silence_timeout=0.3).ask("c1", "Q?"))
    with pytest.raises(ApiError, match="did not answer in time"):
        ApiClient(api.url, timeout=0.3).documents()
    with pytest.raises(ApiError, match="did not answer in time"):
        ApiClient(api.url, upload_timeout=0.3).upload("a.txt", b"x")


def test_a_big_file_refused_before_it_is_sent_shows_the_message_of_the_api(api: StubApi):
    """The real API answers 413 as soon as it sees the size, while the client is still sending."""
    api.reject_early = json_reply(413, {"message": "This file is larger than 50 MB."})
    with pytest.raises(ApiError) as caught:
        ApiClient(api.url).upload("big.bin", b"\x00" * (30 * 1024 * 1024))
    assert str(caught.value) == "This file is larger than 50 MB." and caught.value.status == 413


def test_an_api_that_hangs_up_without_answering_gives_a_plain_message():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()

        def hang_up() -> None:
            connection, _ = server.accept()
            connection.close()

        thread = threading.Thread(target=hang_up, daemon=True)
        thread.start()
        address = f"http://127.0.0.1:{server.getsockname()[1]}"
        with pytest.raises(ApiError, match="connection to the API .* was lost"):
            ApiClient(address).documents()
        thread.join(timeout=5)


@pytest.mark.parametrize("address", ["http://", "ftp://example.com", "http://[::1", "not a url"])
def test_a_mistyped_address_gives_a_plain_message_and_not_a_crash(address: str):
    with pytest.raises(ApiError) as caught:
        ApiClient(address).documents()
    assert "address" in str(caught.value).lower() and "API_URL" in str(caught.value)
    assert "Traceback" not in str(caught.value)
