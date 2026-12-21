"""``ApiClient`` against a local stand-in for the API."""

import json
import socket
import threading
from collections.abc import Iterator

import pytest
from api_client import ApiClient, ApiError
from stub_api import StubApi, json_reply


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


def test_ask_opens_a_chat_once_and_returns_the_answer_with_its_citations(api: StubApi):
    client = ApiClient(api.url)
    client.upload("paper.pdf", b"x")
    first = client.ask("What dropout rate was used?")
    assert first.text == "The dropout rate was 0.1 [1]." and first.chat_id
    [citation] = first.citations
    assert (citation.marker, citation.filename, citation.page_start, citation.page_end) == (
        1,
        "paper.pdf",
        2,
        2,
    )
    assert "dropout rate of 0.1" in (citation.excerpt or "")

    second = client.ask("And the batch size?", chat_id=first.chat_id)
    assert second.chat_id == first.chat_id
    paths = [r.path for r in api.requests if r.method == "POST"]
    assert paths.count("/chats") == 1  # the second question reused the chat
    assert paths[-1] == f"/chats/{first.chat_id}/messages"


def test_ask_sends_the_question_and_the_chosen_documents(api: StubApi):
    ApiClient(api.url).ask("Why?", document_ids=["7d1f6a52-0000-4000-8000-000000000001"])
    body = json.loads(api.requests[-1].body)
    assert body == {"question": "Why?", "document_ids": ["7d1f6a52-0000-4000-8000-000000000001"]}
    ApiClient(api.url).ask("Why?")
    assert json.loads(api.requests[-1].body) == {"question": "Why?"}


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
    api.route("POST", r"/chats/[^/]+/messages", lambda r: json_reply(200, {"content": 5}))
    with pytest.raises(ApiError, match="did not understand"):
        ApiClient(api.url).ask("Q?")


def test_an_api_that_is_down_is_named_with_its_address():
    address = closed_address()
    for call in (
        lambda c: c.documents(),
        lambda c: c.upload("a.txt", b"x"),
        lambda c: c.ask("Q?"),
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
    client = ApiClient(api.url, ask_timeout=0.3)
    with pytest.raises(ApiError, match="did not answer in time"):
        client.ask("Q?")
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
