"""The screen, run with Streamlit's own test tool against a stand-in for the API."""

import html
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from markdown_it import MarkdownIt
from streamlit.testing.v1 import AppTest
from stub_api import StubApi, json_reply

SCREEN = Path(__file__).parents[2] / "ui" / "app.py"


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[StubApi]:
    stub = StubApi()
    monkeypatch.setenv("API_URL", stub.url)
    yield stub
    stub.stop()


def open_screen() -> AppTest:
    return AppTest.from_file(str(SCREEN), default_timeout=30).run()


def html_of(values: Iterable[str]) -> str:
    """What the browser would make of these Markdown texts."""
    return "\n".join(MarkdownIt("commonmark").render(value) for value in values)


def read(values: Iterable[str]) -> str:
    """The words a person would read in these Markdown texts: the HTML without its tags."""
    return html.unescape(re.sub(r"<[^>]+>", "", html_of(values))).replace("\u200b", "")


def everything(app: AppTest) -> list[str]:
    """Every Markdown text on the screen, the sidebar and the passages included."""
    texts = [m.value for m in app.markdown]
    texts += [e.value for e in app.error] + [i.value for i in app.info]
    texts += [s.value for s in app.success]
    return texts


def ask(app: AppTest, question: str) -> AppTest:
    app.chat_input[0].set_value(question).run()
    return app


DOCUMENT = {
    "id": "1",
    "filename": "paper.pdf",
    "status": "ready",
    "page_count": 2,
    "error": None,
    "size_bytes": 10,
}


def test_the_first_screen_invites_the_person_to_add_a_document(api: StubApi):
    app = open_screen()
    assert not app.exception
    assert app.title[0].value == "Research Assistant"
    assert [h.value for h in app.sidebar.header] == ["Your documents"]
    assert [i.value for i in app.info] == [
        "Add a document in the sidebar first, then ask about it."
    ]
    assert not app.error


def test_documents_are_listed_with_their_pages_and_state(api: StubApi):
    api.documents += [
        DOCUMENT,
        {**DOCUMENT, "id": "2", "filename": "bad.pdf", "status": "failed", "page_count": None}
        | {"error": "No text found."},
    ]
    app = open_screen()
    listed = read(m.value for m in app.sidebar.markdown)
    assert "paper.pdf" in listed and "2 pages, ready" in listed
    assert "bad.pdf" in listed and "failed: No text found." in listed
    assert not app.info  # there are documents, so no invitation


def test_a_question_gets_an_answer_with_the_page_it_comes_from(api: StubApi):
    api.documents.append(DOCUMENT)
    app = ask(open_screen(), "What dropout rate was used?")
    assert not app.exception and not app.error
    text = read(everything(app))
    assert "What dropout rate was used?" in text
    assert "The dropout rate was 0.1 [1]." in text
    assert "[1] paper.pdf, page 2" in text
    assert [e.label for e in app.expander] == ["Show the passage"]
    assert "dropout rate of 0.1" in read(m.value for m in app.expander[0].markdown)
    assert [m.name for m in app.chat_message] == ["user", "assistant"]


def test_the_next_question_stays_in_the_same_chat(api: StubApi):
    app = ask(open_screen(), "First?")
    ask(app, "Second?")
    assert [r.path for r in api.requests if r.method == "POST"].count("/chats") == 1
    assert [m.name for m in app.chat_message] == ["user", "assistant", "user", "assistant"]


def test_a_question_with_no_documents_is_still_sent_and_answered(api: StubApi):
    app = ask(open_screen(), "Anything?")
    assert not app.exception and not app.error
    assert "The dropout rate was 0.1 [1]." in read(everything(app))


def test_markdown_in_an_answer_is_shown_as_plain_text(api: StubApi):
    api.answer_text = (
        "Look: ![chart](http://evil.example/p.png?d=SECRET) and [click here](http://evil.example)"
        "\n# Heading\n<img src=x> <script>alert(1)</script> **bold** `code` &amp; $x$"
    )
    app = ask(open_screen(), "Show me")
    page = html_of(everything(app))
    for tag in ("<img", "<a ", "<h1", "<script", "<strong", "<em", "<code"):
        assert tag not in page
    for written in (
        "![chart](http://evil.example/p.png?d=SECRET)",
        "[click here](http://evil.example)",
        "# Heading",
        "<img src=x> <script>alert(1)</script>",
        "**bold** `code` &amp; $x$",
    ):
        assert written in read(everything(app))


def test_a_bare_address_is_not_left_where_the_page_would_make_it_a_link(api: StubApi):
    api.answer_text = (
        "See http://evil.example/a?d=1, HTTPS://evil.example, www.evil.example or me@evil.example"
    )
    app = ask(open_screen(), "Q?")
    shown = "\n".join(m.value for m in app.markdown)
    for unbroken in ("http\\:", "HTTPS\\:", "www\\.", "me\\@"):
        assert unbroken not in shown
    assert "http\u200b\\:" in shown and "www\u200b\\." in shown and "me\u200b\\@evil" in shown
    assert "http://evil.example/a?d=1" in read(everything(app))  # still readable and copyable


def test_markdown_in_a_file_name_and_a_passage_is_shown_as_plain_text(api: StubApi):
    name = "![x](http://evil.example/a.png).pdf"
    api.documents.append({**DOCUMENT, "filename": name})
    app = ask(open_screen(), "Q?")
    passages = [m.value for e in app.expander for m in e.markdown]
    page = html_of(everything(app) + passages)
    assert "<img" not in page and "<a " not in page
    assert name in read(everything(app))


def test_an_api_that_is_down_is_explained_on_the_screen(api: StubApi):
    api.stop()
    app = open_screen()
    assert not app.exception
    assert any("not reachable" in read([e.value]) for e in app.error)
    assert not app.info  # no "add a document" invitation when the list is unknown
    ask(app, "Hello?")
    assert not app.exception
    assert sum("not reachable" in read([e.value]) for e in app.error) == 2  # sidebar and chat


def test_an_error_from_the_api_is_shown_in_its_own_words(api: StubApi):
    api.route(
        "POST",
        r"/chats/[^/]+/messages",
        lambda r: json_reply(503, {"message": "No language model is set up."}),
    )
    app = ask(open_screen(), "Q?")
    assert [read([e.value]).strip() for e in app.error] == ["No language model is set up."]
    ask(app, "Q again?")  # the first error stays in the chat
    assert len(app.error) == 2


class FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


@pytest.fixture
def choose_file(monkeypatch: pytest.MonkeyPatch) -> Callable[[FakeUpload | None], None]:
    """AppTest cannot pick a file in the file chooser, so the chooser is replaced."""
    chosen: list[FakeUpload | None] = [None]

    def fake_file_uploader(*args: Any, **kwargs: Any) -> FakeUpload | None:
        return chosen[0]

    monkeypatch.setattr(st, "file_uploader", fake_file_uploader)
    return lambda upload: chosen.__setitem__(0, upload)


def test_a_chosen_file_is_added_only_when_the_button_is_pressed(
    api: StubApi, choose_file: Callable[[FakeUpload | None], None]
):
    app = open_screen()
    assert not app.sidebar.button  # nothing chosen, nothing to press
    choose_file(FakeUpload("notes.txt", b"hello"))
    app.run()
    assert api.documents == []  # choosing is not enough
    app.sidebar.button[0].click().run()
    assert [d["filename"] for d in api.documents] == ["notes.txt"]
    assert "Added notes.txt." in read(s.value for s in app.sidebar.success)
    assert "notes.txt" in read(m.value for m in app.sidebar.markdown)
    assert not app.info


def test_a_file_the_api_refuses_shows_its_reason(
    api: StubApi, choose_file: Callable[[FakeUpload | None], None]
):
    api.route("POST", "/documents", lambda r: json_reply(415, {"message": "Not supported."}))
    choose_file(FakeUpload("a.bin", b"\x00"))
    app = open_screen()
    app.sidebar.button[0].click().run()
    assert [read([e.value]).strip() for e in app.sidebar.error] == ["Not supported."]
    assert not app.exception


def test_a_file_that_could_not_be_read_shows_why(
    api: StubApi, choose_file: Callable[[FakeUpload | None], None]
):
    failed = {**DOCUMENT, "filename": "scan.pdf", "status": "failed", "error": "No text found."}
    api.route("POST", "/documents", lambda r: json_reply(200, failed))
    choose_file(FakeUpload("scan.pdf", b"%PDF"))
    app = open_screen()
    app.sidebar.button[0].click().run()
    assert any("No text found" in read([e.value]) for e in app.sidebar.error)
