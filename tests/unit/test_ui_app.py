"""The screen, run with Streamlit's own test tool against a stand-in for the API."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from stub_api import StubApi, json_reply

SCREEN = Path(__file__).parents[2] / "ui" / "app.py"

DOCUMENT = {
    "id": "1",
    "filename": "paper.pdf",
    "status": "ready",
    "page_count": 2,
    "error": None,
    "size_bytes": 10,
}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[StubApi]:
    stub = StubApi()
    monkeypatch.setenv("API_URL", stub.url)
    yield stub
    stub.stop()


def open_screen() -> AppTest:
    return AppTest.from_file(str(SCREEN), default_timeout=30).run()


def ask(app: AppTest, question: str) -> AppTest:
    app.chat_input[0].set_value(question).run()
    return app


def texts(app: AppTest) -> list[str]:
    """Everything shown with st.text (no Markdown): the main page, the sidebar and the passages."""
    return [element.value for element in app.get("text")]


def markdown_texts(app: AppTest) -> list[str]:
    """Everything shown through an element that reads Markdown (apart from the headings)."""
    found = [m.value for m in app.markdown]
    for kind in ("caption", "info", "error", "success", "warning", "exception"):
        found += [element.value for element in app.get(kind)]
    return found


def test_the_first_screen_invites_the_person_to_add_a_document(api: StubApi):
    app = open_screen()
    assert not app.exception
    assert app.title[0].value == "Research Assistant"
    assert [h.value for h in app.sidebar.header] == ["Your documents"]
    assert [i.value for i in app.info] == [
        "Add a document in the sidebar first, then ask about it."
    ]
    assert "No documents yet." in texts(app)


def test_documents_are_listed_with_their_pages_and_state(api: StubApi):
    api.documents += [
        DOCUMENT,
        {**DOCUMENT, "id": "2", "filename": "bad.pdf", "status": "failed", "page_count": None}
        | {"error": "No text found."},
    ]
    app = open_screen()
    assert texts(app) == ["paper.pdf\n2 pages, ready", "bad.pdf\nfailed: No text found."]
    assert not app.info  # there are documents, so no invitation


def test_a_one_page_file_says_page_and_a_failure_without_a_reason_says_nothing_odd(api: StubApi):
    api.documents += [
        {**DOCUMENT, "id": "1", "filename": "one.pdf", "page_count": 1},
        {**DOCUMENT, "id": "2", "filename": "odd.pdf", "status": "failed", "error": None},
    ]
    listed = "\n".join(texts(open_screen()))
    assert "one.pdf\n1 page, ready" in listed and "1 pages" not in listed
    assert "None" not in listed and "odd.pdf\nfailed: it could not be read" in listed


def test_a_question_gets_an_answer_with_the_page_it_comes_from(api: StubApi):
    api.documents.append(DOCUMENT)
    app = ask(open_screen(), "What dropout rate was used?")
    assert not app.exception and not app.error
    shown = texts(app)
    assert "What dropout rate was used?" in shown
    assert "The dropout rate was 0.1 [1]." in shown
    assert "[1] paper.pdf, page 2" in shown
    assert [e.label for e in app.expander] == ["Show the passage"]
    assert "We used a dropout rate of 0.1 during training." in shown
    assert [m.name for m in app.chat_message] == ["user", "assistant"]


def test_the_next_question_stays_in_the_same_chat(api: StubApi):
    app = ask(open_screen(), "First?")
    ask(app, "Second?")
    assert [r.path for r in api.requests if r.method == "POST"].count("/chats") == 1
    assert [m.name for m in app.chat_message] == ["user", "assistant", "user", "assistant"]


def test_a_question_with_no_documents_is_still_sent_and_answered(api: StubApi):
    app = ask(open_screen(), "Anything?")
    assert not app.exception and not app.error
    assert "The dropout rate was 0.1 [1]." in texts(app)


# Text a person must see exactly as it is written, in an answer, a passage or a file name.
AWKWARD = [
    "Settings\n\n    learning_rate: 0.1\n    epochs: 5",  # an indented block after a blank line
    "Settings\n\n\tlearning_rate: 0.1",  # and with a tab
    "def f(x):\n\n    return x * 2  # *not bold*",
    "write to me-@evil.example or me.@evil.example or me+@evil.example",
    "a -- b, a -> b, a <= b, a ~= b, (c), (tm), 1/2, ...",
    "See http://evil.example/a?d=1 and HTTPS://evil.example and www.evil.example",
    "![chart](http://evil.example/p.png?d=SECRET)",
    "[click here](http://evil.example)",
    "# Heading\n> quote\n- item\n1. first\n**bold** _it_ `code` ~~gone~~ $x$ :smile:",
    "<img src=x onerror=alert(1)> <script>alert(1)</script> &amp; <b>b</b>",
]


@pytest.mark.parametrize("written", AWKWARD)
def test_an_answer_is_shown_exactly_as_it_is_written(api: StubApi, written: str):
    api.answer_text = written
    app = ask(open_screen(), "Show me")
    assert written in texts(app)
    assert not [m for m in markdown_texts(app) if written in m or "evil" in m or "SECRET" in m]


@pytest.mark.parametrize("written", AWKWARD)
def test_a_question_a_passage_and_a_file_name_are_shown_exactly_as_written(
    api: StubApi, written: str
):
    api.documents.append({**DOCUMENT, "filename": written})
    api.passage = written
    app = ask(open_screen(), written)
    shown = texts(app)
    assert f"{written}\n2 pages, ready" in shown  # the sidebar
    assert shown.count(written) >= 2  # the question and the passage
    assert f"[1] {written}, page 2" in shown  # the citation
    assert not [m for m in markdown_texts(app) if "evil" in m or "SECRET" in m]


def test_an_api_that_is_down_is_explained_on_the_screen(api: StubApi):
    api.stop()
    app = open_screen()
    assert not app.exception
    assert any("not reachable" in t and t.startswith("Error: ") for t in texts(app))
    assert not app.info  # no "add a document" invitation when the list is unknown
    ask(app, "Hello?")
    assert not app.exception
    assert sum("not reachable" in t for t in texts(app)) == 2  # in the sidebar and in the chat


def test_an_error_from_the_api_is_shown_in_its_own_words(api: StubApi):
    api.route(
        "POST",
        r"/chats/[^/]+/messages",
        lambda r: json_reply(503, {"message": "No `language` model is *set up*."}),
    )
    app = ask(open_screen(), "Q?")
    assert "Error: No `language` model is *set up*." in texts(app)
    ask(app, "Q again?")  # the first error stays in the chat
    assert texts(app).count("Error: No `language` model is *set up*.") == 2
    assert not app.error  # st.error reads Markdown; the message is not given to it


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
    assert "Added notes.txt." in texts(app)
    assert "notes.txt\n2 pages, ready" in texts(app)
    assert not app.info


def test_a_file_the_api_refuses_shows_its_reason(
    api: StubApi, choose_file: Callable[[FakeUpload | None], None]
):
    api.route("POST", "/documents", lambda r: json_reply(415, {"message": "Not *supported*."}))
    choose_file(FakeUpload("a.bin", b"\x00"))
    app = open_screen()
    app.sidebar.button[0].click().run()
    assert "Error: Not *supported*." in [t.value for t in app.sidebar.get("text")]
    assert not app.exception


def test_a_file_that_could_not_be_read_shows_why(
    api: StubApi, choose_file: Callable[[FakeUpload | None], None]
):
    failed = {**DOCUMENT, "filename": "scan.pdf", "status": "failed", "error": "No text found."}
    api.route("POST", "/documents", lambda r: json_reply(200, failed))
    choose_file(FakeUpload("scan.pdf", b"%PDF"))
    app = open_screen()
    app.sidebar.button[0].click().run()
    assert "Error: scan.pdf could not be used: No text found." in texts(app)
    failed["error"] = None
    app.sidebar.button[0].click().run()
    assert "Error: scan.pdf could not be used: it could not be read" in texts(app)


def layout(block: Any) -> list[str]:
    return [element.type for element in block.children.values()]


def test_the_places_that_come_and_go_stay_where_they_are(
    api: StubApi, choose_file: Callable[[FakeUpload | None], None]
):
    """While a slow answer is made, Streamlit keeps the elements of the last run that the new
    run has not reached yet. That only looks right when nothing above the list changes place."""
    choose_file(FakeUpload("notes.txt", b"hello"))
    app = open_screen()
    before_sidebar = layout(app.sidebar)
    assert "info" in layout(app.main)  # the hint is shown
    hint_position = layout(app.main).index("info")
    app.sidebar.button[0].click().run()  # the run with the notice "Added notes.txt."
    with_notice = layout(app.sidebar)
    choose_file(None)
    ask(app, "Q?")  # the run in which the notice is gone and the model works
    without_notice = layout(app.sidebar)
    assert len(before_sidebar) == len(with_notice) == len(without_notice)
    assert layout(app.main)[hint_position] == "empty"  # the hint's own place, now empty
    assert layout(app.main)[:hint_position] == ["title", "caption"]


@pytest.mark.parametrize(
    ("pages", "line"),
    [
        ((2, 2), "[1] paper.pdf, page 2"),
        ((1, 2), "[1] paper.pdf, pages 1-2"),
        ((None, None), "[1] paper.pdf"),
    ],
)
def test_the_citation_names_the_pages_and_nothing_for_a_file_without_pages(
    api: StubApi, pages: tuple[int | None, int | None], line: str
):
    api.documents.append(DOCUMENT)
    api.pages = pages
    assert line in texts(ask(open_screen(), "Q?"))
