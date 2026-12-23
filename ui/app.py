"""The screen: sign in, add documents, see them, ask questions and read answers with their pages.

Run it with ``streamlit run ui/app.py``. It talks only to the web API (``API_URL``).

The sign-in token lives in Streamlit's session state and nowhere else, so refreshing the page
signs the person out. Signing out, signing in as someone else and a 401 from the API all clear
the whole session state, so nothing of the earlier person (documents, chat, notices) is left.

Text that comes from a document or a person is always shown with ``st.text``, which does no
Markdown at all: an image address in it could carry data out of the page as soon as it is
displayed, and Markdown would also change the text a person reads to check a citation. The same
goes for a reply that failed or was stopped, and for the title of a web page. There are two
exceptions. An answer is drawn as Markdown, because the API has made it safe for that; its code is
drawn apart (``render.py``). The passage of a table is drawn as a table: an HTML table of our own
tags (``st.html``), with every cell escaped, so no cell can become a link, an image or HTML.

The chat is kept by the API; the session knows only its ID. Every run reads it and draws it anew,
so nothing is shown that the API does not have any more, such as the passage of a document that
was deleted. The one thing that only the session has is the last question, when the API did not
take it: it stays on the screen with the reason until the next one is asked (``Refused``).

Every place that comes and goes (a notice, a button, a hint) is an ``st.empty()`` made on every
run. While a slow question is answered, Streamlit keeps the elements of the last run that the
new run has not reached; a fixed place keeps them from moving and from showing twice.

Whatever a person does while an answer is written waits until the script reaches one of
Streamlit's functions: only there can Streamlit stop a run. So ``follow`` reaches one for
everything that the API tells, and the API tells something every 5 seconds.
"""

import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from html import escape
from typing import NoReturn
from urllib.parse import urlsplit

import streamlit as st
from api_client import (
    Answer,
    AnswerFailed,
    ApiClient,
    ApiError,
    Chat,
    Citation,
    Document,
    Event,
    Message,
    Progress,
    ToolUse,
    Waiting,
    Words,
)
from render import AnswerPlace
from streamlit.delta_generator import DeltaGenerator

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
WAIT_MESSAGE = (
    "Working on it. The first answer from a local language model can take over a minute, "
    "because the model has to be loaded first."
)

TOOLS = {
    "search_documents": "Searching your documents…",
    "summarize_documents": "Looking for the summary…",
    "web_search": "Searching the web…",
}
TOOL_FINISHED = "Reading what was found…"
WORKING = "Working on it…"
PENDING = "This question is still being answered."
INTERRUPTED = "This answer was stopped before it was finished. Ask again to get a whole one."
CHAT_DELETED = "This chat was deleted. Your next question starts a new one."

REDRAW_SECONDS = 0.1  # an answer that is being written is drawn again at most this often
LOOK_AGAIN_SECONDS = 2  # how often it is asked whether an unfinished reply has ended

SIGNED_OUT_NOTICE = "Your sign-in has ended. Sign in again."
UNAUTHORIZED = 401
NOT_FOUND = 404


def end_session(notice: str | None = None) -> NoReturn:
    """Forget everything the signed-in person had on screen, then show the sign-in form."""
    st.session_state.clear()
    if notice:
        st.session_state["sign_in_notice"] = notice
    st.rerun()


def sign_in_form(place: DeltaGenerator) -> None:
    """The form for people who are not signed in. Both buttons send the same two fields.
    ``place`` is the fixed place that the signed-in screen leaves empty."""
    with place.container():
        problem_place = st.empty()
        notice = st.session_state.pop("sign_in_notice", None)
        if notice:
            problem_place.text(notice)
        with st.form("sign-in"):
            email = st.text_input("Email", key="email-field")
            password = st.text_input("Password", type="password", key="password-field")
            st.caption("A new password needs at least 10 characters.")
            sign_in = st.form_submit_button("Sign in", key="sign-in-button")
            create = st.form_submit_button("Create account", key="create-account-button")
    if not (sign_in or create):
        return
    try:
        client = ApiClient(API_URL)
        account = client.register(email, password) if create else client.login(email, password)
    except ApiError as error:
        with problem_place.container():
            show_error(str(error))
        return
    st.session_state.clear()  # nothing of an earlier person stays
    st.session_state["token"] = account.token
    st.session_state["email"] = account.email
    st.rerun()


def pages(citation: Citation) -> str:
    """ "page 2", "pages 1-2", or nothing for a file that has no pages (text, Markdown)."""
    start, end = citation.page_start, citation.page_end
    if start is None:
        return ""
    if end is None or end == start:
        return f", page {start}"
    return f", pages {start}-{end}"


def place(citation: Citation) -> str:
    """Where in the file a source is: the pages, or else the section; then the label of a table.
    Nothing is said twice."""
    where = pages(citation)
    label = citation.label
    if label and citation.page_start is not None:
        if label == f"Table on page {citation.page_start}":
            where = ""
    elif citation.page_start is None and citation.section:
        if label != f"Table in {citation.section}":
            where = f", {citation.section}"
    return where + (f", {label}" if label else "")


def show_error(message: str) -> None:
    """A red-edged box with the message as plain text (``st.error`` would read Markdown)."""
    with st.container(border=True):
        st.text(f"Error: {message}")


_CELL_BORDER = re.compile(r"(?<!\\)\|")  # a pipe in a cell is written \|
_HEADER_LINE = re.compile(r"\|( --- \|)+")
_TABLE_STYLE = (
    "<style>table {border-collapse: collapse} "
    "th, td {border: 1px solid #8886; padding: 0.2em 0.6em; text-align: left}</style>"
)


def cells(line: str) -> list[str]:
    """The cells of one row of a Markdown table, as they were before they were written."""
    between = _CELL_BORDER.split(line)[1:-1]
    return [cell.removeprefix(" ").removesuffix(" ").replace("\\|", "|") for cell in between]


def html_row(tag: str, row: list[str]) -> str:
    return "<tr>" + "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in row) + "</tr>"


def show_passage(passage: str, is_table: bool) -> None:
    """The passage as plain text. A table (the Markdown table at the end of a passage with a
    label) is drawn as one, with its caption above it."""
    lines = passage.split("\n")
    first = len(lines)
    while first and lines[first - 1].startswith("|") and lines[first - 1].endswith("|"):
        first -= 1
    table = lines[first:]
    if not (is_table and len(table) > 1 and _HEADER_LINE.fullmatch(table[1])):
        st.text(passage)
        return
    caption = "\n".join(lines[:first]).strip()
    if caption:
        st.text(caption)
    header = cells(table[0])
    head = f"<thead>{html_row('th', header)}</thead>" if any(header) else ""
    body = "".join(html_row("td", cells(line)) for line in table[2:])
    st.html(f"{_TABLE_STYLE}<table>{head}<tbody>{body}</tbody></table>")


def show_citations(citations: list[Citation]) -> None:
    for citation in citations:
        source = citation.filename or "a document"
        st.text(f"[{citation.marker}] {source}{place(citation)}")
        if citation.url and urlsplit(citation.url).scheme in ("http", "https"):
            st.link_button("Open the page", citation.url)
        if citation.excerpt:
            with st.expander("Show the passage"):
                show_passage(citation.excerpt, is_table=citation.label is not None)


REFRESH_SECONDS = 2  # how often the list of documents is read again while one is not finished
UNFINISHED = ("queued", "processing")


def describe(document: Document) -> str:
    if document.status == "queued":
        return "Waiting to be processed"
    if document.status == "processing":
        return f"Processing: {document.progress}%"
    if document.status == "ready":
        if document.page_count is None:
            ready = "ready"
        else:
            unit = "page" if document.page_count == 1 else "pages"
            ready = f"{document.page_count} {unit}, ready"
        return f"{ready}. {document.note}" if document.note else ready
    if document.status == "failed":
        return f"failed: {document.error or 'it could not be read'}"
    return document.status


def sidebar(client: ApiClient) -> list[Document] | None:
    """Everything in the sidebar. The documents, or None when they could not be listed."""
    with st.sidebar:
        st.header("Your documents")
        chooser_place = st.container()
        button_place = st.empty()
        problem_place = st.empty()
        notice_place = st.empty()
        list_place = st.container()
        account_place = st.container()  # last, so the buttons above keep their places

    with chooser_place:
        uploaded = st.file_uploader(
            "Add a document",
            key=f"upload-{st.session_state.setdefault('uploads', 0)}",
            help="A PDF with text in it, a Markdown file or a plain text file. Up to 50 MB.",
        )
    if uploaded is not None and button_place.button("Add to my documents", key="add-button"):
        with problem_place.container(), st.spinner("Sending the file…"):
            problem = add_document(client, uploaded.name, uploaded.getvalue())
        if problem is None:
            st.rerun()
        with problem_place.container():
            show_error(problem)
    notice = st.session_state.pop("notice", None)
    if notice:
        notice_place.text(notice)

    with account_place:
        st.text(f"Signed in as {st.session_state['email']}")
        if st.button("Sign out", key="sign-out-button"):
            end_session()

    with list_place:
        try:
            documents = client.documents()
        except ApiError as error:
            if error.status == UNAUTHORIZED:
                end_session(SIGNED_OUT_NOTICE)
            show_error(str(error))
            return None
        waiting = any(document.status in UNFINISHED for document in documents)
        # Only the list is read again while a document is not finished, so a question that is
        # being answered is not cut off. The timer is set when the list is made. The list that
        # was just read is handed to the first drawing: a whole run reads it once, so it cannot
        # change between two reads and end the run (st.rerun) before the question is asked.
        refreshing = st.fragment(run_every=REFRESH_SECONDS if waiting else None)(show_documents)
        refreshing(client, {"first": documents}, waiting)
        return documents


def show_documents(
    client: ApiClient, handed_over: dict[str, list[Document]], waiting: bool
) -> None:
    """The list of documents with what can be done to each. In a whole run it draws the list it
    was handed. Streamlit then runs this function alone, again and again, while a document is not
    finished (with the same arguments, so the list is handed over once): it reads the list."""
    documents = handed_over.pop("first", None)
    fresh = documents is None
    check_sign_in()
    if documents is None:
        try:
            documents = client.documents()
        except ApiError as error:
            if error.status == UNAUTHORIZED:
                end_session(SIGNED_OUT_NOTICE)
            show_error(str(error))
            return
    if not documents:
        st.text("No documents yet.")
    for document in documents:
        show_document(client, document)
    changed = st.session_state.pop("list_changed", False)
    if fresh and (changed or (waiting and not any(d.status in UNFINISHED for d in documents))):
        # A whole run, for what only a whole run shows (the notice, the timer, the hint above the
        # chat). Only here, in a run of the list alone: a whole run is never cut short, so a
        # question that comes with it is always asked.
        st.rerun()


def check_sign_in() -> None:
    """A button's callback cannot end the session itself (``st.rerun`` in a callback would drop
    a question that comes with the run); it leaves a mark that the next run acts on."""
    if st.session_state.get("sign_in_ended"):
        end_session(SIGNED_OUT_NOTICE)


def _problems() -> dict[str, str]:
    """What went wrong with the last action on a document, by document ID."""
    found: dict[str, str] = st.session_state.setdefault("problems", {})
    return found


def ask_to_delete(document_id: str) -> None:
    """The buttons of the list do their work in callbacks, which run before the script: a whole
    run that Streamlit makes of a click and a question reads the changed list, and nothing in
    the script has to ask for a rerun that would drop the question."""
    _problems().pop(document_id, None)
    st.session_state["confirm_delete"] = document_id


def stop_asking(document_id: str) -> None:
    _problems().pop(document_id, None)
    st.session_state.pop("confirm_delete", None)


def do_action(document_id: str, action: Callable[[], object], notice: str | None = None) -> None:
    """Do what a button asked. On failure keep why, to show at the document's own place until
    the next action on it. Sets a mark that the list has changed (for a whole run)."""
    _problems().pop(document_id, None)
    try:
        action()
    except ApiError as error:
        if error.status == UNAUTHORIZED:
            st.session_state["sign_in_ended"] = True
        else:
            _problems()[document_id] = str(error)
        return
    if notice:
        st.session_state["notice"] = notice
    st.session_state["list_changed"] = True


def retry(client: ApiClient, document_id: str) -> None:
    do_action(document_id, lambda: client.retry_document(document_id))


def confirm_delete(client: ApiClient, document_id: str, filename: str) -> None:
    st.session_state.pop("confirm_delete", None)
    do_action(document_id, lambda: client.delete_document(document_id), f"Deleting {filename}.")


def show_document(client: ApiClient, document: Document) -> None:
    """One document: its state and its buttons. Every place that comes and goes is a fixed slot."""
    with st.container():
        st.text(f"{document.filename}\n{describe(document)}")
        problem_place, question_place, retry_place, delete_place, confirm_place, cancel_place = (
            st.empty() for _ in range(6)
        )
    key = document.id
    if document.status == "failed":
        retry_place.button("Try again", key=f"retry-{key}", on_click=retry, args=(client, key))
    if st.session_state.get("confirm_delete") == key:
        question_place.text(f"Delete {document.filename}? This cannot be undone.")
        confirm_place.button(
            "Yes, delete it",
            key=f"confirm-{key}",
            on_click=confirm_delete,
            args=(client, key, document.filename),
        )
        cancel_place.button("Cancel", key=f"cancel-{key}", on_click=stop_asking, args=(key,))
    else:
        delete_place.button("Delete", key=f"delete-{key}", on_click=ask_to_delete, args=(key,))
    if key in _problems():  # until the next action on this document
        with problem_place.container():
            show_error(_problems()[key])


def add_document(client: ApiClient, name: str, data: bytes) -> str | None:
    """Send the file. Returns what went wrong, or None when it was added."""
    try:
        document = client.upload(name, data)
    except ApiError as error:
        if error.status == UNAUTHORIZED:
            end_session(SIGNED_OUT_NOTICE)
        return str(error)
    if document.status == "failed":
        return f"{document.filename} could not be used: {document.error or 'it could not be read'}"
    st.session_state["uploads"] += 1  # an empty file chooser next time
    st.session_state["notice"] = f"Added {document.filename}."
    return None


# ---- the chat ------------------------------------------------------------------------------------


class ReplyPlace:
    """The places of one reply: what is going on, the text, and the sources. A saved reply has the
    same places as one that is being written, so nothing moves when it is drawn again."""

    def __init__(self) -> None:
        self._state = st.empty()
        self._text = AnswerPlace()
        self._rest = st.empty()

    def say(self, state: str) -> None:
        """Say what is going on; with no words, take away what was said."""
        if state:
            self._state.text(state)
        else:
            self._state.empty()

    def draw(self, text: str) -> None:
        """Words of an answer that is still being written."""
        self._text.draw(text)

    def show(self, text: str, citations: list[Citation]) -> None:
        """A whole answer."""
        self.say("")
        self._text.draw(text)
        with self._rest.container():
            show_citations(citations)

    def fail(self, reason: str) -> None:
        self.say("")
        self._text.draw("")
        with self._rest.container():
            show_error(reason)

    def show_saved(self, reply: Message) -> None:
        if reply.status == "done":
            self.show(reply.text, reply.citations)
        elif reply.status == "failed":
            self.fail(reply.text)
        elif reply.status == "pending":
            self.say(PENDING)
        else:
            self.say(INTERRUPTED)
            # Plain text: the end of a link or of a block of code may be missing.
            if reply.text:
                self._rest.text(reply.text)


Unfinished = dict[str, ReplyPlace]  # the pending replies on the screen, by message ID


def read_chat(client: ApiClient, problem_place: DeltaGenerator) -> Chat | None:
    """The chat of this session, or None when there is none yet or it can't be read."""
    chat_id = st.session_state.get("chat_id")
    if chat_id is None:
        return None
    try:
        return client.chat(chat_id)
    except ApiError as error:
        if error.status == UNAUTHORIZED:
            end_session(SIGNED_OUT_NOTICE)
        if error.status == NOT_FOUND:
            del st.session_state["chat_id"]
            problem_place.text(CHAT_DELETED)
        else:
            with problem_place.container():
                show_error(str(error))
        return None


def show_chat(chat: Chat) -> Unfinished:
    unfinished: Unfinished = {}
    for message in chat.messages:
        if message.role == "user":
            with st.chat_message("user"):
                st.text(message.text)
            continue
        with st.chat_message("assistant"):
            reply = ReplyPlace()
            reply.show_saved(message)
        if message.status == "pending":
            unfinished[message.id] = reply
    return unfinished


@dataclass(frozen=True)
class Refused:
    """A question that the API has not taken, as far as this screen knows, and why.

    When the connection ended before the API answered, the API may have saved it all the same.
    Then it turns up in the chat, behind the ``known`` messages that were there when it was asked
    (None: the chat could not be read then, so nothing can be said)."""

    question: str
    reason: str
    known: int | None

    def is_in(self, chat: Chat) -> bool:
        if self.known is None:
            return False
        question = self.question.strip()  # as the API saves it
        return any(m.role == "user" and m.text == question for m in chat.messages[self.known :])


def show_question(question: str) -> ReplyPlace:
    """A question at the end of the chat, and the place for what comes of it."""
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        return ReplyPlace()


def show_refused(chat: Chat | None) -> None:
    """The last question, if the API has not taken it. It is in no chat, so it would be gone with
    the next run, which may come by itself, before anybody has read the reason."""
    kept: list[Refused] = st.session_state.get("refused", [])
    if chat is not None and any(refused.is_in(chat) for refused in kept):
        kept.clear()  # the API has it after all
    for refused in kept:
        show_question(refused.question).fail(refused.reason)


def ask(client: ApiClient, question: str, chat: Chat | None, unfinished: Unfinished) -> None:
    # This takes the place of the question that was refused before. The list is in the session
    # from the beginning, and a refusal is only added to it: when the person has clicked elsewhere
    # meanwhile, Streamlit stops this run wherever it draws something or writes to the session.
    refused: list[Refused] = []
    st.session_state["refused"] = refused
    known = len(chat.messages) if chat else None if "chat_id" in st.session_state else 0
    reply = show_question(question)
    reply.say(WAIT_MESSAGE)
    try:
        if "chat_id" not in st.session_state:
            st.session_state["chat_id"] = client.new_chat()
        chat_id = st.session_state["chat_id"]
        # Closed also when Streamlit stops this run: then the API stops the answer.
        with closing(client.ask(chat_id, question)) as events:
            follow(events, reply, lambda: look_again(client, chat_id, unfinished))
    except ApiError as error:
        if error.status == UNAUTHORIZED:
            end_session(SIGNED_OUT_NOTICE)
        if not isinstance(error, AnswerFailed):
            refused.append(Refused(question, str(error), known))
        reply.fail(str(error))


def follow(events: Iterator[Event], reply: ReplyPlace, between: Callable[[], None]) -> None:
    """Draw the answer while it is written. Every event touches the screen (see the top of this
    file). ``between`` is called every few seconds."""
    text, state = "", WAIT_MESSAGE
    drawn = looked = time.monotonic()
    for event in events:
        if isinstance(event, Answer):
            reply.show(event.text, event.citations)
            return
        if isinstance(event, Words):
            text, state = text + event.text, ""
        else:
            state = state_after(event, state)
        now = time.monotonic()
        if text and now - drawn >= REDRAW_SECONDS:
            reply.draw(text)
            drawn = now
        reply.say(state)
        if now - looked >= LOOK_AGAIN_SECONDS:
            between()
            looked = now


def state_after(event: Event, state: str) -> str:
    """What is going on after this event, in words."""
    if isinstance(event, ToolUse):
        return TOOLS.get(event.name, WORKING) if event.state == "started" else TOOL_FINISHED
    if isinstance(event, Waiting):
        unit = "second" if event.seconds == 1 else "seconds"
        return f"The language model's limit is reached. Going on in {event.seconds} {unit}."
    if isinstance(event, Progress):
        return f"{event.note} ({event.percent}%)"
    return state


def look_again(client: ApiClient, chat_id: str, unfinished: Unfinished) -> None:
    """Draw the replies that were still being answered and have ended meanwhile. An earlier
    question of this screen is one of them: asking the next one has just stopped it."""
    if not unfinished:
        return
    try:
        messages = client.chat(chat_id).messages
    except ApiError:
        return  # what is wrong shows at the question that is being answered
    for message in messages:
        if message.id in unfinished and message.status != "pending":
            unfinished.pop(message.id).show_saved(message)


def wait_for(client: ApiClient, chat_id: str, unfinished: set[str]) -> None:
    """Streamlit runs this function alone, again and again, while a reply on the screen says that
    it is still being answered. When it has ended, a whole run draws it."""
    try:
        messages = client.chat(chat_id).messages
    except ApiError as error:
        ended = error.status in (NOT_FOUND, UNAUTHORIZED)  # a whole run says what that means
    else:
        ended = any(m.id in unfinished and m.status != "pending" for m in messages)
    if ended:
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Research Assistant", page_icon=None)
    st.title("Research Assistant")
    st.caption("Ask questions about your own documents. Each answer names the pages it uses.")
    check_sign_in()
    hint_place = st.empty()  # above the chat, so what is added below it never moves it
    sign_in_place = st.empty()  # the form, or nothing: the same place in every run
    chat_problem_place = st.empty()
    token = st.session_state.get("token")
    if token is None:
        sign_in_form(sign_in_place)
        return
    client = ApiClient(API_URL, token)
    documents = sidebar(client)
    if documents == []:
        hint_place.info("Add a document in the sidebar first, then ask about it.")
    chat = read_chat(client, chat_problem_place)
    unfinished = show_chat(chat) if chat is not None else {}
    question = st.chat_input("Ask about your documents")
    if question:
        ask(client, question, chat, unfinished)
    else:
        show_refused(chat)
    if chat is not None and unfinished:
        st.fragment(run_every=LOOK_AGAIN_SECONDS)(wait_for)(client, chat.id, set(unfinished))


main()
