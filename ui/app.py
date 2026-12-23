"""The screen: sign in, add documents, see them, ask questions and read answers with their pages.

Run it with ``streamlit run ui/app.py``. It talks only to the web API (``API_URL``).

The sign-in token lives in Streamlit's session state and nowhere else, so refreshing the page
signs the person out. Signing out, signing in as someone else and a 401 from the API all clear
the whole session state, so nothing of the earlier person (documents, chat, notices) is left.

Text that comes from a document, a question or a model is always shown with ``st.text``, which
does no Markdown at all: an image address in an answer can carry data out of the page as soon as
it is displayed, and Markdown would also change the text a person reads to check a citation. The
one exception is the passage of a table, which is drawn as a table: an HTML table of our own tags
(``st.html``), with every cell escaped, so no cell can become a link, an image or HTML.

Every place that comes and goes (a notice, a button, a hint) is an ``st.empty()`` made on every
run. While a slow question is answered, Streamlit keeps the elements of the last run that the
new run has not reached; a fixed place keeps them from moving and from showing twice.
"""

import os
import re
from collections.abc import Callable
from html import escape
from typing import NoReturn

import streamlit as st
from api_client import Answer, ApiClient, ApiError, Citation, Document
from streamlit.delta_generator import DeltaGenerator

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
WAIT_MESSAGE = (
    "Working on it. The first answer from a local language model can take over a minute, "
    "because the model has to be loaded first."
)

Message = tuple[str, str, list[Citation]]  # role ("user", "assistant" or "error"), text, sources


SIGNED_OUT_NOTICE = "Your sign-in has ended. Sign in again."
UNAUTHORIZED = 401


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
        address = f", {citation.url}" if citation.url else ""
        st.text(f"[{citation.marker}] {source}{place(citation)}{address}")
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


def show_history(messages: list[Message]) -> None:
    for role, text, citations in messages:
        with st.chat_message("user" if role == "user" else "assistant"):
            if role == "error":
                show_error(text)
            else:
                st.text(text)
                show_citations(citations)


def ask(client: ApiClient, question: str) -> None:
    messages: list[Message] = st.session_state["messages"]
    messages.append(("user", question, []))
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner(WAIT_MESSAGE):
                answer: Answer = client.ask(question, chat_id=st.session_state.get("chat_id"))
        except ApiError as error:
            if error.status == UNAUTHORIZED:
                end_session(SIGNED_OUT_NOTICE)
            show_error(str(error))
            messages.append(("error", str(error), []))  # still there after the next question
            return
        st.session_state["chat_id"] = answer.chat_id
        st.text(answer.text)
        show_citations(answer.citations)
    messages.append(("assistant", answer.text, answer.citations))


def main() -> None:
    st.set_page_config(page_title="Research Assistant", page_icon=None)
    st.title("Research Assistant")
    st.caption("Ask questions about your own documents. Each answer names the pages it uses.")
    check_sign_in()
    hint_place = st.empty()  # above the chat, so what is added below it never moves it
    sign_in_place = st.empty()  # the form, or nothing: the same place in every run
    token = st.session_state.get("token")
    if token is None:
        sign_in_form(sign_in_place)
        return
    st.session_state.setdefault("messages", [])
    client = ApiClient(API_URL, token)
    documents = sidebar(client)
    if documents == []:
        hint_place.info("Add a document in the sidebar first, then ask about it.")
    show_history(st.session_state["messages"])
    question = st.chat_input("Ask about your documents")
    if question:
        ask(client, question)


main()
