"""The screen: sign in, add documents, see them, ask questions and read answers with their pages.

Run it with ``streamlit run ui/app.py``. It talks only to the web API (``API_URL``).

The sign-in token lives in Streamlit's session state and nowhere else, so refreshing the page
signs the person out. Signing out, signing in as someone else and a 401 from the API all clear
the whole session state, so nothing of the earlier person (documents, chat, notices) is left.

Text that comes from a document, a question or a model is always shown with ``st.text``, which
does no Markdown at all: an image address in an answer can carry data out of the page as soon as
it is displayed, and Markdown would also change the text a person reads to check a citation.

Every place that comes and goes (a notice, a button, a hint) is an ``st.empty()`` made on every
run. While a slow question is answered, Streamlit keeps the elements of the last run that the
new run has not reached; a fixed place keeps them from moving and from showing twice.
"""

import os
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


def show_error(message: str) -> None:
    """A red-edged box with the message as plain text (``st.error`` would read Markdown)."""
    with st.container(border=True):
        st.text(f"Error: {message}")


def show_citations(citations: list[Citation]) -> None:
    for citation in citations:
        source = citation.filename or "a document"
        st.text(f"[{citation.marker}] {source}{pages(citation)}")
        if citation.excerpt:
            with st.expander("Show the passage"):
                st.text(citation.excerpt)


def describe(document: Document) -> str:
    if document.status == "ready":
        if document.page_count is None:
            return "ready"
        unit = "page" if document.page_count == 1 else "pages"
        return f"{document.page_count} {unit}, ready"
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
        with problem_place.container(), st.spinner("Reading the file…"):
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
        if not documents:
            st.text("No documents yet.")
        for document in documents:
            st.text(f"{document.filename}\n{describe(document)}")
        return documents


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
