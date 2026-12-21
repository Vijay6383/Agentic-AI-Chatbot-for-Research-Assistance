"""The screen: add documents, see them, ask questions and read answers with their pages.

Run it with ``streamlit run ui/app.py``. It talks only to the web API (``API_URL``).
"""

import os
import re

import streamlit as st
from api_client import Answer, ApiClient, ApiError, Citation, Document

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
WAIT_MESSAGE = (
    "Working on it. The first answer from a local language model can take over a minute, "
    "because the model has to be loaded first."
)

_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")
_AUTOLINK = re.compile(r"(?i)(?:https?|ftp)(?=:)|www(?=\.)|(?<=\w)(?=@)")


def plain(text: str) -> str:
    """Text that Markdown shows exactly as written.

    Until answers are cleaned by the server (Task 13), nothing that comes from a document or
    a model may become an image, a link or a heading: an image address can carry data out of
    the page as soon as it is displayed. Every punctuation mark is escaped, so none can.
    The page also turns a bare address into a link by itself, so an invisible zero-width space
    is put inside each address, e-mail address and "www." where the page looks for it.
    """
    text = _AUTOLINK.sub(lambda match: match.group(0) + "\u200b", text)
    return _PUNCTUATION.sub(r"\\\1", text).replace("\n", "  \n")


def pages(citation: Citation) -> str:
    start, end = citation.page_start, citation.page_end
    if start is None:
        return "no page"
    if end is None or end == start:
        return f"page {start}"
    return f"pages {start}-{end}"


def show_error(message: str) -> None:
    st.error(plain(message))


def show_citations(citations: list[Citation]) -> None:
    for citation in citations:
        source = citation.filename or "a document"
        st.markdown(plain(f"[{citation.marker}] {source}, {pages(citation)}"))
        if citation.excerpt:
            with st.expander("Show the passage"):
                st.markdown(plain(citation.excerpt))


def show_document(document: Document) -> None:
    if document.status == "ready":
        detail = "ready" if document.page_count is None else f"{document.page_count} pages, ready"
    elif document.status == "failed":
        detail = f"failed: {document.error or 'it could not be read'}"
    else:
        detail = document.status
    st.markdown(plain(f"{document.filename}\n{detail}"))


def add_document(client: ApiClient) -> None:
    """The sidebar: choose a file and send it."""
    uploaded = st.file_uploader(
        "Add a document",
        key=f"upload-{st.session_state.setdefault('uploads', 0)}",
        help="A PDF with text in it, a Markdown file or a plain text file. Up to 50 MB.",
    )
    if uploaded is None or not st.button("Add to my documents"):
        return
    with st.spinner("Reading the file…"):
        try:
            document = client.upload(uploaded.name, uploaded.getvalue())
        except ApiError as error:
            show_error(str(error))
            return
    if document.status == "failed":
        show_error(f"{document.filename} could not be used: {document.error}")
    else:
        st.session_state["uploads"] += 1  # an empty file chooser next time
        st.session_state["notice"] = f"Added {document.filename}."
        st.rerun()


def sidebar(client: ApiClient) -> list[Document] | None:
    """Everything in the sidebar. The documents, or None when they could not be listed."""
    with st.sidebar:
        st.header("Your documents")
        add_document(client)
        notice = st.session_state.pop("notice", None)
        if notice:
            st.success(plain(notice))
        try:
            documents = client.documents()
        except ApiError as error:
            show_error(str(error))
            return None
        if not documents:
            st.write("No documents yet.")
        for document in documents:
            show_document(document)
        return documents


def show_history(messages: list[tuple[str, str, list[Citation]]]) -> None:
    for role, text, citations in messages:
        with st.chat_message("user" if role == "user" else "assistant"):
            if role == "error":
                show_error(text)
            else:
                st.markdown(plain(text))
                show_citations(citations)


def ask(client: ApiClient, question: str) -> None:
    messages: list[tuple[str, str, list[Citation]]] = st.session_state["messages"]
    messages.append(("user", question, []))
    with st.chat_message("user"):
        st.markdown(plain(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner(WAIT_MESSAGE):
                answer: Answer = client.ask(question, chat_id=st.session_state.get("chat_id"))
        except ApiError as error:
            show_error(str(error))
            messages.append(("error", str(error), []))  # still there after the next question
            return
        st.session_state["chat_id"] = answer.chat_id
        st.markdown(plain(answer.text))
        show_citations(answer.citations)
    messages.append(("assistant", answer.text, answer.citations))


def main() -> None:
    st.set_page_config(page_title="Research Assistant", page_icon=None)
    st.title("Research Assistant")
    st.caption("Ask questions about your own documents. Each answer names the pages it uses.")
    st.session_state.setdefault("messages", [])
    client = ApiClient(API_URL)
    documents = sidebar(client)
    show_history(st.session_state["messages"])
    if documents == []:
        st.info("Add a document in the sidebar first, then ask about it.")
    question = st.chat_input("Ask about your documents")
    if question:
        ask(client, question)


main()
