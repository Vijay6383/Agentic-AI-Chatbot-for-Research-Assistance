"""Start the whole app, upload a two-page PDF, ask a question, and get a cited answer.

uv run pytest tests/smoke --compose
"""

from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess

import httpx
import pytest
from api_client import Answer, ApiClient, Document, Words
from smoke_support import wait_until

READY_TIMEOUT_SECONDS = 600  # a cold worker loads the embedding and Docling's models first


def wait_until_ready(api: ApiClient, uploaded: Document) -> Document:
    """Wait for the worker (a service of its own). A document that is not ready says why, in the
    words of the failure: its status, its message and its note."""
    document = wait_until(
        lambda: next(d for d in api.documents() if d.id == uploaded.id),
        lambda d: d.status in ("ready", "failed"),
        "the worker making the document ready",
        timeout=READY_TIMEOUT_SECONDS,
    )
    assert document.status == "ready", f"status {document.status}: {document.error}"
    # With no note the file was read by Docling: when its package or models are missing from the
    # worker's image, a PDF is read by the plain reader instead and says "Tables may be incomplete."
    assert document.note is None, f"read without Docling: {document.note}"
    return document


def ask(api: ApiClient, question: str) -> Answer:
    """Ask in a new chat, over the stream. The answer that ends it must also be saved."""
    chat_id = api.new_chat()
    *events, answer = api.ask(chat_id, question)
    assert isinstance(answer, Answer) and any(isinstance(event, Words) for event in events)
    saved = api.chat(chat_id).messages[-1]
    assert (saved.id, saved.status, saved.text) == (answer.message_id, "done", answer.text)
    return answer


def test_the_app_starts_and_every_service_that_matters_is_ready(api_address: str):
    health = httpx.get(f"{api_address}/health/ready", timeout=10).json()
    assert health["ready"] is True
    assert health["checks"]["postgres"]["ok"] and health["checks"]["qdrant"]["ok"]
    assert health["checks"]["model"]["ok"]  # the scripted model


def test_a_question_about_page_two_is_answered_with_a_citation_on_page_two(
    api: ApiClient, two_page_pdf_bytes: bytes
):
    uploaded = api.upload("paper.pdf", two_page_pdf_bytes)
    assert uploaded.status in ("queued", "processing")  # the worker does the rest
    document = wait_until_ready(api, uploaded)
    assert document.page_count == 2

    answer = ask(api, "What dropout rate was used?")

    assert answer.text == "The documents answer this question [1]."  # the scripted model
    [citation] = answer.citations
    assert citation.filename == "paper.pdf"
    assert (citation.page_start, citation.page_end) == (2, 2)
    assert "dropout rate of 0.1" in (citation.excerpt or "")


def test_a_word_file_with_a_table_is_read_by_the_worker_with_docling(api: ApiClient):
    """A Word file has no reader but Docling (a PDF has the plain reader as a fallback), so this is
    the proof that Docling and its models work in the image of the worker."""
    data = (Path(__file__).parents[1] / "fixtures" / "documents" / "tables.docx").read_bytes()
    document = wait_until_ready(api, api.upload("tables.docx", data))
    assert document.filename == "tables.docx" and document.page_count is None


def test_a_pdf_without_embedded_fonts_keeps_its_footnotes(api: ApiClient):
    """The worker draws such a page with its own fonts to find the headings and footnotes: with no
    fonts in its image they are lost, without a word."""
    data = (Path(__file__).parents[1] / "fixtures" / "documents" / "footnotes.pdf").read_bytes()
    wait_until_ready(api, api.upload("footnotes.pdf", data))

    [citation] = ask(api, "In what currency does the southern region report?").citations

    assert citation.filename == "footnotes.pdf"
    excerpt = " ".join((citation.excerpt or "").split())
    assert "The southern region reports in another currency" in excerpt


def test_the_screen_is_up_and_can_reach_the_api(
    screen_address: str | None, compose_in_project: Callable[..., CompletedProcess[str]]
):
    if screen_address is None:
        pytest.skip("Only the API was started (SMOKE_API_URL); there is no screen to look at.")
    assert httpx.get(f"{screen_address}/_stcore/health", timeout=10).text == "ok"
    # From inside the screen's container, by the name the screen uses: the same address as API_URL.
    probe = (
        "import urllib.request; "
        "print(urllib.request.urlopen('http://api:8000/health/ready', timeout=10).status)"
    )
    reached = compose_in_project("exec", "-T", "ui", "python", "-c", probe)
    assert reached.stdout.strip() == "200", reached.stdout + reached.stderr
