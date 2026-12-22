"""The worker and a reading that takes minutes: a stop, a lost job or a deleted document ends the
child at once and the job is dealt with as before; the bar goes forward only; and a real upload
is read with Docling and stored. The hard cases use a real child that is stopped in the middle
(``reader_child_stub.py``), and wait for what they stage, never for a fixed time."""

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from reading_support import FIXTURES, read_pids, use_stub, wait_until, wait_until_gone
from sqlalchemy import update
from sqlalchemy.orm import Session
from test_job_worker import take_over
from test_jobs import chunk_count, job_of, make_service, new_document, reload

from research_assistant.db.models import Document, User
from research_assistant.db.session import session_scope
from research_assistant.jobs import handlers, queue
from research_assistant.jobs.handlers import Services
from research_assistant.jobs.worker import run_next

pytest.importorskip("psutil")
real_reading = pytest.mark.real_reading  # the tests that need the child, and not the stand-in

GRACE = 10  # seconds that Compose allows a worker to stop (stop_grace_period)


def run_in_thread(
    services: Services, stop: threading.Event | None = None, **options: Any
) -> threading.Thread:
    thread = threading.Thread(target=lambda: run_next(services, stop, **options))
    thread.start()
    return thread


def reading_has_started(pid_file: Path, db: Session, document: Document) -> Callable[[], bool]:
    """The child is running, and has said it is at 10 percent (the stub does)."""
    return lambda: (
        pid_file.exists()
        and len(read_pids(pid_file)) == 2
        and reload(db, document).progress >= handlers.PROGRESS_STARTED + 6
    )


@real_reading
def test_a_stop_in_the_middle_of_a_reading_gives_the_job_back_within_the_grace_period(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
    tmp_path: Path,
):
    pid_file = tmp_path / "pids"
    use_stub(monkeypatch, "slow", pid_file)
    heartbeats: list[int] = []
    real_heartbeat = queue.heartbeat
    monkeypatch.setattr(
        queue, "heartbeat", lambda *a, **k: (heartbeats.append(1), real_heartbeat(*a, **k))[1]
    )
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    stop = threading.Event()
    thread = run_in_thread(services, stop)
    wait_until(reading_has_started(pid_file, db, document), "the reading to be under way")
    assert heartbeats  # the lease is extended with the progress of the reading

    stopped = time.monotonic()
    stop.set()
    thread.join(GRACE)
    assert not thread.is_alive() and time.monotonic() - stopped < GRACE
    job = job_of(db, document)
    assert (job.status, job.gave_back) == ("queued", 1)  # given back, no attempt used up
    assert queue.attempts_used(job) == 0
    assert reload(db, document).status == "processing"
    wait_until_gone(pid_file)  # the child, and the process it started


@real_reading
def test_a_run_that_lost_its_job_during_the_reading_ends_the_child_and_changes_nothing(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
    tmp_path: Path,
):
    pid_file = tmp_path / "pids"
    use_stub(monkeypatch, "slow", pid_file)
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    thread = run_in_thread(services, heartbeat_seconds=0.05)
    wait_until(reading_has_started(pid_file, db, document), "the reading to be under way")
    take_over(db, document)  # its lease ran out, and another worker has the job
    thread.join(GRACE)
    assert not thread.is_alive()
    wait_until_gone(pid_file)
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("running", 2)  # the new owner's, untouched
    assert reload(db, document).status == "processing" and chunk_count(db) == 0


@real_reading
def test_a_document_deleted_during_the_reading_ends_the_child_and_the_job(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
    tmp_path: Path,
):
    pid_file = tmp_path / "pids"
    use_stub(monkeypatch, "slow", pid_file)
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    thread = run_in_thread(services)
    wait_until(reading_has_started(pid_file, db, document), "the reading to be under way")
    make_service().delete(user.id, document.id)  # the person deletes it while it is read
    thread.join(GRACE)
    assert not thread.is_alive()
    wait_until_gone(pid_file)
    assert job_of(db, document).status == "done"  # nothing more to do for this document
    assert not services.store.path(document.id).exists()  # and what the run had is removed
    assert chunk_count(db) == 0


def test_a_scanned_pdf_fails_for_good_with_its_message(
    db: Session, make_user: Callable[..., User], services: Services
):
    document = new_document(make_user(), (FIXTURES / "scanned.pdf").read_bytes(), "scan.pdf")
    run_next(services)
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("failed", 1)  # not tried again: it cannot work
    failed = reload(db, document)
    assert failed.status == "failed"
    assert failed.error == "This PDF is scanned, so it has no readable text."


def test_a_password_protected_pdf_says_what_to_do(
    db: Session, make_user: Callable[..., User], services: Services
):
    document = new_document(make_user(), (FIXTURES / "protected.pdf").read_bytes(), "locked.pdf")
    run_next(services)
    assert reload(db, document).error == (
        "This PDF is password-protected. Remove the password and upload it again."
    )


# ---- the bar ------------------------------------------------------------------------------------


def test_the_bar_only_goes_forward_and_reading_has_most_of_it(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    shown: list[int] = []
    real = handlers._set_progress

    def recording(job: Any, percent: int) -> bool:
        shown.append(percent)
        return real(job, percent)

    monkeypatch.setattr(handlers, "_set_progress", recording)
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    run_next(services)
    assert reload(db, document).progress == 100
    assert shown == sorted(shown) and shown[-1] == handlers.PROGRESS_EMBEDDED
    assert handlers.PROGRESS_READ - handlers.PROGRESS_STARTED >= 60  # the share of the reading
    assert handlers.PROGRESS_STARTED < handlers.PROGRESS_READ < handlers.PROGRESS_CHUNKED
    assert handlers.PROGRESS_CHUNKED < handlers.PROGRESS_EMBEDDED < 100


def test_a_lower_value_never_lowers_what_is_shown(
    db: Session, make_user: Callable[..., User], services: Services
):
    document = new_document(make_user())
    with session_scope() as session:
        job = queue.claim(session)
    assert job is not None
    db.execute(update(Document).values(status="processing", progress=60))
    db.commit()
    assert handlers._set_progress(job, 10) is True
    assert reload(db, document).progress == 60
    assert handlers._set_progress(job, 80) is True
    assert reload(db, document).progress == 80


# ---- a real upload, read with Docling, stored ---------------------------------------------------


@real_reading
def test_a_real_pdf_is_read_with_docling_and_what_is_stored_is_the_reading(
    db: Session, make_user: Callable[..., User], services: Services
):
    document = new_document(make_user(), (FIXTURES / "tables.pdf").read_bytes(), "tables.pdf")
    run_next(services)
    ready = reload(db, document)
    assert (ready.status, ready.progress, ready.error, ready.note) == ("ready", 100, None, None)
    assert (ready.reader, ready.page_count) == ("docling", 2)
    assert chunk_count(db) > 0
    assert ready.parsed is not None
    tables = [b["table"] for b in ready.parsed["blocks"] if b["kind"] == "table"]
    assert tables[0]["header"] == ["Region", "Q1", "Q2", "Total"]
    assert tables[0]["rows"][3] == ["West", "87", "92", "179"]
    assert tables[0]["caption"] == "Table 1: Sales by region"
    assert tables[1]["rows"][5] == ["Farid Haddad", "Engineer", "Platform", "5"]


@real_reading
@pytest.mark.parametrize("name", ["tables.docx", "tables.md"])
def test_a_real_word_or_markdown_file_is_read_with_docling_and_stored(
    db: Session, make_user: Callable[..., User], services: Services, name: str
):
    document = new_document(make_user(), (FIXTURES / name).read_bytes(), name)
    run_next(services)
    ready = reload(db, document)
    assert (ready.status, ready.progress, ready.error, ready.note) == ("ready", 100, None, None)
    assert (ready.reader, ready.page_count) == ("docling", None)  # these have no pages
    assert chunk_count(db) > 0 and ready.parsed is not None
    tables = [b["table"] for b in ready.parsed["blocks"] if b["kind"] == "table"]
    assert [t["header"] for t in tables] == [
        ["Region", "Q1", "Q2", "Total"],
        ["Name", "Role", "Team", "Years"],
    ]
    assert tables[0]["rows"][3] == ["West", "87", "92", "179"]
