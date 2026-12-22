"""The worker and a reading that takes minutes: a stop, a lost job or a deleted document ends the
child at once and the job is dealt with as before; the bar goes forward only; and a real upload
is read with Docling and stored. The hard cases use a real child that is stopped in the middle
(``reader_child_stub.py``), and wait for what they stage, never for a fixed time."""

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from reading_support import (
    FIXTURES,
    read_pids,
    record_modes,
    use_stub,
    wait_until,
    wait_until_gone,
)
from sqlalchemy import update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from test_job_worker import take_over
from test_jobs import chunk_count, job_of, make_service, new_document, reload

from research_assistant.config import get_settings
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
    modes = record_modes(monkeypatch)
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
    assert modes == ["probe", "docling"]  # no plain reader was started after the stop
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
    modes = record_modes(monkeypatch)
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    thread = run_in_thread(services, heartbeat_seconds=0.05)
    wait_until(reading_has_started(pid_file, db, document), "the reading to be under way")
    take_over(db, document)  # its lease ran out, and another worker has the job
    thread.join(GRACE)
    assert not thread.is_alive()
    assert modes == ["probe", "docling"]  # no plain reader was started after the stop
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
    modes = record_modes(monkeypatch)
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    thread = run_in_thread(services)
    wait_until(reading_has_started(pid_file, db, document), "the reading to be under way")
    make_service().delete(user.id, document.id)  # the person deletes it while it is read
    thread.join(GRACE)
    assert not thread.is_alive()
    assert modes == ["probe", "docling"]  # no plain reader was started after the stop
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


# ---- the database is away for a few looks during a reading ------------------------------------


@real_reading
def test_a_database_that_is_away_for_a_few_looks_does_not_end_a_reading(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """A reading takes minutes and needs the database at its end only: its restart for a moment
    must not cost the tables (nor, here, the reading by Docling) of the document."""
    pid_file = tmp_path / "pids"
    use_stub(monkeypatch, "tick", pid_file)
    go = pid_file.with_name("go")
    away = OperationalError("select 1", {}, Exception("connection refused"))
    looks: list[int] = []
    real_look = handlers._document_is_gone_or_deleting

    def look(document_id: Any) -> bool:
        looks.append(1)
        if len(looks) <= 3:
            if len(looks) == 3:
                go.write_text("go")  # Postgres is back from now on
            raise away
        return real_look(document_id)

    beats: list[int] = []
    real_beat = queue.heartbeat

    def beat(session: Session, job: Any) -> None:
        if threading.current_thread().name.startswith("job-") and not beats:
            beats.append(1)
            raise away  # saving the first progress fails too
        real_beat(session, job)

    monkeypatch.setattr(handlers, "_document_is_gone_or_deleting", look)
    monkeypatch.setattr(handlers, "LOOK_AT_DOCUMENT_EVERY", 0.0)
    monkeypatch.setattr(queue, "heartbeat", beat)
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    with caplog.at_level("INFO"):
        run_next(services)
    assert beats and len(looks) >= 4
    ready = reload(db, document)
    assert (ready.status, ready.reader, ready.note, ready.progress) == (
        "ready",
        "docling",
        None,
        100,
    )
    assert ready.parsed is not None and ready.parsed["blocks"][0]["text"] == "Read by Docling."
    said = [r for r in caplog.records if "database" in r.getMessage().lower()]
    assert len(said) == 1  # once for the reading, not each second
    assert job_of(db, document).status == "done"


# ---- a real worker process that is stopped in the middle of a reading ---------------------------

READING_WORKER = """
import os, signal, sys
from pathlib import Path
sys.path.insert(0, os.environ["TESTS_FOLDER"])
from reading_support import stub_command
from research_assistant.jobs import worker
from research_assistant.parsing import reader

reader.CHILD_COMMAND = stub_command("slow", Path(os.environ["PID_FILE"]))
real = worker.stop_on_signals

def stop_on_signals(stop):
    real(stop)
    if sys.platform == "win32":  # a console break is the one gentle stop that Windows has
        signal.signal(signal.SIGBREAK, lambda number, frame: stop.set())

worker.stop_on_signals = stop_on_signals
worker.main()
"""


@real_reading
def test_a_real_worker_that_is_stopped_during_a_reading_leaves_no_child_and_no_folder(
    db: Session,
    make_user: Callable[..., User],
    two_page_pdf_bytes: bytes,
    tmp_path: Path,
):
    settings = get_settings()
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    pid_file, temp = tmp_path / "pids", tmp_path / "temp"
    temp.mkdir()
    environment = {
        **os.environ,
        "APP_ENV": "test",
        "DATABASE_URL": settings.database_url,
        "QDRANT_URL": settings.qdrant_url,
        "QDRANT_PREFIX": settings.qdrant_prefix,
        "FILES_DIR": str(settings.files_dir),
        "MODELS_DIR": str(settings.models_dir),
        "PID_FILE": str(pid_file),
        "TESTS_FOLDER": str(Path(__file__).parents[1]),
        "TMP": str(temp), "TEMP": str(temp), "TMPDIR": str(temp),
    }  # fmt: skip
    log = tmp_path / "worker.log"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0  # type: ignore[attr-defined,unused-ignore]
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-c", READING_WORKER],
            env=environment,
            cwd=Path(__file__).parents[2],
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
    try:
        wait_until(
            lambda: (
                process.poll() is not None or (pid_file.exists() and len(read_pids(pid_file)) == 2)
            ),
            "the worker to be in the middle of a reading",
            seconds=180,
        )
        assert process.poll() is None, log.read_text(errors="replace")
        stopped = time.monotonic()
        if sys.platform == "win32":
            process.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined,unused-ignore]
        else:
            process.send_signal(signal.SIGTERM)
        assert process.wait(GRACE) == 0, log.read_text(errors="replace")
        assert time.monotonic() - stopped < GRACE  # what Compose allows before it kills
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(GRACE)
    wait_until_gone(pid_file)  # the child, and what it started
    assert [p.name for p in temp.iterdir() if p.name.startswith("reading-")] == []
    job = job_of(db, document)
    assert (job.status, queue.attempts_used(job)) == ("queued", 0)  # given back
