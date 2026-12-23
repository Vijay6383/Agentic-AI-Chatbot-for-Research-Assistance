"""The worker: who owns a job, stopping, the side thread that keeps the lease, waiting for
services that are away, and a real worker process that is killed in the middle of a job."""

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException
from service_support import FrozenTime, waiting_for_a_lock
from sqlalchemy import select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from test_jobs import (
    chunk_count,
    job_of,
    make_service,
    new_document,
    points,
    reload,
)

from research_assistant.chunking.fixed import chunk_fixed
from research_assistant.config import get_settings
from research_assistant.db.models import Document, Job, JobKind, User
from research_assistant.db.session import get_engine, session_scope
from research_assistant.jobs import handlers, queue, worker
from research_assistant.jobs.handlers import HANDLERS, JobHandler, Run, Services
from research_assistant.jobs.worker import run_next
from research_assistant.parsing.plain_reader import read_plain
from research_assistant.search.index import ChunkIndex

WAIT = 30  # the longest a test waits for something it has staged to happen
START_WAIT = 180  # a worker process that imports the program and loads the model, on a slow machine


def wait_for(condition: Callable[[], bool], what: str, limit: float = WAIT) -> None:
    """Wait for the thing itself, with a deadline. Nothing here sleeps for a fixed time."""
    deadline = time.monotonic() + limit
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def join_job_threads() -> None:
    for thread in threading.enumerate():
        if thread.name.startswith("job-"):
            thread.join(WAIT)
            assert not thread.is_alive()


def take_over(db: Session, document: Document) -> Job:
    """Another worker claims the job after its lease has run out (the first one looks dead).
    The lease is cut short and the job claimed in one transaction, so that a heartbeat of the
    first run cannot extend it in between."""
    ran_out = queue.now() - timedelta(seconds=1)
    with session_scope() as other:
        other.execute(update(Job).where(Job.document_id == document.id).values(lease_until=ran_out))
        job = queue.claim(other)
    assert job is not None
    return job


class Block:
    """Holds the step ``ChunkIndex.add`` at the point where a test wants to change the world."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.inside = threading.Event()  # the step has started
        self.go = threading.Event()  # the test lets it finish
        self.calls = 0
        real_add = ChunkIndex.add

        def add_after_blocking(index: ChunkIndex, **kwargs: Any) -> None:
            self.calls += 1
            self.inside.set()
            assert self.go.wait(WAIT)
            real_add(index, **kwargs)

        monkeypatch.setattr(ChunkIndex, "add", add_after_blocking)

    def run_in_thread(
        self,
        services: Services,
        stop: threading.Event | None = None,
        *,
        beat: float = 0.01,
    ) -> threading.Thread:
        """``beat`` is how often the run's lease is extended. In production it is 60 s, so a run
        that lost its job is told by the beat only much later: with a long ``beat`` the checks
        in the handlers are what protects the data, and the test shows it."""
        thread = threading.Thread(target=lambda: run_next(services, stop, heartbeat_seconds=beat))
        thread.start()
        assert self.inside.wait(WAIT)
        return thread


# ---- who owns a job ---------------------------------------------------------------------------


def test_a_run_that_lost_its_job_changes_nothing_and_removes_nothing(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: Any,
    monkeypatch: pytest.MonkeyPatch,
    frozen_time: FrozenTime,
    two_page_pdf_bytes: bytes,
):
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    block = Block(monkeypatch)
    removed: list[Any] = []
    real_remove = ChunkIndex.remove_document
    monkeypatch.setattr(
        ChunkIndex, "remove_document", lambda self, i: (removed.append(i), real_remove(self, i))
    )
    thread = block.run_in_thread(services, beat=3600)  # attempt 1 is embedding ...
    frozen_time.advance(queue.LEASE_SECONDS + 1)
    new_owner = take_over(db, document)  # ... and its lease has run out: attempt 2 owns the job
    assert new_owner.attempts == 2
    block.go.set()
    thread.join(WAIT)
    join_job_threads()

    assert removed == []  # the old run removed nothing: the new run writes the same IDs
    ready = reload(db, document)
    assert ready.status == "processing"  # and it did not make the document ready
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("running", 2)  # the new owner's job, untouched
    assert points(qdrant, index, document) > 0  # what the old run wrote is for the new run


def test_the_old_owner_cannot_change_a_job_that_was_claimed_again(
    db: Session, make_user: Callable[..., User], frozen_time: FrozenTime
):
    document = new_document(make_user())
    with session_scope() as one:
        old = queue.claim(one)
    assert old is not None
    frozen_time.advance(queue.LEASE_SECONDS + 1)
    new = take_over(db, document)
    for action in (
        lambda s: queue.heartbeat(s, old),
        lambda s: queue.finish(s, old),
        lambda s: queue.give_back(s, old),
        lambda s: queue.fail(s, old, "x", permanent=True),
        lambda s: queue.require_owner(s, old),
    ):
        with session_scope() as session, pytest.raises(queue.LostJob):
            action(session)
    row = job_of(db, document)
    assert (row.status, row.attempts, row.error) == ("running", new.attempts, None)
    with session_scope() as session:
        queue.finish(session, new)  # the owner still can
    assert job_of(db, document).status == "done"


# ---- stopping ---------------------------------------------------------------------------------


def test_stopping_gives_the_job_back_without_using_up_an_attempt_even_in_a_step_that_cannot_stop(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    document = new_document(make_user(), two_page_pdf_bytes, "paper.pdf")
    block = Block(monkeypatch)
    stop = threading.Event()
    thread = block.run_in_thread(services, stop)  # in the middle of embedding
    stop.set()
    thread.join(WAIT)  # the worker did not wait for the embedding step to end
    assert not thread.is_alive() and not block.go.is_set()
    job = job_of(db, document)
    assert (job.status, job.attempts, job.gave_back) == ("queued", 1, 1)
    assert queue.attempts_used(job) == 0

    block.go.set()  # the old run wakes up ...
    join_job_threads()
    assert reload(db, document).status == "processing"  # ... and changes nothing
    assert job_of(db, document).status == "queued"

    # The next worker takes it: its attempt is the first that counts, but not the same number.
    with session_scope() as session:
        again = queue.claim(session)
    assert again is not None and (again.attempts, queue.attempts_used(again)) == (2, 1)


def test_stopping_between_two_steps_gives_the_job_back_too(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    document = new_document(make_user())
    stop = threading.Event()
    real_add = ChunkIndex.add

    def add_then_stop(index: ChunkIndex, **kwargs: Any) -> None:
        real_add(index, **kwargs)
        stop.set()  # a stop request arrives while this step is nearly done

    monkeypatch.setattr(ChunkIndex, "add", add_then_stop)
    run_next(services, stop)
    job = job_of(db, document)
    assert (job.status, job.gave_back) == ("queued", 1)
    assert reload(db, document).status == "processing"


def test_signals_stop_the_worker():
    stop = threading.Event()
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    try:
        worker.stop_on_signals(stop)
        signal.raise_signal(signal.SIGTERM)
        assert stop.is_set()
        stop.clear()
        signal.raise_signal(signal.SIGINT)  # Ctrl+C: no KeyboardInterrupt, a normal stop
        assert stop.is_set()
    finally:
        signal.signal(signal.SIGTERM, before[0])
        signal.signal(signal.SIGINT, before[1])


# ---- the lease is kept by a side thread -------------------------------------------------------


def add_handler(monkeypatch: pytest.MonkeyPatch, run: Callable[[Job, Run], None]) -> None:
    """A handler for the kind that has none yet (a new kind needs one more handler, no more)."""
    monkeypatch.setitem(HANDLERS, JobKind.SUMMARIZE, JobHandler(run=run))


def enqueue_summary(db: Session, document: Document) -> Job:
    queue.enqueue(db, JobKind.SUMMARIZE, document.id)
    db.commit()
    return job_of(db, document, JobKind.SUMMARIZE)


def test_the_heartbeat_extends_the_lease_from_a_side_thread(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    document = new_document(make_user())
    job = enqueue_summary(db, document)
    seen: list[Any] = []

    def handler(running: Job, run: Run) -> None:
        wait_for(lambda: job_of(db, document, "summarize").lease_until > first[0], "a heartbeat")
        seen.append(threading.current_thread().name)

    first: list[Any] = []
    real_claim = queue.claim

    def claim_and_note(session: Session, *args: Any) -> Job | None:
        claimed = real_claim(session, *args)
        if claimed is not None and claimed.kind == "summarize":
            first.append(claimed.lease_until)
        return claimed

    monkeypatch.setattr(queue, "claim", claim_and_note)
    add_handler(monkeypatch, handler)
    # Process job first (it is older), then the summary.
    while run_next(services, heartbeat_seconds=0.01) and not seen:
        pass
    assert seen and job_of(db, document, "summarize").status == "done"
    assert job.id == job_of(db, document, "summarize").id


def test_a_run_whose_job_was_taken_over_stops_at_its_next_step(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    document = new_document(make_user())
    run_next(services)  # the process job is done; the summary is next
    enqueue_summary(db, document)
    started, ended = threading.Event(), threading.Event()
    outcome: list[str] = []

    def handler(job: Job, run: Run) -> None:
        started.set()
        deadline = time.monotonic() + WAIT
        try:
            while time.monotonic() < deadline:
                run.check()  # a step boundary
                time.sleep(0.005)
            outcome.append("never told")
        except queue.LostJob:
            outcome.append("stopped")
        finally:
            ended.set()
        raise queue.LostJob("stopped")

    add_handler(monkeypatch, handler)
    thread = threading.Thread(target=lambda: run_next(services, heartbeat_seconds=0.01))
    thread.start()
    assert started.wait(WAIT)
    take_over(db, document)  # its lease runs out and another worker claims the job
    assert ended.wait(WAIT)  # the heartbeat noticed, so the run was told at its next check
    thread.join(WAIT)
    assert outcome == ["stopped"]
    job = job_of(db, document, "summarize")
    assert (job.status, job.attempts) == ("running", 2)  # the run changed nothing


def test_a_heartbeat_that_cannot_reach_postgres_tries_again_and_does_not_end_the_run(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    document = new_document(make_user())
    run_next(services)
    enqueue_summary(db, document)
    real_heartbeat = queue.heartbeat
    calls: list[int] = []
    survived: list[bool] = []

    def flaky_heartbeat(session: Session, job: Job, *args: Any) -> None:
        calls.append(1)
        if len(calls) <= 2:  # Postgres is away for two beats
            raise OperationalError("beat", {}, Exception("connection refused"))
        real_heartbeat(session, job, *args)

    def handler(job: Job, run: Run) -> None:
        wait_for(lambda: len(calls) >= 4, "four heartbeats")
        run.check()  # still the owner, as far as this run can tell
        survived.append(True)

    monkeypatch.setattr(queue, "heartbeat", flaky_heartbeat)
    add_handler(monkeypatch, handler)
    run_next(services, heartbeat_seconds=0.01)
    assert survived == [True] and job_of(db, document, "summarize").status == "done"
    assert caplog.text.count("Could not extend the lease") == 1  # said once, not at every beat


def test_a_job_of_a_kind_without_a_handler_fails_with_a_plain_message(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delitem(HANDLERS, JobKind.SUMMARIZE)
    document = new_document(make_user())
    run_next(services)
    enqueue_summary(db, document)
    run_next(services)
    job = job_of(db, document, "summarize")
    assert job.status == "failed" and job.error == "This kind of job is not supported yet."


def test_a_handler_does_not_decide_the_status_of_its_job():
    source = Path(handlers.__file__).read_text(encoding="utf-8")
    for decision in ("queue.finish", "queue.fail", "queue.give_back", "queue.claim"):
        assert decision not in source  # only worker.py does


def test_no_transaction_stays_open_while_a_job_does_slow_work(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    new_document(make_user())
    open_transactions: list[int] = []
    real_add = ChunkIndex.add

    def add_and_look(index: ChunkIndex, **kwargs: Any) -> None:
        with get_engine().connect() as looker:
            open_transactions.append(
                looker.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                        "AND pid <> pg_backend_pid() AND state LIKE 'idle in transaction%'"
                    )
                ).scalar_one()
            )
        real_add(index, **kwargs)

    db.commit()  # the test's own session holds none either
    monkeypatch.setattr(ChunkIndex, "add", add_and_look)
    run_next(services)
    assert open_transactions == [0]


# ---- a process job whose document is gone or being deleted -------------------------------------


@pytest.mark.parametrize("attempts_used", [1, queue.MAX_ATTEMPTS])
def test_a_process_job_for_a_deleting_document_removes_what_may_have_been_written(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: Any,
    frozen_time: FrozenTime,
    attempts_used: int,
):
    """The worker died after the person deleted the document: its job is claimed again, or (after
    the third attempt) given up. Either way the vectors and the file go, and the job is done."""
    user = make_user()
    document = new_document(user)
    parsed = read_plain(services.store.path(document.id), title="notes.txt")
    index.add(
        user_id=user.id,
        document_id=document.id,
        title="notes.txt",
        chunks=chunk_fixed(parsed, services.embedder.count_tokens),
    )  # what the dead run had written
    assert points(qdrant, index, document) > 0
    db.execute(
        update(Job).values(
            status="running", attempts=attempts_used, lease_until=queue.now() - timedelta(seconds=1)
        )
    )
    db.commit()
    make_service().delete(user.id, document.id)  # the person deletes it; the delete job is queued
    frozen_time.advance(queue.LEASE_SECONDS + 1)

    assert run_next(services) is True  # the process job (older) is settled first
    assert points(qdrant, index, document) == 0
    assert not services.store.path(document.id).exists()
    job = job_of(db, document)
    assert job.status == "done" and job.error is None  # not failed
    assert reload(db, document).status == "deleting"  # the delete job removes the row
    assert run_next(services) is True
    db.expire_all()
    assert db.get(Document, document.id) is None


# ---- waiting for Postgres and Qdrant ----------------------------------------------------------


class RecordingStop(threading.Event):
    """A stop request that never really waits: it notes how long it was asked to, and sets itself
    after ``limit`` waits. The lane of the summaries, a thread of its own, waits as always."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.waits: list[float | None] = []
        self._limit = limit
        self._noted = threading.current_thread()

    def wait(self, timeout: float | None = None) -> bool:
        if threading.current_thread() is not self._noted:
            return super().wait(timeout)
        self.waits.append(timeout)
        if len(self.waits) >= self._limit:
            self.set()
        return self.is_set()


def connection_refused() -> OperationalError:
    return OperationalError("connect", {}, Exception("connection refused"))


def test_the_worker_waits_for_postgres_and_qdrant_with_growing_pauses(
    services: Services, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    caplog.set_level("INFO")
    database_down = [connection_refused() for _ in range(4)]
    qdrant_down = [ResponseHandlingException(ConnectionError("refused")) for _ in range(3)]

    def ensure_database(self: Any) -> None:
        if database_down:
            raise database_down.pop()

    def ensure_index(self: Any) -> None:
        if qdrant_down:
            raise qdrant_down.pop()

    monkeypatch.setattr(worker.DatabaseSetup, "ensure", ensure_database)
    monkeypatch.setattr(ChunkIndex, "ensure", ensure_index)
    monkeypatch.setattr(worker, "build_services", lambda settings: services)
    stop = RecordingStop(limit=4 + 3 + 2)  # four pauses for Postgres, three for Qdrant, two idle
    worker.run_worker(stop, first_pause=1.0, longest_pause=5.0, idle_pause=0.5)
    # Growing pauses (and not more than the longest), starting over for the next service;
    # then the pauses between two looks at an empty queue.
    assert stop.waits == [1.0, 2.0, 4.0, 5.0, 1.0, 2.0, 4.0, 0.5, 0.5]
    assert caplog.text.count("Qdrant is not available") == 1  # said once, not at every pause
    assert caplog.text.count("Qdrant is back") == 1
    assert caplog.text.count("The worker is ready") == 1


def test_the_worker_does_not_end_when_postgres_goes_away_and_says_so_once(
    services: Services, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    caplog.set_level("INFO")
    outcomes: list[Any] = [connection_refused(), connection_refused(), False, False]
    summaries_too = threading.Event()

    def next_job(*args: Any, kinds: Any, **kwargs: Any) -> bool:
        if kinds == worker.SUMMARY_JOBS:  # the other lane notices it too, and does not repeat it
            if not summaries_too.is_set():
                summaries_too.set()
                raise connection_refused()
            return False
        assert summaries_too.wait(WAIT)
        outcome = outcomes.pop(0) if outcomes else False
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(worker, "run_next", next_job)
    stop = RecordingStop(limit=4)
    worker.run_worker(stop, services, first_pause=1.0, idle_pause=0.5)
    assert stop.waits == [1.0, 2.0, 0.5, 0.5]
    assert caplog.text.count("Postgres is not available") == 1
    assert caplog.text.count("Postgres is back") == 1
    assert "connection refused" in caplog.text  # the driver's reason, without the address


def test_an_empty_queue_is_looked_at_about_once_a_second_and_not_logged(
    services: Services, caplog: pytest.LogCaptureFixture
):
    caplog.set_level("DEBUG")
    stop = RecordingStop(limit=5)
    worker.run_worker(stop, services)
    assert stop.waits == [worker.IDLE_PAUSE] * 5 and worker.IDLE_PAUSE == 1.0
    assert [r for r in caplog.records if r.name.startswith("research_assistant")] == []


def test_the_worker_works_off_jobs_and_ends_when_it_is_told_to(
    db: Session, make_user: Callable[..., User], services: Services
):
    document = new_document(make_user())
    stop = threading.Event()
    real = worker.run_next

    def run_then_stop(*args: Any, **kwargs: Any) -> bool:
        worked = real(*args, **kwargs)
        if worked:
            stop.set()
        return worked

    original = worker.run_next
    worker.run_next = run_then_stop  # type: ignore[assignment]
    try:
        worker.run_worker(stop, services)
    finally:
        worker.run_next = original  # type: ignore[assignment]
    assert reload(db, document).status == "ready"


# ---- two lanes: summaries beside uploads and deletions ------------------------------------------


class SlowSummary:
    """A summary that goes on until the test ends it, as a call of a slow model does: nothing in
    it looks at a stop."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.begun, self.go_on = threading.Event(), threading.Event()
        add_handler(monkeypatch, self._run)

    def _run(self, job: Job, run: Run) -> None:
        self.begun.set()
        assert self.go_on.wait(WAIT)
        run.check()


@contextmanager
def working(services: Services) -> Iterator[Callable[[], None]]:
    """The whole worker, in a thread. Gives the function that stops it and waits for its end."""
    stop = threading.Event()
    thread = threading.Thread(target=worker.run_worker, args=(stop, services))
    thread.start()

    def end() -> None:
        stop.set()
        thread.join(WAIT)
        assert not thread.is_alive()

    try:
        yield end
    finally:
        end()


def test_uploads_and_deletions_do_not_wait_for_a_summary(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    user = make_user()
    first = new_document(user)
    summary = SlowSummary(monkeypatch)
    enqueue_summary(db, first)
    with working(services):
        assert summary.begun.wait(WAIT)
        second = new_document(user, b"Another text altogether.", "other.txt")
        wait_for(lambda: reload(db, second).status == "ready", "the second document")
        wait_for(lambda: reload(db, first).status == "ready", "the first document")
        make_service().delete(user.id, first.id)
        wait_for(lambda: job_of(db, first, "delete").status == "done", "the deletion")
        assert job_of(db, first, "summarize").status == "running"
        summary.go_on.set()
        wait_for(lambda: job_of(db, first, "summarize").status == "done", "the summary")


def test_a_stop_ends_both_lanes_at_once_and_gives_both_jobs_back(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    document = new_document(make_user())
    summary, block = SlowSummary(monkeypatch), Block(monkeypatch)
    enqueue_summary(db, document)
    with working(services) as end:
        assert summary.begun.wait(WAIT) and block.inside.wait(WAIT)
        end()  # neither of the two has gone on
    for kind in ("process", "summarize"):
        job = job_of(db, document, kind)
        assert (job.status, job.attempts, job.gave_back) == ("queued", 1, 1)
    summary.go_on.set()
    block.go.set()
    join_job_threads()
    assert job_of(db, document, "summarize").status == "queued"  # the old run changed nothing


def test_a_worker_that_ends_by_itself_ends_the_other_lane_too(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    """The search index was made with another embedding model: the worker says so and ends."""
    document = new_document(make_user())
    summary = SlowSummary(monkeypatch)
    enqueue_summary(db, document)

    def ends(services: Services) -> None:
        assert summary.begun.wait(WAIT)
        raise SystemExit("Run reindex.")

    monkeypatch.setattr(worker, "_end_if_the_index_needs_reindex", ends)
    with pytest.raises(SystemExit, match="Run reindex"):
        worker.run_worker(threading.Event(), services)
    assert job_of(db, document, "summarize").status == "queued"
    summary.go_on.set()
    join_job_threads()


@pytest.mark.parametrize("dead", [False, True])
def test_only_jobs_of_the_wanted_kinds_are_taken(
    db: Session, make_user: Callable[..., User], services: Services, dead: bool
):
    """Also when their worker died in the last attempt: then they are settled, not run."""
    document = new_document(make_user())
    if dead:
        ran_out = queue.now() - timedelta(seconds=1)
        db.execute(
            update(Job).values(status="running", attempts=queue.MAX_ATTEMPTS, lease_until=ran_out)
        )
        db.commit()
    assert run_next(services, kinds=worker.SUMMARY_JOBS) is False
    assert job_of(db, document).attempts == (queue.MAX_ATTEMPTS if dead else 0)
    assert run_next(services, kinds=worker.DOCUMENT_JOBS) is True
    assert job_of(db, document).status == ("failed" if dead else "done")


def test_every_kind_of_job_has_a_lane():
    assert sorted((*worker.DOCUMENT_JOBS, *worker.SUMMARY_JOBS)) == sorted(JobKind)


def test_the_limits_are_named_constants_in_one_place():
    assert queue.MAX_ATTEMPTS == 3 and queue.RETRY_PAUSES == (30, 120)
    assert queue.LEASE_SECONDS == 300 and queue.HEARTBEAT_SECONDS == 60
    assert queue.DELETE_LATER_PAUSE > queue.RETRY_PAUSES[-1]


# ---- a real worker process, killed in the middle of a job ---------------------------------------

HALTING_WORKER = """
import os, time
from research_assistant.jobs import handlers, worker

real = handlers.HANDLERS["process"]

def halt(job, run):
    open(os.environ["MARKER"], "w").write("in the middle of the job")
    time.sleep(3600)

handlers.HANDLERS["process"] = handlers.JobHandler(run=halt, failed=real.failed)
worker.main()
"""


def test_a_worker_process_killed_in_the_middle_of_a_job_leaves_the_job_for_another_worker(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: Any,
    tmp_path: Path,
):
    settings = get_settings()
    document = new_document(make_user())
    marker = tmp_path / "marker"
    log = tmp_path / "worker.log"
    environment = {
        **os.environ,
        "APP_ENV": "test",
        "DATABASE_URL": settings.database_url,
        "QDRANT_URL": settings.qdrant_url,
        "QDRANT_PREFIX": settings.qdrant_prefix,
        "FILES_DIR": str(settings.files_dir),
        "MODELS_DIR": str(settings.models_dir),
        "MARKER": str(marker),
    }
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-c", HALTING_WORKER],
            env=environment,
            cwd=Path(__file__).parents[2],
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        wait_for(
            lambda: marker.exists() or process.poll() is not None,
            "the worker to start a job",
            limit=START_WAIT,
        )
        assert process.poll() is None, log.read_text(errors="replace")
        assert job_of(db, document).status == "running"
        process.kill()  # no chance to give anything back
        process.wait(WAIT)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(WAIT)

    assert job_of(db, document).status == "running"  # dead worker, job still marked running
    assert run_next(services) is False  # its lease has not run out yet: nobody else takes it
    db.execute(update(Job).values(lease_until=queue.now() - timedelta(seconds=1)))  # lease run out
    db.commit()
    assert run_next(services) is True  # another worker takes it over and finishes it
    job = job_of(db, document)
    assert (job.status, job.attempts) == ("done", 2)
    assert reload(db, document).status == "ready"
    assert chunk_count(db) > 0 and db.scalars(select(Document)).one().progress == 100


# ---- a run that lost its job, and what it leaves ----------------------------------------------


def test_a_lost_run_removes_the_vectors_it_writes_for_a_document_deleted_meanwhile(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    index: ChunkIndex,
    qdrant: Any,
    monkeypatch: pytest.MonkeyPatch,
    two_page_pdf_bytes: bytes,
):
    user = make_user()
    document = new_document(user, two_page_pdf_bytes, "paper.pdf")
    block = Block(monkeypatch)
    thread = block.run_in_thread(services)  # run A is embedding ...
    take_over(db, document)  # ... loses its job to run B ...
    make_service().delete(user.id, document.id)  # ... the person deletes the document ...
    assert run_next(services) is True  # ... and the delete job ends
    assert points(qdrant, index, document) == 0
    block.go.set()  # ... and only now run A writes its batch
    thread.join(WAIT)
    join_job_threads()
    assert points(qdrant, index, document) == 0  # run A removed it: nobody else would


def test_a_lost_run_does_not_bring_back_the_chunks_of_a_failed_document(
    db: Session,
    make_user: Callable[..., User],
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
):
    document = new_document(make_user())
    inside, go = threading.Event(), threading.Event()
    real_chunk = handlers.chunk_structural

    def chunk_after_blocking(*args: Any, **kwargs: Any) -> Any:
        inside.set()
        assert go.wait(WAIT)
        return real_chunk(*args, **kwargs)

    monkeypatch.setattr(handlers, "chunk_structural", chunk_after_blocking)
    thread = threading.Thread(target=lambda: run_next(services, heartbeat_seconds=3600))
    thread.start()
    assert inside.wait(WAIT)
    new_owner = take_over(db, document)
    with session_scope() as session:  # run B fails for good, and the document with it
        queue.fail(
            session,
            new_owner,
            "x",
            permanent=True,
            on_failed=lambda s: handlers._process_failed(s, new_owner, "x"),
        )
    go.set()
    thread.join(WAIT)
    join_job_threads()
    assert reload(db, document).status == "failed" and chunk_count(db) == 0


def test_a_model_that_cannot_be_loaded_ends_the_worker_with_one_plain_sentence(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(worker.DatabaseSetup, "ensure", lambda self: None)

    def no_model(settings: Any) -> Services:
        raise RuntimeError("the embedding model is not there")

    monkeypatch.setattr(worker, "build_services", no_model)
    with pytest.raises(SystemExit) as ended:  # one plain sentence, no stack trace
        worker.run_worker(RecordingStop(limit=3))
    message = str(ended.value)
    assert get_settings().embed_model in message and str(get_settings().models_dir) in message
    assert "\n" not in message and "Qdrant is not available" not in caplog.text


@pytest.mark.parametrize("problem", ["package", "models"])
def test_a_worker_without_docling_or_its_models_ends_at_its_start_and_names_the_command(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, problem: str
):
    monkeypatch.setattr(worker.DatabaseSetup, "ensure", lambda self: None)
    monkeypatch.setattr(worker, "build_services", lambda settings: None)
    monkeypatch.setattr(worker, "docling_problem", lambda models_dir: problem)
    with pytest.raises(SystemExit) as ended:
        worker.run_worker(RecordingStop(limit=3))
    message = str(ended.value)
    command = "uv sync --all-extras" if problem == "package" else "download_models.py --docling"
    assert command in message and str(get_settings().models_dir) in message
    assert "\n" not in message
    assert any(r.levelname == "ERROR" for r in caplog.records)


def test_the_worker_log_shows_only_the_worker(monkeypatch: pytest.MonkeyPatch):
    import logging

    httpx_log = logging.getLogger("httpx")
    before = httpx_log.level
    before_signals = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(worker, "run_worker", lambda stop: None)
    try:
        httpx_log.setLevel(logging.INFO)
        worker.main()
        assert httpx_log.level == logging.WARNING  # no line for every request to Qdrant
    finally:
        httpx_log.setLevel(before)
        signal.signal(signal.SIGTERM, before_signals[0])
        signal.signal(signal.SIGINT, before_signals[1])


# ---- the checks in the handlers, with a beat that never comes in time -------------------------


class Gate:
    """Holds a handler step before it starts, so the test can change who owns the job first."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, name: str, *, nth: int = 1) -> None:
        self.inside, self.go = threading.Event(), threading.Event()
        self._calls = 0
        real = getattr(handlers, name)

        def gated(*args: Any, **kwargs: Any) -> Any:
            self._calls += 1
            if self._calls == nth:
                self.inside.set()
                assert self.go.wait(WAIT)
            return real(*args, **kwargs)

        monkeypatch.setattr(handlers, name, gated)


def run_with_long_beat(services: Services, stop: threading.Event | None = None) -> threading.Thread:
    thread = threading.Thread(target=lambda: run_next(services, stop, heartbeat_seconds=3600))
    thread.start()
    return thread


def test_a_run_that_lost_its_job_does_not_start_the_document(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    document = new_document(make_user())
    gate = Gate(monkeypatch, "_begin")
    stop = threading.Event()
    thread = run_with_long_beat(services, stop)
    assert gate.inside.wait(WAIT)
    stop.set()  # the worker stops: the job is given back before the run has begun
    wait_for(lambda: job_of(db, document).status == "queued", "the job given back")
    gate.go.set()
    thread.join(WAIT)
    join_job_threads()
    assert reload(db, document).status == "queued"  # the late run did not start it


def test_a_run_that_lost_its_job_does_not_change_the_progress(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    document = new_document(make_user())
    gate = Gate(monkeypatch, "_set_progress")
    thread = run_with_long_beat(services)
    assert gate.inside.wait(WAIT)
    before = reload(db, document).progress
    take_over(db, document)
    gate.go.set()
    thread.join(WAIT)
    join_job_threads()
    assert reload(db, document).progress == before


def test_a_run_that_lost_its_job_does_not_make_the_document_ready(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    document = new_document(make_user())
    gate = Gate(monkeypatch, "_mark_ready")
    thread = run_with_long_beat(services)
    assert gate.inside.wait(WAIT)
    take_over(db, document)
    gate.go.set()
    thread.join(WAIT)
    join_job_threads()
    assert reload(db, document).status == "processing"
    assert (job_of(db, document).status, job_of(db, document).attempts) == ("running", 2)


def test_the_owner_check_holds_the_row_so_a_claim_in_progress_is_waited_for(
    db: Session, make_user: Callable[..., User]
):
    """The check and the change that follows it are one step: while another worker is taking the
    job over (not committed yet), the old owner waits, and then finds it has lost the job."""
    document = new_document(make_user())
    with session_scope() as session:
        old = queue.claim(session)
    assert old is not None
    taking_over = Session(get_engine())
    taking_over.execute(
        text("UPDATE jobs SET attempts = attempts + 1 WHERE id = :id"), {"id": old.id}
    )  # claimed again, not committed yet
    outcome: list[BaseException | None] = []

    def finish_as_old_owner() -> None:
        try:
            with session_scope() as session:
                queue.finish(session, old)
            outcome.append(None)
        except BaseException as error:
            outcome.append(error)

    thread = threading.Thread(target=finish_as_old_owner)
    thread.start()
    try:
        wait_for(waiting_for_a_lock, "the old owner waiting for the job")
    finally:
        taking_over.commit()
        taking_over.close()
    thread.join(WAIT)
    assert len(outcome) == 1 and isinstance(outcome[0], queue.LostJob)
    row = job_of(db, document)
    assert (row.status, row.attempts) == ("running", 2)


def test_a_run_that_lost_its_job_does_not_tidy_up_after_its_failure(
    db: Session, make_user: Callable[..., User], services: Services, monkeypatch: pytest.MonkeyPatch
):
    """Run A fails for good, but run B owns the job by then: A must not remove the vectors that
    B is writing, and does not mark anything failed."""
    document = new_document(make_user())
    inside, go = threading.Event(), threading.Event()

    def no_text_after_blocking(*args: Any, **kwargs: Any) -> list[Any]:
        inside.set()
        assert go.wait(WAIT)
        return []  # no text: a permanent failure

    monkeypatch.setattr(handlers, "chunk_structural", no_text_after_blocking)
    removed: list[Any] = []
    monkeypatch.setattr(ChunkIndex, "remove_document", lambda self, i: removed.append(i))
    thread = run_with_long_beat(services)
    assert inside.wait(WAIT)
    take_over(db, document)  # B owns the job now
    go.set()
    thread.join(WAIT)
    join_job_threads()
    assert removed == []
    assert reload(db, document).status == "processing"
    assert (job_of(db, document).status, job_of(db, document).attempts) == ("running", 2)
