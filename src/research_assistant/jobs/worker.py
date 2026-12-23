"""The worker: takes jobs from the queue and runs their handlers.

    uv run python -m research_assistant.jobs.worker

It works in two lanes side by side, each with one job at a time: one processes and deletes
documents, the other makes summaries. A summary takes minutes, and with a local model much longer;
an upload must not wait for it.

This file is the only place that decides what a job does with its status: a handler that returns
means "done", ``PermanentError`` means "failed, do not try again", any other error means "try again
later" (after the third attempt: failed), and a worker that is stopping gives its job back without
using up an attempt.

A handler runs in its own thread. The worker thread waits for it, so a step that cannot be
interrupted (embedding) never delays a stop: the job is given back at once, and the old run can no
longer change anything, because the job now belongs to another claim.
"""

import logging
import signal
import threading
import traceback
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy.exc import OperationalError

from research_assistant.config import Settings, get_settings, settings_or_exit
from research_assistant.db.models import Job, JobKind
from research_assistant.db.session import get_engine, session_scope
from research_assistant.db.setup import (
    DatabaseSetup,
    connection_failure_reason,
    is_connection_failure,
)
from research_assistant.documents.storage import FileStore
from research_assistant.errors import PermanentError, safe_reason
from research_assistant.jobs import queue
from research_assistant.jobs.handlers import (
    GENERIC_FAILURE,
    HANDLERS,
    JobHandler,
    Run,
    Services,
)
from research_assistant.parsing.setup_check import docling_problem, problem_and_step
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex, ReindexNeeded
from research_assistant.search.qdrant import make_qdrant_client

logger = logging.getLogger(__name__)

DOCUMENT_JOBS = (JobKind.PROCESS, JobKind.DELETE)
SUMMARY_JOBS = (JobKind.SUMMARIZE,)

IDLE_PAUSE = 1.0  # between two looks at an empty queue
FIRST_PAUSE = 1.0  # waiting for Postgres or Qdrant: the first pause, doubled each time ...
LONGEST_PAUSE = 30.0  # ... up to this
STOP_WAIT_FOR_READING = 3.0  # how long a stop waits for a reading to end its child process
STOP_LOOK = 0.1  # how often the worker looks at the stop request while a handler runs


# ---- one job ---------------------------------------------------------------------------------


def _where(error: BaseException) -> str:
    """The place an error came from (file and line), for the log: its text is not logged."""
    frames = traceback.extract_tb(error.__traceback__)
    return f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"


def _heartbeat(job: Job, lost: threading.Event, finished: threading.Event, interval: float) -> None:
    """Keep the lease. Runs in a side thread, with sessions of its own. When the job has been
    taken over, say so (the run stops at its next step). When Postgres is away for a moment,
    try again at the next beat: the lease is five minutes, a beat comes every minute."""
    complained = False
    while not finished.wait(interval):
        try:
            with session_scope() as session:
                queue.heartbeat(session, job)
        except queue.LostJob:
            lost.set()
            return
        except Exception as error:
            if not complained:
                complained = True
                logger.warning(
                    "Could not extend the lease of job %s: %s", job.id, safe_reason(error)
                )
        else:
            complained = False


def _fail(
    job: Job, handler: JobHandler, message: str, services: Services, *, permanent: bool
) -> None:
    """The attempt failed. When the job fails for good, the document's data is tidied first,
    while the job is still ours: nobody can retry before that is over. Then, in one transaction,
    the job and the document are marked failed."""
    if handler.tidy_before_failure is not None and queue.fails_for_good(job, permanent=permanent):
        _tidy(job, handler.tidy_before_failure, services)
    on_failed = None
    if handler.failed is not None:
        failed = handler.failed
        on_failed = lambda session: failed(session, job, message)  # noqa: E731
    with session_scope() as session:
        queue.fail(session, job, message, permanent=permanent, on_failed=on_failed)


def _tidy(job: Job, tidy: Callable[[Job, Services], None], services: Services) -> None:
    with session_scope() as session:
        queue.heartbeat(session, job)  # the same check, and the removal starts with a full lease
    try:
        tidy(job, services)
    except Exception as error:  # the document fails all the same: it cannot be searched
        logger.warning("Could not tidy up after job %s: %s", job.id, safe_reason(error))


def _settle(
    job: Job,
    handler: JobHandler,
    error: BaseException | None,
    stop: threading.Event,
    services: Services,
) -> None:
    """What the job's status becomes after its run."""
    try:
        if error is None:
            with session_scope() as session:
                queue.finish(session, job)
        elif isinstance(error, queue.LostJob):
            if stop.is_set():
                with session_scope() as session:
                    queue.give_back(session, job)
            # else: another worker owns the job now, and this run has changed nothing
        elif isinstance(error, PermanentError):
            _fail(job, handler, str(error), services, permanent=True)
        else:
            logger.warning(
                "Job %s (%s) failed at attempt %s: %s at %s",
                job.id, job.kind, job.attempts, safe_reason(error), _where(error),
            )  # fmt: skip
            _fail(job, handler, GENERIC_FAILURE, services, permanent=False)
    except queue.LostJob:
        logger.info("Job %s was taken over before it ended; this run changes nothing", job.id)


def execute(
    job: Job,
    services: Services,
    stop: threading.Event,
    *,
    heartbeat_seconds: float = queue.HEARTBEAT_SECONDS,
) -> None:
    """Run a claimed job to its end, or give it back when ``stop`` is set."""
    handler = HANDLERS.get(job.kind)
    if handler is None:
        with session_scope() as session:
            queue.fail(session, job, "This kind of job is not supported yet.", permanent=True)
        return
    lost, finished, done = threading.Event(), threading.Event(), threading.Event()
    outcome: list[BaseException] = []
    run = Run(services, lost, stop)

    def work() -> None:
        try:
            handler.run(job, run)
        except BaseException as error:
            outcome.append(error)
        finally:
            done.set()

    threading.Thread(
        target=_heartbeat, args=(job, lost, finished, heartbeat_seconds), daemon=True
    ).start()
    threading.Thread(target=work, name=f"job-{job.id}", daemon=True).start()
    try:
        while not done.wait(STOP_LOOK):
            if stop.is_set():
                break
        if run.reading:
            # A reading ends its child process, and what that started, when it is told to stop;
            # a worker that went away first would leave them running. It needs a moment.
            done.wait(STOP_WAIT_FOR_READING)
        if not done.is_set():  # stopping while a step cannot be interrupted: do not wait for it
            outcome.append(queue.LostJob("the worker is stopping"))
    finally:
        finished.set()
    _settle(job, handler, outcome[0] if outcome else None, stop, services)


def settle_exhausted(job: Job, services: Services) -> None:
    """A job whose lease ran out after its last attempt: its worker died every time. It is not
    run again. Unless its document is gone (then it is simply done), it has failed."""
    handler = HANDLERS.get(job.kind)
    if handler is None:
        with session_scope() as session:
            queue.fail(session, job, "This kind of job is not supported yet.", permanent=True)
        return
    moot = handler.abandon(job, services) if handler.abandon is not None else False
    if moot:
        with session_scope() as session:
            queue.finish(session, job)
        return
    logger.warning("Job %s (%s) is given up: its worker died in every attempt", job.id, job.kind)
    _fail(job, handler, GENERIC_FAILURE, services, permanent=True)


def run_next(
    services: Services,
    stop: threading.Event | None = None,
    *,
    kinds: Collection[JobKind] = queue.EVERY_KIND,
    heartbeat_seconds: float = queue.HEARTBEAT_SECONDS,
) -> bool:
    """Do one job of these kinds if one is due. Returns whether there was one."""
    stop = stop or threading.Event()
    with session_scope() as session:
        exhausted = queue.claim_exhausted(session, kinds)
    if exhausted is not None:
        try:
            settle_exhausted(exhausted, services)
        except queue.LostJob:
            pass
        except Exception as error:
            logger.warning("Could not settle job %s: %s", exhausted.id, safe_reason(error))
        return True
    with session_scope() as session:
        job = queue.claim(session, kinds)
    if job is None:
        return False
    execute(job, services, stop, heartbeat_seconds=heartbeat_seconds)
    return True


def work_until_idle(services: Services, stop: threading.Event | None = None) -> int:
    """Run jobs of every kind, one after the other, until none is due. For tests, which run the
    worker inside their own process."""
    count = 0
    while run_next(services, stop):
        count += 1
    return count


# ---- the process -----------------------------------------------------------------------------


@dataclass
class _Pauses:
    """Waits with growing pauses, and says only when something goes away or comes back."""

    stop: threading.Event
    first: float
    longest: float
    _next: float = 0.0
    _down: str | None = None

    def problem(self, what: str, error: BaseException, *, say: bool = True) -> None:
        if say and self._down != what:
            self._down = what
            reason = (
                connection_failure_reason(error)
                if is_connection_failure(error)
                else safe_reason(error)
            )
            logger.warning("%s is not available (%s). Waiting for it.", what, reason)
        self._next = min(self._next * 2, self.longest) if self._next else self.first
        self.stop.wait(self._next)

    def fine(self) -> None:
        if self._down is not None:
            logger.warning("%s is back.", self._down)
            self._down = None
        self._next = 0.0


def build_services(settings: Settings) -> Services:
    embedder = Embedder(settings.embed_model, settings.models_dir)
    index = ChunkIndex(make_qdrant_client(settings.qdrant_url), embedder, settings.chunker)
    return Services(FileStore(settings.files_dir), index, embedder, settings)


def _prepare(stop: threading.Event, pauses: _Pauses) -> Services | None:
    """Wait until Postgres is migrated and Qdrant is set up. None when stopped first."""
    database = DatabaseSetup()  # takes the migration lock; logs the refusal once, and its end
    while not stop.is_set():
        try:
            database.ensure()
            break
        except Exception as error:
            if not is_connection_failure(error):
                raise  # a migration that really fails ends the worker, with the real error
            pauses.problem("Postgres", error, say=False)
    else:
        return None
    pauses.fine()
    settings = get_settings()
    try:
        services = build_services(settings)
    except Exception as error:  # no model on disk, a damaged download: not a thing to wait for
        logger.error("The embedding model could not be loaded (%s)", safe_reason(error))
        raise SystemExit(
            f"The embedding model {settings.embed_model} could not be loaded from "
            f"{settings.models_dir}. Download the models (docker/download_models.py), "
            "then start the worker again."
        ) from None
    problem = docling_problem(settings.models_dir)
    if problem is not None:  # a reading would fail for every PDF, Word and Markdown file
        what, step = problem_and_step(problem)
        logger.error("%s. %s", what, step)
        raise SystemExit(
            f"{what} (looked in {settings.models_dir}). Before you start the worker again: {step}"
        )
    while not stop.is_set():
        try:
            services.index.ensure()
            pauses.fine()
            return services
        except (ResponseHandlingException, UnexpectedResponse, OSError) as error:
            pauses.problem("Qdrant", error)  # anything else (a wrong index) ends the worker
    return None


def _end_if_the_index_needs_reindex(services: Services) -> None:
    """Nothing can be written to a collection that another embedding model made: say so and end,
    before a job is taken."""
    try:
        services.index.active()
    except ReindexNeeded as error:
        logger.error("%s", error.message)
        raise SystemExit(error.message) from None
    except Exception:  # Qdrant is away: the job that needs it says so
        pass


def run_worker(
    stop: threading.Event,
    services: Services | None = None,
    *,
    idle_pause: float = IDLE_PAUSE,
    first_pause: float = FIRST_PAUSE,
    longest_pause: float = LONGEST_PAUSE,
) -> None:
    """Work until ``stop`` is set. Postgres or Qdrant being away does not end it: it waits."""
    pauses = _Pauses(stop, first_pause, longest_pause)
    if services is None:
        services = _prepare(stop, pauses)
        if services is None:
            return
        logger.info("The worker is ready.")
    summaries = threading.Thread(
        target=_work,
        args=(services, SUMMARY_JOBS, _Pauses(stop, first_pause, longest_pause), idle_pause),
        name="summaries",
    )
    summaries.start()
    try:
        _work(services, DOCUMENT_JOBS, pauses, idle_pause)
    finally:
        stop.set()  # it may have ended by itself
        summaries.join()


def _work(
    services: Services, kinds: Collection[JobKind], pauses: _Pauses, idle_pause: float
) -> None:
    """One lane of the worker. What only one of them has to notice is left to the documents'."""
    stop, is_first = pauses.stop, kinds == DOCUMENT_JOBS
    while not stop.is_set():
        if is_first:
            _end_if_the_index_needs_reindex(services)
        try:
            worked = run_next(services, stop, kinds=kinds)
        except OperationalError as error:
            pauses.problem("Postgres", error, say=is_first)
        except Exception as error:
            pauses.problem("The queue", error)
        else:
            pauses.fine()
            if not worked:
                stop.wait(idle_pause)  # an empty queue is not logged


def stop_on_signals(stop: threading.Event) -> None:
    """Ask for a stop on SIGTERM (``docker stop``) and SIGINT (Ctrl+C). As process 1 in a
    container, Python would ignore SIGTERM without a handler of its own."""

    def request_stop(signal_number: int, frame: FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def main() -> None:
    settings_or_exit()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per Qdrant request otherwise
    stop = threading.Event()
    stop_on_signals(stop)
    logger.info("The worker starts.")
    run_worker(stop)
    get_engine().dispose()
    logger.info("The worker has stopped.")


if __name__ == "__main__":
    main()
