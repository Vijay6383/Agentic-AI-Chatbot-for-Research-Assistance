"""The job queue, in Postgres.

A job is claimed (``claim``) for a lease. The worker that holds it extends the lease from a side
thread (``heartbeat``); a worker that dies stops doing so, and the job is claimed again once the
lease has run out.

Every claim adds one to ``attempts``. The job's ID together with that number proves who owns a
running job: ``heartbeat``, ``finish``, ``fail``, ``give_back`` and ``require_owner`` change
nothing, and raise ``LostJob``, when the job was claimed again since (or was ended).

Each function here is one short transaction of its own, except ``enqueue``, which only adds the
job to the caller's transaction so that a document and its job are saved together. No
transaction stays open while a job does slow work.
"""

import logging
from collections.abc import Callable, Collection
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from research_assistant.db.models import Job, JobKind, JobStatus

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
RETRY_PAUSES = (30, 120)  # seconds to wait after the first and after the second failed attempt
# A delete job never gives up. After its last attempt it is tried again this much later.
DELETE_LATER_PAUSE = 900
LEASE_SECONDS = 300
HEARTBEAT_SECONDS = 60
EVERY_KIND = tuple(JobKind)


def now() -> datetime:
    """The time the queue works with. Tests replace this to move the clock."""
    return datetime.now(UTC)


class LostJob(Exception):
    """The job is no longer running under this claim: another worker has it, or it has ended."""


def enqueue(
    session: Session, kind: JobKind, document_id: UUID, payload: dict[str, Any] | None = None
) -> Job:
    """Add a job to the caller's transaction. It becomes visible when the caller commits."""
    job = Job(
        kind=kind,
        document_id=document_id,
        payload=payload or {},
        status=JobStatus.QUEUED,
        run_after=now(),
    )
    session.add(job)
    session.flush()
    return job


def attempts_used(job: Job) -> int:
    """Claims that count: a claim that was given back (a normal stop) does not."""
    return job.attempts - job.gave_back


def _out_of_attempts() -> Any:
    return and_(Job.kind != JobKind.DELETE, Job.attempts - Job.gave_back >= MAX_ATTEMPTS)


def claim(
    session: Session, kinds: Collection[JobKind] = EVERY_KIND, lease_seconds: int = LEASE_SECONDS
) -> Job | None:
    """Take the next job of these kinds that is due: a queued one, or a running one whose lease
    has run out (its worker died). ``FOR UPDATE SKIP LOCKED``: of two workers, each gets a
    different job.

    A job whose lease ran out after its last attempt is not claimed here; ``claim_exhausted``
    takes those, so that a file that kills its worker is not tried for ever.
    """
    moment = now()
    due = or_(
        and_(Job.status == JobStatus.QUEUED, Job.run_after <= moment),
        and_(Job.status == JobStatus.RUNNING, Job.lease_until < moment, ~_out_of_attempts()),
    )
    job = session.scalars(
        select(Job)
        .where(Job.kind.in_(kinds), due)
        .order_by(Job.run_after, Job.created_at, Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if job is None:
        session.rollback()
        return None
    job.status = JobStatus.RUNNING
    job.attempts += 1
    job.lease_until = moment + timedelta(seconds=lease_seconds)
    session.commit()
    return job


def claim_exhausted(
    session: Session, kinds: Collection[JobKind] = EVERY_KIND, lease_seconds: int = LEASE_SECONDS
) -> Job | None:
    """Take a running job of these kinds whose lease ran out after its last attempt. The caller
    settles it (the document is gone or ready: done; otherwise ``fail``).

    The attempts used stay the same, but the ownership number moves on (``attempts`` and
    ``gave_back`` both go up by one): a third run that is still alive has lost the job."""
    moment = now()
    job = session.scalars(
        select(Job)
        .where(
            Job.kind.in_(kinds),
            Job.status == JobStatus.RUNNING,
            Job.lease_until < moment,
            _out_of_attempts(),
        )
        .order_by(Job.run_after, Job.created_at, Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if job is None:
        session.rollback()
        return None
    job.attempts += 1
    job.gave_back += 1
    job.lease_until = moment + timedelta(seconds=lease_seconds)
    session.commit()
    return job


def _owned(session: Session, job: Job) -> Job:
    """The job's row, locked, if this claim still owns it. Raises ``LostJob`` otherwise."""
    current = session.scalars(
        select(Job)
        .where(Job.id == job.id, Job.status == JobStatus.RUNNING, Job.attempts == job.attempts)
        .with_for_update()
    ).first()
    if current is None:
        session.rollback()
        raise LostJob(f"job {job.id} is no longer owned by attempt {job.attempts}")
    return current


def require_owner(session: Session, job: Job) -> None:
    """Lock the job's row and check this claim still owns it, in the caller's transaction. The
    lock is held until the caller commits, so what is written next belongs to the owner."""
    _owned(session, job)


def heartbeat(session: Session, job: Job, lease_seconds: int = LEASE_SECONDS) -> None:
    """Extend the lease. Raises ``LostJob`` when the job is not owned any more."""
    current = _owned(session, job)
    current.lease_until = now() + timedelta(seconds=lease_seconds)
    session.commit()


def finish(session: Session, job: Job) -> None:
    current = _owned(session, job)
    current.status = JobStatus.DONE
    current.lease_until = None
    current.error = None
    session.commit()
    job.status = JobStatus.DONE


def give_back(session: Session, job: Job) -> None:
    """The worker is stopping: queue the job again, at once, without using up an attempt."""
    current = _owned(session, job)
    current.status = JobStatus.QUEUED
    current.gave_back += 1
    current.run_after = now()
    current.lease_until = None
    session.commit()
    job.status = JobStatus.QUEUED


def fails_for_good(job: Job, *, permanent: bool) -> bool:
    """Whether ``fail`` would end this job for good (and not queue it again)."""
    if job.kind == JobKind.DELETE:
        return False
    return permanent or attempts_used(job) >= MAX_ATTEMPTS


def fail(
    session: Session,
    job: Job,
    message: str,
    *,
    permanent: bool,
    on_failed: Callable[[Session], bool] | None = None,
) -> None:
    """The attempt failed. Unless ``permanent``, the job is queued again after a pause (30 s,
    then 120 s) while attempts are left; after the last one it has failed for good, and then
    ``on_failed`` runs in the same transaction (the document is marked failed there). When it
    returns False there was nothing to fail (the document is ready, or gone): the job is done.

    A delete job never fails for good: after its last attempt it waits longer between tries.
    """
    current = _owned(session, job)
    used = attempts_used(current)
    current.error = message
    current.lease_until = None
    is_delete = current.kind == JobKind.DELETE
    if is_delete and used >= MAX_ATTEMPTS:
        current.status = JobStatus.QUEUED
        current.run_after = now() + timedelta(seconds=DELETE_LATER_PAUSE)
    elif (is_delete or not permanent) and used < MAX_ATTEMPTS:
        pause = RETRY_PAUSES[min(used, len(RETRY_PAUSES)) - 1]
        current.status = JobStatus.QUEUED
        current.run_after = now() + timedelta(seconds=pause)
    else:
        current.status = JobStatus.FAILED
        if on_failed is not None and not on_failed(session):
            current.status = JobStatus.DONE
            current.error = None
    session.commit()
    job.status, job.error, job.run_after = current.status, current.error, current.run_after
