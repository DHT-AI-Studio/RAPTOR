"""PRIV-X5: carry out completed erasures again after a backup restore.

A restore brings back whatever the backups held, including data of users
erased after the backup was taken. Restoring 03 also rolls back
gdpr_erasure_jobs itself, so those erasures are no longer on record either.
The restore procedure (docs/_internal/backup-restore-v0.5.md) is therefore:

1. Before restoring, export the ledger: every completed erasure job
   (ledger()).
2. Restore.
3. Re-apply (reapply()) with that ledger: job rows the restore lost are put
   back, then each user is erased again as a new job, with its own audit
   event and evidence. When 03 was not restored (or could not be exported
   from), reapply(since=...) re-erases every user whose erasure completed
   since that time, from the jobs still in the database.

Users whose erasure is running now, or deferred by a legal hold, are
skipped -- that job erases them anyway, or the hold forbids it. A pending or
in-progress job that is not running (the service restarted under it) does
not count: erasing twice is harmless, never erasing is not.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import asyncpg

from app.models.job import JobStatus
from app.models.reapply import LedgerEntry, ReapplyJob, ReapplySkip
from app.services.erasure_orchestrator import ErasureOrchestrator

logger = logging.getLogger("privacy_compliance.erasure_reapply")

_COMPLETED_ERASURES = "FROM gdpr_erasure_jobs WHERE type = 'erasure' AND status = 'completed'"


async def ledger(pool: asyncpg.Pool, since: datetime | None = None) -> list[LedgerEntry]:
    """Every completed erasure job (completed at or after `since`), oldest
    first."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT job_id, user_id, requested_at, requested_by, completed_at, store_statuses, notes, evidence "
            f"{_COMPLETED_ERASURES} AND ($1::timestamptz IS NULL OR completed_at >= $1) "  # nosec B608 -- constant SQL, no request data
            "ORDER BY completed_at, job_id",
            since,
        )
    return [LedgerEntry.model_validate(_entry(row)) for row in rows]


def _entry(row) -> dict:
    data = dict(row)
    data["job_id"] = str(data["job_id"])
    for key in ("store_statuses", "evidence"):
        if isinstance(data[key], str):
            data[key] = json.loads(data[key])
    return data


async def restore_records(pool: asyncpg.Pool, entries: list[LedgerEntry]) -> int:
    """Put back the job rows a restore lost; rows still there are left as they
    are. Returns how many were put back."""
    restored = 0
    async with pool.acquire() as conn:
        async with conn.transaction():
            for e in entries:
                status = await conn.execute(
                    """
                    INSERT INTO gdpr_erasure_jobs
                        (job_id, user_id, requested_at, requested_by, status, store_statuses, completed_at, notes,
                         evidence, type)
                    VALUES ($1, $2, $3, $4, 'completed', $5, $6, $7, $8, 'erasure')
                    ON CONFLICT (job_id) DO NOTHING
                    """,
                    e.job_id, e.user_id, e.requested_at, e.requested_by, json.dumps(e.store_statuses),
                    e.completed_at, e.notes, e.evidence.model_dump_json() if e.evidence else None,
                )
                restored += status == "INSERT 0 1"
    return restored


async def users_since(pool: asyncpg.Pool, since: datetime) -> list[str]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT user_id, min(completed_at) AS first {_COMPLETED_ERASURES} AND completed_at >= $1 "  # nosec B608 -- constant SQL, no request data
            "GROUP BY user_id ORDER BY first, user_id",
            since,
        )
    return [r["user_id"] for r in rows]


async def create_jobs(
    pool: asyncpg.Pool, orchestrator: ErasureOrchestrator, user_ids: list[str], requested_by: str,
    running: set[str],
) -> tuple[list[ReapplyJob], list[ReapplySkip]]:
    """A new pending erasure job per user, in order and once each, except
    for users whose latest erasure job is in `running` (the job ids this
    process is running now) or deferred."""
    jobs: list[ReapplyJob] = []
    skipped: list[ReapplySkip] = []
    for user_id in dict.fromkeys(user_ids):
        async with pool.acquire() as conn:
            latest = await conn.fetchrow(
                "SELECT job_id, status FROM gdpr_erasure_jobs WHERE user_id = $1 AND type = 'erasure' "
                "ORDER BY requested_at DESC LIMIT 1",
                user_id,
            )
        if latest is not None and latest["status"] == JobStatus.DEFERRED.value:
            skipped.append(ReapplySkip(user_id=user_id, job_id=str(latest["job_id"]), reason="legal_hold"))
            continue
        if latest is not None and str(latest["job_id"]) in running:
            skipped.append(ReapplySkip(user_id=user_id, job_id=str(latest["job_id"]), reason="erasure_running"))
            continue
        job = await orchestrator.create_job(user_id, requested_by)
        jobs.append(ReapplyJob(user_id=user_id, job_id=job.job_id))
    return jobs, skipped


async def run_jobs(orchestrator: ErasureOrchestrator, jobs: list[ReapplyJob]) -> None:
    """One at a time, so a long list never floods the stores; a job that
    raises is logged and the rest still run."""
    for job in jobs:
        try:
            await orchestrator.run(job.job_id)
        except Exception:
            logger.exception("re-applied erasure job=%s failed", job.job_id)
