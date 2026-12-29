"""PRIV-X5: the erasure ledger, and re-applying erasures after a backup
restore (app/services/erasure_reapply.py).

Module 13 enforces gdpr-admin and passes the admin as X-Requested-By, as in
admin.py. Never reachable from outside the raptor network (X-Internal-Token,
on the router).
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Header, HTTPException, Request

from app.models.reapply import Ledger, ReapplyRequest, ReapplyResponse
from app.services import erasure_reapply

logger = logging.getLogger("privacy_compliance.restore_router")
router = APIRouter(prefix="/admin/erasure", tags=["backup-restore"])

# Holds the background runs, so none is garbage-collected mid-run.
_runs: set[asyncio.Task] = set()


@router.get("/ledger", response_model=Ledger)
async def export_ledger(request: Request, since: datetime | None = None):
    """Every completed erasure (since `since`), to keep before a restore."""
    entries = await erasure_reapply.ledger(request.app.state.pool, since)
    return Ledger(exported_at=datetime.now(timezone.utc), since=since, erasures=entries)


@router.post("/reapply", response_model=ReapplyResponse, status_code=202)
async def reapply(
    body: ReapplyRequest,
    request: Request,
    x_requested_by: str = Header(None, alias="X-Requested-By"),
):
    if not x_requested_by:
        raise HTTPException(status_code=400, detail="Missing X-Requested-By header")
    app = request.app
    pool = app.state.pool
    if body.erasures is not None:
        restored = await erasure_reapply.restore_records(pool, body.erasures)
        user_ids = [e.user_id for e in body.erasures]
    else:
        restored = 0
        user_ids = await erasure_reapply.users_since(pool, body.since)
    jobs, skipped = await erasure_reapply.create_jobs(
        pool, app.state.orchestrator, user_ids, x_requested_by, running=set(app.state.background_tasks),
    )
    logger.info("erasures re-applied by %s: %d records restored, %d jobs, %d skipped",
                x_requested_by, restored, len(jobs), len(skipped))
    if jobs:
        ids = {j.job_id for j in jobs}
        app.state.background_tasks.update(ids)
        task = asyncio.create_task(erasure_reapply.run_jobs(app.state.orchestrator, jobs))
        _runs.add(task)

        def _done(t: asyncio.Task) -> None:
            _runs.discard(t)
            app.state.background_tasks.difference_update(ids)

        task.add_done_callback(_done)
    return ReapplyResponse(records_restored=restored, jobs=jobs, skipped=skipped)
