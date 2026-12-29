"""GD-1 / VIE01-246: internal erasure endpoints.

Identity comes from headers Module 13 injects after its own JWT + role
check -- same trust pattern modules 04/25/26 already use for X-User-ID.
This router is never reachable from outside the raptor network.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime

from fastapi import APIRouter, Header, HTTPException, Request

from app.models.job import ConfirmResponse, ErasureSubmitResponse, JobStatus, JobType
from app.services.erasure_orchestrator import ErasureOrchestrator
from app.services.legal_hold_state import active_hold
from app.services.request_confirmation import (
    AGENT_UNCONFIRMABLE,
    ConfirmationError,
    EmailNotSent,
    RequestConfirmation,
)

logger = logging.getLogger("privacy_compliance.erasure_router")
router = APIRouter(prefix="/erasure", tags=["erasure"])


def _require_user(x_user_id: str | None) -> str:
    if not x_user_id:
        raise HTTPException(status_code=400, detail="Missing X-User-ID header")
    return x_user_id


@router.post("", response_model=ErasureSubmitResponse)
async def submit_erasure(
    request: Request,
    x_user_id: str = Header(None, alias="X-User-ID"),
    x_requested_by: str = Header(None, alias="X-Requested-By"),
    x_public_base_url: str = Header(None, alias="X-Public-Base-URL"),
):
    """Submit an erasure job for x_user_id. Idempotent: an already-erased
    (or in-flight, or deferred) user returns the existing job instead of
    starting a second, overlapping one.

    PRIV-X4 / VIE01-358: under an active legal hold the request is recorded
    as a deferred job and answered DEFERRED; it runs once the hold ends.
    Every answer lists in exception_fields what an erasure keeps by law.

    PRIV-X2: the user's own request waits PENDING_CONFIRMATION for the link
    emailed to them (X-Public-Base-URL, from Module 13, is where it points);
    asking again sends a fresh link. A gdpr-admin's request runs at once and
    replaces a waiting one."""
    user_id = _require_user(x_user_id)
    return await submit_erasure_job(request.app, user_id, x_requested_by or user_id, x_public_base_url)


async def submit_erasure_job(app, user_id: str, requested_by: str, base_url: str | None, *,
                             agent_id: str | None = None, confirm: bool = True) -> ErasureSubmitResponse:
    """The erasure request itself, also made when a gdpr-admin approves an
    authorized agent's request (agent_id; confirm=False for a power of
    attorney, which needs no word from the data subject)."""
    orchestrator: ErasureOrchestrator = app.state.orchestrator
    confirmation: RequestConfirmation = app.state.request_confirmation
    retained = await orchestrator.retained_records()

    existing = await orchestrator.find_active_or_completed_job(user_id)
    if existing is not None and existing.status == JobStatus.DEFERRED:
        return await _deferred(orchestrator, existing.job_id, user_id, retained)
    if existing is not None and existing.status in (
        JobStatus.PENDING, JobStatus.IN_PROGRESS, JobStatus.COMPLETED, JobStatus.PARTIAL_FAILURE,
    ):
        if existing.status == JobStatus.COMPLETED:
            return ErasureSubmitResponse(job_id=existing.job_id, status="already_erased", exception_fields=retained)
        return ErasureSubmitResponse(
            job_id=existing.job_id, status=existing.status.value,
            estimated_completion_at=existing.estimated_completion_at, exception_fields=retained,
        )

    agent = agent_id is not None
    email = await _confirmation_email(confirmation, user_id, requested_by, base_url, agent=agent) if confirm else None
    if agent and confirm and not email:
        raise HTTPException(status_code=409, detail=AGENT_UNCONFIRMABLE)   # never run without the subject's word
    if email:
        if (existing is not None and existing.status == JobStatus.PENDING_CONFIRMATION
                and existing.agent_id == agent_id):
            job_id = existing.job_id                      # asked again: a fresh link replaces the old one
        else:
            await confirmation.supersede(user_id, JobType.ERASURE.value)
            job_id = (await orchestrator.create_job(user_id, requested_by, status=JobStatus.PENDING_CONFIRMATION,
                                                    agent_id=agent_id)).job_id
        expires_at = await _send_link(confirmation, JobType.ERASURE.value, job_id, email, base_url, agent=agent)
        return ErasureSubmitResponse(job_id=job_id, status=JobStatus.PENDING_CONFIRMATION.value,
                                     confirmation_expires_at=expires_at, exception_fields=retained)
    await confirmation.supersede(user_id, JobType.ERASURE.value)

    if await active_hold(orchestrator.pool, user_id) is not None:
        job = await orchestrator.create_job(user_id, requested_by, status=JobStatus.DEFERRED, agent_id=agent_id)
        return await _deferred(orchestrator, job.job_id, user_id, retained)

    job = await orchestrator.create_job(user_id, requested_by, agent_id=agent_id)
    start_erasure(app, job.job_id)
    return ErasureSubmitResponse(
        job_id=job.job_id, status="pending", estimated_completion_at=job.estimated_completion_at,
        exception_fields=retained,
    )


async def _confirmation_email(confirmation: RequestConfirmation, user_id: str, requested_by: str,
                              base_url: str | None, *, agent: bool = False) -> str | None:
    """PRIV-X2: the address to confirm with, or None to run at once. 503 when the
    account's email can't be read -- never skipped on a transient failure."""
    try:
        return await confirmation.needed(user_id, requested_by, base_url, agent=agent)
    except Exception as exc:  # Keycloak lookup: UserNotFound, ConsentStoreError, httpx errors alike
        logger.error("could not read the account's email for a confirmation: %s", exc)
        raise HTTPException(status_code=503, detail="Could not read your account's email address; "
                                                    "try again later") from exc


async def _send_link(confirmation: RequestConfirmation, job_type: str, job_id: str, email: str,
                     base_url: str, *, agent: bool = False) -> datetime:
    try:
        return await confirmation.send_link(job_type, job_id, email, base_url, agent=agent)
    except EmailNotSent as exc:
        raise HTTPException(status_code=503, detail="The confirmation email could not be sent; "
                                                    "try again later") from exc


async def _deferred(
    orchestrator: ErasureOrchestrator, job_id: str, user_id: str, retained: list[str],
) -> ErasureSubmitResponse:
    """The ticket's {"status": "DEFERRED", "reason": "legal_hold", "hold_until": ...}.
    hold_until is null once the hold has ended but the daily expiry job
    hasn't run the erasure yet."""
    hold = await active_hold(orchestrator.pool, user_id)
    return ErasureSubmitResponse(
        job_id=job_id, status="DEFERRED", reason="legal_hold",
        hold_until=hold.hold_until if hold else None, exception_fields=retained,
    )


def start_erasure(app, job_id: str) -> None:
    """Run one erasure job in the background, tracked until it finishes."""
    orchestrator: ErasureOrchestrator = app.state.orchestrator
    app.state.background_tasks.add(job_id)
    asyncio.create_task(_run_and_untrack(app, orchestrator, job_id))


async def _run_and_untrack(app, orchestrator: ErasureOrchestrator, job_id: str) -> None:
    try:
        await orchestrator.run(job_id)
    finally:
        app.state.background_tasks.discard(job_id)


@router.post("/confirm/{token}", response_model=ConfirmResponse)
async def confirm_erasure(token: str, request: Request):
    """PRIV-X2: the emailed link was used -- start the erasure. A legal hold
    placed meanwhile still defers it (ErasureOrchestrator.run checks)."""
    confirmation: RequestConfirmation = request.app.state.request_confirmation
    try:
        done = await confirmation.confirm(JobType.ERASURE.value, token)
    except ConfirmationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    # Two quick submits can leave two links: once one is used, the other stops working.
    await confirmation.supersede(done.user_id, JobType.ERASURE.value, keep=done.job_id)
    start_erasure(request.app, done.job_id)
    return ConfirmResponse(job_id=done.job_id, job_type=done.job_type, status=JobStatus.PENDING.value,
                           confirmed_at=done.confirmed_at)


# BF05-9: job ids are UUIDs (gdpr_erasure_jobs.job_id is a UUID column). Typing
# them here answers a malformed id with 422 before any query -- it used to reach
# asyncpg and come back as a 500 carrying the driver's error text.
@router.get("/jobs/{job_id}")
async def get_job(job_id: uuid.UUID, request: Request):
    orchestrator: ErasureOrchestrator = request.app.state.orchestrator
    job = await orchestrator.get_job(str(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.post("/jobs/{job_id}/retry")
async def retry_job(job_id: uuid.UUID, request: Request):
    orchestrator: ErasureOrchestrator = request.app.state.orchestrator
    job_id = str(job_id)
    job = await orchestrator.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.PARTIAL_FAILURE:
        raise HTTPException(status_code=409, detail=f"Job is {job.status.value}, not eligible for retry")
    # PRIV-X4: a retry deletes data too, so a legal hold stops it as well --
    # decided under the lock placing a hold takes.
    hold, claimed = await orchestrator.claim_retry(job_id, job.user_id)
    if hold is not None:
        raise HTTPException(
            status_code=409,
            detail=f"The user is under a legal hold until {hold.hold_until.isoformat()}; retry once it ends",
        )
    if not claimed:
        raise HTTPException(status_code=409, detail="Job is already being retried")
    return await orchestrator.retry(job_id)
