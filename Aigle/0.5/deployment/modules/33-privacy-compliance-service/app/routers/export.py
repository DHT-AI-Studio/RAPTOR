"""GD-2 / VIE01-247: internal export endpoints.

Identity comes from headers Module 13 injects after its own JWT check --
same trust pattern erasure.py already uses. This router is never reachable
from outside the raptor network.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import APIRouter, Header, HTTPException, Request

from app.models.job import ConfirmResponse, ExportSubmitResponse, JobStatus, JobType
from app.routers.erasure import _confirmation_email, _send_link
from app.services.export_orchestrator import ExportOrchestrator
from app.services.request_confirmation import (
    AGENT_UNCONFIRMABLE,
    ConfirmationError,
    RequestConfirmation,
)

logger = logging.getLogger("privacy_compliance.export_router")
router = APIRouter(prefix="/export", tags=["export"])


def _require_user(x_user_id: str | None) -> str:
    if not x_user_id:
        raise HTTPException(status_code=400, detail="Missing X-User-ID header")
    return x_user_id


@router.post("", response_model=ExportSubmitResponse)
async def submit_export(
    request: Request,
    x_user_id: str = Header(None, alias="X-User-ID"),
    x_requested_by: str = Header(None, alias="X-Requested-By"),
    x_public_base_url: str = Header(None, alias="X-Public-Base-URL"),
):
    """Submit an export job for x_user_id. Always starts a fresh job --
    unlike erasure, an export has no "already done" terminal state worth
    deduplicating against; the data may have changed since the last export.

    PRIV-X2: the user's own request waits PENDING_CONFIRMATION for the
    emailed link, and replaces any earlier one still waiting."""
    user_id = _require_user(x_user_id)
    return await submit_export_job(request.app, user_id, x_requested_by or user_id, x_public_base_url)


async def submit_export_job(app, user_id: str, requested_by: str, base_url: str | None, *,
                            agent_id: str | None = None, confirm: bool = True) -> ExportSubmitResponse:
    """The export request itself, also made when a gdpr-admin approves an
    authorized agent's request (agent_id; confirm=False for a power of attorney)."""
    orchestrator: ExportOrchestrator = app.state.export_orchestrator
    confirmation: RequestConfirmation = app.state.request_confirmation

    agent = agent_id is not None
    email = await _confirmation_email(confirmation, user_id, requested_by, base_url, agent=agent) if confirm else None
    if agent and confirm and not email:
        raise HTTPException(status_code=409, detail=AGENT_UNCONFIRMABLE)   # never run without the subject's word
    if email:
        await confirmation.supersede(user_id, JobType.EXPORT.value)
        job = await orchestrator.create_job(user_id, requested_by, status=JobStatus.PENDING_CONFIRMATION,
                                            agent_id=agent_id)
        expires_at = await _send_link(confirmation, JobType.EXPORT.value, job.job_id, email, base_url, agent=agent)
        return ExportSubmitResponse(job_id=job.job_id, status=JobStatus.PENDING_CONFIRMATION.value,
                                    confirmation_expires_at=expires_at)

    job = await orchestrator.create_job(user_id, requested_by, agent_id=agent_id)
    app.state.background_tasks.add(job.job_id)
    asyncio.create_task(_run_and_untrack(app, orchestrator, job.job_id))
    return ExportSubmitResponse(job_id=job.job_id, status="pending")


@router.post("/confirm/{token}", response_model=ConfirmResponse)
async def confirm_export(token: str, request: Request):
    """PRIV-X2: the emailed link was used -- start the export."""
    confirmation: RequestConfirmation = request.app.state.request_confirmation
    try:
        done = await confirmation.confirm(JobType.EXPORT.value, token)
    except ConfirmationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    # Two quick submits can leave two links: once one is used, the other stops working.
    await confirmation.supersede(done.user_id, JobType.EXPORT.value, keep=done.job_id)
    orchestrator: ExportOrchestrator = request.app.state.export_orchestrator
    request.app.state.background_tasks.add(done.job_id)
    asyncio.create_task(_run_and_untrack(request.app, orchestrator, done.job_id))
    return ConfirmResponse(job_id=done.job_id, job_type=done.job_type, status=JobStatus.PENDING.value,
                           confirmed_at=done.confirmed_at)


async def _run_and_untrack(app, orchestrator: ExportOrchestrator, job_id: str) -> None:
    try:
        await orchestrator.run(job_id)
    finally:
        app.state.background_tasks.discard(job_id)


@router.get("/jobs/{job_id}")
async def get_job(job_id: uuid.UUID, request: Request):  # BF05-9: 422 for a non-UUID, before any query
    orchestrator: ExportOrchestrator = request.app.state.export_orchestrator
    job = await orchestrator.get_job(str(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
