"""PRIV-X2: internal endpoints for CCPA authorized agents (services/authorized_agent.py).

Module 13 authenticates the agent (X-User-ID) and enforces gdpr-admin on the
/admin routes, passing the admin as X-Requested-By -- the same trust pattern
as admin.py. Never reachable from outside the raptor network.
"""
from __future__ import annotations

import logging

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
)
from keycloak.exceptions import KeycloakError

from app.models.agent import (
    AgentRequest,
    AgentRequestList,
    AgentRequestReview,
    AgentRequestReviewList,
    AgentRequestStatus,
    AgentSubmitBody,
    ApproveBody,
    ApproveResponse,
    RejectBody,
)
from app.routers.erasure import submit_erasure_job
from app.routers.export import submit_export_job
from app.services.authorized_agent import (
    AgentRequestError,
    AuthorizedAgentService,
    decode_document,
    review_view,
)

logger = logging.getLogger("privacy_compliance.authorized_agent_router")
router = APIRouter(tags=["authorized-agent"])


def _service(request: Request) -> AuthorizedAgentService:
    return request.app.state.authorized_agent_service


def _header(value: str | None, name: str) -> str:
    if not value:
        raise HTTPException(status_code=400, detail=f"Missing {name} header")
    return value


def _http(exc: AgentRequestError) -> HTTPException:
    detail = {"error": exc.code, "message": exc.detail} if exc.code else exc.detail
    return HTTPException(status_code=exc.status_code, detail=detail)


# ── The agent (any signed-in user) ─────────────────────────────────────────

@router.post("/authorized-agent", response_model=AgentRequest, status_code=202)
async def submit_agent_request(
    body: AgentSubmitBody,
    request: Request,
    x_user_id: str = Header(None, alias="X-User-ID"),
):
    """The agent's request for the data subject. 202 whether or not the
    email matches an account."""
    agent_id = _header(x_user_id, "X-User-ID")
    try:
        document = decode_document(body.document_base64)
        return await _service(request).submit(agent_id, body.subject_email, body.request_type, document)
    except AgentRequestError as exc:
        raise _http(exc) from exc
    except KeycloakError as exc:
        logger.error("Keycloak lookup for an authorized-agent request failed: %s", exc)
        raise HTTPException(status_code=503, detail="Could not take the request now; try again later") from exc
    except Exception as exc:  # S3 upload or the database: botocore and asyncpg errors alike, logged
        logger.error("authorized-agent request not stored: %s", exc)
        raise HTTPException(status_code=503, detail="Could not take the request now; try again later") from exc


@router.get("/authorized-agent/requests", response_model=AgentRequestList)
async def list_own_requests(
    request: Request,
    x_user_id: str = Header(None, alias="X-User-ID"),
    limit: int = Query(100, ge=1, le=500),
):
    agent_id = _header(x_user_id, "X-User-ID")
    return AgentRequestList(requests=await _service(request).list_own(agent_id, limit))


@router.get("/authorized-agent/requests/{request_id}", response_model=AgentRequest)
async def get_own_request(request_id: str, request: Request, x_user_id: str = Header(None, alias="X-User-ID")):
    agent_id = _header(x_user_id, "X-User-ID")
    try:
        return await _service(request).get_own(agent_id, request_id)
    except AgentRequestError as exc:
        raise _http(exc) from exc


# ── The gdpr-admin ─────────────────────────────────────────────────────────

@router.get("/admin/authorized-agents", response_model=AgentRequestReviewList)
async def list_for_review(
    request: Request,
    status: str = Query("pending_review", pattern="^(pending_review|approved|rejected|all)$"),
    limit: int = Query(100, ge=1, le=500),
):
    wanted = None if status == "all" else AgentRequestStatus(status)
    return AgentRequestReviewList(requests=await _service(request).list_for_review(wanted, limit))


@router.get("/admin/authorized-agents/{request_id}/document")
async def get_document(request_id: str, request: Request):
    try:
        data = await _service(request).document(request_id)
    except AgentRequestError as exc:
        raise _http(exc) from exc
    return Response(content=data, media_type="application/pdf")


@router.post("/admin/authorized-agents/{request_id}/approve", response_model=ApproveResponse)
async def approve(
    request_id: str,
    body: ApproveBody,
    request: Request,
    background: BackgroundTasks,
    x_requested_by: str = Header(None, alias="X-Requested-By"),
    x_public_base_url: str = Header(None, alias="X-Public-Base-URL"),
):
    """Make the request for the data subject, as the agent (agent_id). The
    subject confirms by email first, unless body.power_of_attorney; when no
    email can be sent, 409 confirmation_unavailable and the request waits."""
    admin_id = _header(x_requested_by, "X-Requested-By")
    service = _service(request)
    try:
        row = await service.claim(request_id, admin_id, approve=True,
                                  power_of_attorney=body.power_of_attorney, note=body.note)
    except AgentRequestError as exc:
        raise _http(exc) from exc
    submit = submit_erasure_job if row["request_type"] == "erasure" else submit_export_job
    try:
        result = await submit(request.app, row["subject_user_id"], row["agent_id"], x_public_base_url,
                              agent_id=row["agent_id"], confirm=not row["power_of_attorney"])
    except BaseException:
        await service.release(request_id)               # still waiting: it can be approved again
        raise
    row = await service.attach_job(request_id, result.job_id)
    background.add_task(service.notify_agent, row, result.status)   # after the answer: SMTP can be slow
    return ApproveResponse(request=review_view(row), job_id=result.job_id, job_status=result.status,
                           confirmation_expires_at=result.confirmation_expires_at)


@router.post("/admin/authorized-agents/{request_id}/reject", response_model=AgentRequestReview)
async def reject(
    request_id: str,
    body: RejectBody,
    request: Request,
    background: BackgroundTasks,
    x_requested_by: str = Header(None, alias="X-Requested-By"),
):
    admin_id = _header(x_requested_by, "X-Requested-By")
    service = _service(request)
    try:
        row = await service.claim(request_id, admin_id, approve=False, note=body.note)
    except AgentRequestError as exc:
        raise _http(exc) from exc
    background.add_task(service.notify_agent, row)
    return review_view(row)
