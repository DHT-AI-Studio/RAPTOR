"""GD-1 / VIE01-246: GDPR/CCPA erasure — public gateway surface.

Module 13 is the only externally-reachable service in this deployment
(same pattern as every other router here); Module 33 (the orchestrator)
and modules 04/25/26's own GDPR endpoints are internal-only. This router
does the JWT + gdpr-admin role check, then proxies to Module 33 presenting
X-Internal-Token -- Module 33 has no session of its own to authenticate
the caller with, so it trusts that shared secret instead.
"""
from __future__ import annotations

import base64
import html
import logging
import re
import uuid
from datetime import date, datetime
from typing import Any, Literal

import httpx
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.api.dependencies import get_current_user, get_http_client
from app.core.client_ip import client_ip
from app.core.config import Settings, get_settings, public_base_url
from app.core.problem import (
    problem_response,
    request_id,
    unreachable_http_exception,
    upstream_http_exception,
)

_logger = logging.getLogger(__name__)
router = APIRouter(tags=["GDPR"])

# Unlike the two POST endpoints below (explicitly "(authenticated as self)"
# and "(requires gdpr-admin Keycloak role)" per the ticket), GET .../jobs/
# {job_id} states no auth requirement at all -- deliberately: self-erasure
# disables the submitter's own account and revokes their session as step 2
# of the erasure sequence, before the job even finishes, so requiring a
# still-valid JWT here would make it impossible for the very user who
# requested their own erasure to ever confirm it completed. The job_id
# itself (a securely random UUID, returned once, only to the submitter or
# the DPO who acted on their behalf) is the access control instead -- the
# same pattern as a package-tracking number or a payment-status link.
public_router = APIRouter(tags=["GDPR"])

# BF05-9: the public route has no login to throttle by, so it is limited per
# client address (the socket address, never X-Forwarded-For -- see
# config.public_url). The limit is read per request from settings.
# key_style="endpoint": slowapi's default ("url") would give every distinct
# job id its own budget, which is exactly what guessing ids needs.
limiter = Limiter(key_func=get_remote_address, key_style="endpoint")

# OpenAPI says what the id is; the value itself is parsed by _parse_job_id,
# not by FastAPI, whose default 422 body would echo the caller's input back.
_JOB_ID_PATH = Path(..., description="Erasure job id (UUID)", json_schema_extra={"format": "uuid"})

_INVALID_JOB_ID = "Invalid erasure job id"
_JOB_NOT_FOUND = "Erasure job not found"
_PRIVACY_UNAVAILABLE = "Privacy service unavailable"


def _parse_job_id(raw: str) -> uuid.UUID | None:
    """The job id as a UUID, or None. Only the canonical str() of the result
    is ever put into a Module 33 URL, so an id such as `..` -- which httpx
    would normalise into a different internally-authenticated path -- can
    never be forwarded."""
    try:
        return uuid.UUID(raw)
    except (ValueError, AttributeError, TypeError):
        return None


def _job_id_dependency(kind: str):
    """Path dependency for the authenticated job routes (erasure retry, export,
    DSAR): the {job_id} as a UUID, or 400 `Invalid <kind> job id`."""
    message = f"Invalid {kind} job id"
    path = Path(..., description=f"{kind[:1].upper()}{kind[1:]} job id (UUID)",
                json_schema_extra={"format": "uuid"})

    def _job_id(job_id: str = path) -> uuid.UUID:
        parsed = _parse_job_id(job_id)
        if parsed is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=message)
        return parsed

    return _job_id


_erasure_job_id = _job_id_dependency("erasure")
_export_job_id = _job_id_dependency("export")
_dsar_job_id = _job_id_dependency("DSAR")


def _public_job_error(request: Request, status_code: int, message: str) -> JSONResponse:
    """A fixed message plus the request id, as a problem document -- never anything Module 33 said."""
    return problem_response(request, status_code, message, headers={"X-Request-ID": request_id(request)})


def _is_gdpr_admin(payload: dict[str, Any]) -> bool:
    roles = payload.get("realm_access", {}).get("roles", [])
    return "gdpr-admin" in roles


def _headers(settings: Settings, user_id: str, requested_by: str | None = None) -> dict[str, str]:
    headers = {"X-Internal-Token": settings.gdpr_internal_token, "X-User-ID": user_id}
    if requested_by:
        headers["X-Requested-By"] = requested_by
    return headers


def _self_headers(request: Request, settings: Settings, user_id: str) -> dict[str, str]:
    """PRIV-X2: a user's own erasure/export also tells Module 33 where the
    emailed confirmation link must point (GATEWAY_PUBLIC_URL, BF05-12)."""
    return {**_headers(settings, user_id), "X-Public-Base-URL": public_base_url(str(request.base_url), settings)}


async def _forward(client: httpx.AsyncClient, settings: Settings, method: str, path: str, **kwargs) -> dict[str, Any]:
    return (await _forward_response(client, settings, method, path, **kwargs)).json()


async def _forward_response(client: httpx.AsyncClient, settings: Settings, method: str, path: str, **kwargs) -> httpx.Response:
    """Like _forward, but keeps Module 33's own success status code -- for routes
    whose success status itself carries meaning (DSAR's 200 vs 202). Errors are
    mapped like every other upstream error (upstream_http_exception)."""
    try:
        resp = await client.request(method, f"{settings.privacy_compliance_url}{path}", timeout=settings.request_timeout, **kwargs)
        resp.raise_for_status()
        return resp
    except httpx.HTTPStatusError as exc:
        raise upstream_http_exception(exc.response) from exc
    except httpx.RequestError as exc:
        raise unreachable_http_exception(exc) from exc


# ── BF05-25 / VIE01-450: the success responses in the OpenAPI document ──────
#
# Docs only (responses=, not response_model=): every route still answers
# Module 33's JSON as it came. Each model lists the reply's top-level fields:
# a mirror of Module 33's model of the same name, or of the dict its route
# builds (GdprPage, GdprJobsSummary, ProcessingRecords, CcpaProcessingRecords).
# Nested objects stay plain objects, and Module 33's enums plain strings.
# tests/unit/test_openapi_gdpr_responses.py reads Module 33's source to catch
# the two drifting apart.

class LegalHold(BaseModel):
    id: int
    user_id: str
    reason: str
    authority: str
    placed_at: datetime
    hold_until: date
    released_at: datetime | None = None


class LegalHoldList(BaseModel):
    holds: list[LegalHold]


class ConsentResponse(BaseModel):
    purposes: list[dict[str, Any]]


class ConsentUpdateResponse(BaseModel):
    id: str
    granted: bool
    changed: bool
    erasure_job_id: str | None = None


class ErasureSubmitResponse(BaseModel):
    job_id: str
    status: str
    estimated_completion_at: datetime | None = None
    reason: str | None = None
    hold_until: date | None = None
    confirmation_expires_at: datetime | None = None
    exception_fields: list[str] = Field(default_factory=list)


class ExportSubmitResponse(BaseModel):
    job_id: str
    status: str
    confirmation_expires_at: datetime | None = None


class ErasureJob(BaseModel):
    job_id: str
    user_id: str
    requested_at: datetime
    requested_by: str
    status: str
    store_statuses: dict[str, str] = Field(default_factory=dict)
    completed_at: datetime | None = None
    notes: str | None = None
    estimated_completion_at: datetime | None = None
    confirmation_expires_at: datetime | None = None
    confirmed_at: datetime | None = None
    agent_id: str | None = None
    evidence: dict[str, Any] | None = None


class ExportJob(BaseModel):
    job_id: str
    user_id: str
    requested_at: datetime
    requested_by: str
    status: str
    notes: str | None = None
    completed_at: datetime | None = None
    download_url: str | None = None
    download_urls: list[str] | None = None
    size_bytes: int | None = None
    expires_at: datetime | None = None
    confirmation_expires_at: datetime | None = None
    confirmed_at: datetime | None = None
    agent_id: str | None = None


class RetentionPolicyListResponse(BaseModel):
    policies: list[dict[str, Any]]


class RetentionDryRunResponse(BaseModel):
    counts: dict[str, int]
    as_of: datetime


class DSARReport(BaseModel):
    user_id: str
    generated_at: datetime
    data_categories: dict[str, Any]
    consent_status: dict[str, Any]
    retention_summary: dict[str, Any]
    ccpa_category: str
    ccpa_source: str
    ccpa_sells_data: bool
    rights: dict[str, Any]
    unavailable_fields: dict[str, str] = Field(default_factory=dict)
    stores_failed: list[str] = Field(default_factory=list)


class DSARPendingResponse(BaseModel):
    job_id: str
    status: str


class DSARJob(BaseModel):
    job_id: str
    user_id: str
    requested_at: datetime
    requested_by: str
    status: str
    completed_at: datetime | None = None
    notes: str | None = None
    result: dict[str, Any] | None = None
    expires_at: datetime | None = None


class RectifyResponse(BaseModel):
    fields_updated: list[str]
    propagation_status: str = "complete"


class RestrictionStatus(BaseModel):
    user_id: str
    restricted: bool
    restricted_at: datetime | None = None
    lifted_at: datetime | None = None
    reason: str | None = None


class ObjectResponse(BaseModel):
    purposes_stopped: list[str]
    data_deleted: bool = False


class GdprPage(BaseModel):
    """One page of GET /audit-log, /audit-log/my or /jobs, newest first."""

    total: int
    page: int
    page_size: int
    items: list[dict[str, Any]]


class GdprJobsSummary(BaseModel):
    by_type: dict[str, dict[str, int]]
    partial_failure: int
    stuck: dict[str, int]
    stuck_hours: float


class ProcessingRecords(BaseModel):
    schema_version: str
    generated_at: date
    controller: dict[str, Any]
    record_of_processing_activities: list[dict[str, Any]]


class CcpaProcessingRecords(BaseModel):
    schema_version: str
    generated_at: date
    framework: str
    sells_data: bool
    shares_data_for_cross_context_behavioral_advertising: bool
    business: dict[str, Any]
    categories_of_personal_information_collected: list[dict[str, Any]]


def _passthrough(model: Any) -> dict[str, Any]:
    """`responses=` entry for a reply this gateway passes on from Module 33 unchanged."""
    return {"model": model, "description": "Module 33's reply, passed on unchanged"}


@router.post(
    "/erasure",
    summary="Submit a GDPR/CCPA erasure request for yourself",
    description="Deletes all personal data associated with your account across every RAPTOR data store, "
                "within 30 days (GDPR Article 17 / CCPA § 1798.105). Submitting for an already-erased "
                "account returns the previous job instead of starting a new one. Under a legal hold the "
                "request is deferred until the hold ends (`status: DEFERRED`, `reason`, `hold_until`). "
                "`exception_fields` lists the data kept by law, with its retention and legal basis.\n\n"
                "When email confirmation is set up, the request answers `status: pending_confirmation` with "
                "`confirmation_expires_at`, and nothing is deleted until you open the link emailed to you "
                "and press confirm (24h). Submitting again sends a fresh link.",
    responses={200: _passthrough(ErasureSubmitResponse)},
)
async def submit_self_erasure(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    user_id = current_user["sub"]
    return await _forward(client, settings, "POST", "/erasure", headers=_self_headers(request, settings, user_id))


@router.post(
    "/erasure/{user_id}",
    summary="Submit a GDPR/CCPA erasure request for another user (gdpr-admin only)",
    description="Same as POST /gdpr/erasure, but on behalf of any user_id. Requires the `gdpr-admin` Keycloak realm role.",
    responses={200: _passthrough(ErasureSubmitResponse)},
)
async def submit_admin_erasure(
    user_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "POST", "/erasure", headers=_headers(settings, user_id, requested_by=current_user["sub"]))


@public_router.get(
    "/erasure/jobs/{job_id}",
    summary="Get an erasure job's status",
    description="No login required -- the job_id itself (a securely random UUID, "
                "returned once at submission time) is the access control. This is "
                "deliberate: self-erasure disables the submitter's own account and "
                "session as step 2 of the process, before the job finishes, so "
                "requiring a still-valid login here would make it impossible for a "
                "user to ever confirm their own erasure completed.\n\n"
                "Errors carry a fixed `detail` and the `request_id` (also in the `X-Request-ID` header): "
                "400 the id is not a UUID, 404 no such erasure job, 502 the privacy service is unavailable.\n\n"
                "**Rate limit:** per client IP, `GATEWAY_GDPR_PUBLIC_JOB_RATE_LIMIT` (default 30/minute); 429 above it.",
    responses={200: _passthrough(ErasureJob)},
)
@limiter.limit(lambda: get_settings().gdpr_public_job_rate_limit)
async def get_erasure_job(
    request: Request,
    job_id: str = _JOB_ID_PATH,
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    parsed = _parse_job_id(job_id)
    if parsed is None:
        return _public_job_error(request, status.HTTP_400_BAD_REQUEST, _INVALID_JOB_ID)
    try:
        resp = await client.request(
            "GET", f"{settings.privacy_compliance_url}/erasure/jobs/{parsed}",
            headers={"X-Internal-Token": settings.gdpr_internal_token}, timeout=settings.request_timeout,
        )
    except httpx.RequestError as exc:
        _logger.warning("public erasure-job lookup: privacy service unreachable (%s) request_id=%s",
                        type(exc).__name__, request_id(request))
        return _public_job_error(request, status.HTTP_502_BAD_GATEWAY, _PRIVACY_UNAVAILABLE)
    if resp.status_code == status.HTTP_404_NOT_FOUND:
        return _public_job_error(request, status.HTTP_404_NOT_FOUND, _JOB_NOT_FOUND)
    if resp.status_code != status.HTTP_200_OK:
        # Module 33's own status/text stay in the server log; the public caller
        # only learns that the lookup could not be done.
        _logger.warning("public erasure-job lookup: privacy service answered %s request_id=%s body=%.200s",
                        resp.status_code, request_id(request), resp.text)
        return _public_job_error(request, status.HTTP_502_BAD_GATEWAY, _PRIVACY_UNAVAILABLE)
    try:
        return resp.json()
    except ValueError:
        _logger.warning("public erasure-job lookup: non-JSON 200 from privacy service request_id=%s",
                        request_id(request))
        return _public_job_error(request, status.HTTP_502_BAD_GATEWAY, _PRIVACY_UNAVAILABLE)


# ── PRIV-X2: email confirmation of a user's own erasure or export ──────────
#
# The emailed link opens a page (GET) whose button confirms (POST). A GET that
# confirmed by itself would be triggered by mail scanners that open every link
# before the user does. No login: the signed, single-use token is the second
# factor (the first was the JWT the request was made with), and a self-erasure
# may already have ended that session. Rate-limited per client IP like the job
# lookup above.

_CONFIRM_KINDS = ("erasure", "export")
_CONFIRM_TOKEN = re.compile(r"^[A-Za-z0-9_-]{1,64}(?:\.[A-Za-z0-9_-]{1,64}){4}$")
_CONFIRM_ERRORS = {
    status.HTTP_404_NOT_FOUND: "Unknown confirmation link",
    status.HTTP_409_CONFLICT: "This link was already used, or a newer request replaced it",
    status.HTTP_410_GONE: "This link has expired; submit the request again",
}
_CONFIRM_WHAT = {
    "erasure": ("Delete your account and data",
                "This deletes your RAPTOR account and all your personal data. It cannot be undone."),
    "export": ("Export your data", "This prepares a download of all your RAPTOR personal data."),
}
# The token is in the URL: never cache the page or send it on as a Referer.
_PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'",
}


def _page(status_code: int, title: str, text: str, button: str | None = None) -> HTMLResponse:
    form = (f'<form method="post"><button type="submit">{html.escape(button)}</button></form>'
            if button else "")
    body = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1"></head>'
            '<body style="font-family:sans-serif;max-width:32rem;margin:3rem auto;padding:0 1rem">'
            f'<h1>{html.escape(title)}</h1><p>{html.escape(text)}</p>{form}</body></html>')
    return HTMLResponse(body, status_code=status_code, headers=_PAGE_HEADERS)


def _confirm_target(kind: str, token: str) -> bool:
    return kind in _CONFIRM_KINDS and bool(_CONFIRM_TOKEN.match(token))


@public_router.get(
    "/{kind}/confirm/{token}",
    summary="Confirmation page of a user's own erasure or export (the emailed link)",
    description="An HTML page with a confirm button, which POSTs to the same URL. Opening it changes nothing. "
                "`kind` is `erasure` or `export`.",
    response_class=HTMLResponse,
)
@limiter.limit(lambda: get_settings().gdpr_public_job_rate_limit)
async def confirmation_page(request: Request, kind: str, token: str):
    if not _confirm_target(kind, token):
        return _page(status.HTTP_404_NOT_FOUND, "Link not valid", _CONFIRM_ERRORS[status.HTTP_404_NOT_FOUND])
    title, text = _CONFIRM_WHAT[kind]
    return _page(status.HTTP_200_OK, title, f"{text} Press the button to confirm.", button="Confirm")


@public_router.post(
    "/{kind}/confirm/{token}",
    summary="Confirm a user's own erasure or export",
    description="Starts the request the emailed link belongs to. No login: the single-use token is the "
                "credential. Answers JSON, or an HTML page to a browser's form submission. "
                "404 unknown link, 409 already used or replaced by a newer request, 410 expired (24h), "
                "502 the privacy service is unavailable.\n\n"
                "**Rate limit:** per client IP, `GATEWAY_GDPR_PUBLIC_JOB_RATE_LIMIT`; 429 above it.",
)
@limiter.limit(lambda: get_settings().gdpr_public_job_rate_limit)
async def confirm_request(
    request: Request,
    kind: str,
    token: str,
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    browser = "text/html" in request.headers.get("accept", "")

    def fail(code: int, message: str):
        if browser:
            return _page(code, "Not confirmed", message)
        return _public_job_error(request, code, message)

    if not _confirm_target(kind, token):
        return fail(status.HTTP_404_NOT_FOUND, _CONFIRM_ERRORS[status.HTTP_404_NOT_FOUND])
    try:
        resp = await client.request(
            "POST", f"{settings.privacy_compliance_url}/{kind}/confirm/{token}",
            headers={"X-Internal-Token": settings.gdpr_internal_token}, timeout=settings.request_timeout,
        )
    except httpx.RequestError as exc:
        _logger.warning("confirmation: privacy service unreachable (%s) request_id=%s",
                        type(exc).__name__, request_id(request))
        return fail(status.HTTP_502_BAD_GATEWAY, _PRIVACY_UNAVAILABLE)
    if resp.status_code in _CONFIRM_ERRORS:
        return fail(resp.status_code, _CONFIRM_ERRORS[resp.status_code])
    try:
        body = resp.json() if resp.status_code == status.HTTP_200_OK else None
    except ValueError:
        body = None
    if not isinstance(body, dict):
        _logger.warning("confirmation: privacy service answered %s request_id=%s body=%.200s",
                        resp.status_code, request_id(request), resp.text)
        return fail(status.HTTP_502_BAD_GATEWAY, _PRIVACY_UNAVAILABLE)
    if browser:
        done = "Your erasure has started." if kind == "erasure" else "Your export is being prepared."
        return _page(status.HTTP_200_OK, "Confirmed", f"{done} Request id: {body.get('job_id', '')}")
    return body


@router.post(
    "/erasure/jobs/{job_id}/retry",
    summary="Retry the stores still failed on a PARTIAL_FAILURE job (gdpr-admin only)",
    description="409 while the user is under a legal hold: the retry would delete data the hold keeps.",
    responses={200: _passthrough(ErasureJob)},
)
async def retry_erasure_job(
    job_id: uuid.UUID = Depends(_erasure_job_id),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "POST", f"/erasure/jobs/{job_id}/retry", headers={"X-Internal-Token": settings.gdpr_internal_token})


# ── GD-2 / VIE01-247: data portability export ───────────────────────────────
#
# Unlike erasure's GET .../jobs/{job_id}, export's poll endpoint stays
# JWT-gated: submitting an export doesn't disable the submitter's account or
# revoke their session the way erasure's step 2 does, so there's no
# self-lockout problem to design around here. Ownership is checked
# explicitly (job.user_id must match the caller, unless gdpr-admin) rather
# than trusting the job_id alone as the credential.

# POST only (BF05-9). GD-2 / VIE01-247 also had GET start a job, but curl,
# Swagger and browsers collapse GET .../export/jobs/.. into GET .../export on
# the client side, so a mistyped status poll silently started a new export --
# and the gateway cannot tell that request from a real one. GET /export is 405.
@router.post(
    "/export",
    summary="Submit a GDPR/CCPA data export request for yourself",
    description="Assembles a downloadable ZIP of your personal data across every RAPTOR data store "
                "(GDPR Article 20 / CCPA § 1798.100). Always starts a fresh export job.\n\n"
                "When email confirmation is set up, the job waits (`status: pending_confirmation`) until you "
                "open the link emailed to you and press confirm (24h); a new request replaces a waiting one.",
    responses={200: _passthrough(ExportSubmitResponse)},
)
async def submit_self_export(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    user_id = current_user["sub"]
    return await _forward(client, settings, "POST", "/export", headers=_self_headers(request, settings, user_id))


@router.post(
    "/export/{user_id}",
    summary="Submit a GDPR/CCPA data export request for another user (gdpr-admin only)",
    description="Same as POST /gdpr/export, but on behalf of any user_id. Requires the `gdpr-admin` Keycloak realm role.",
    responses={200: _passthrough(ExportSubmitResponse)},
)
async def submit_admin_export(
    user_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "POST", "/export", headers=_headers(settings, user_id, requested_by=current_user["sub"]))


@router.get(
    "/export/jobs/{job_id}",
    summary="Get an export job's status and, once completed, its download URL(s)",
    responses={200: _passthrough(ExportJob)},
)
async def get_export_job(
    job_id: uuid.UUID = Depends(_export_job_id),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    job = await _forward(client, settings, "GET", f"/export/jobs/{job_id}", headers={"X-Internal-Token": settings.gdpr_internal_token})
    # PRIV-X2: an authorized agent whose request a gdpr-admin approved gets the export too.
    if current_user["sub"] not in (job.get("user_id"), job.get("agent_id")) and not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This export job belongs to a different user")
    return job


# ── PRIV-X2: CCPA authorized agents (Cal. Code Regs. tit. 11 § 7063) ────────
#
# A signed-in user acting for someone else asks for that person's erasure or
# export, uploading the authorization they signed (a PDF). A gdpr-admin
# reviews it within 10 business days; on approval the data subject confirms
# by email (unless the admin recorded a power of attorney), and the agent can
# follow the job -- and download an export -- with their own login.

_PDF_MAGIC = b"%PDF-"


def _agent_request_id(request_id: str = Path(..., description="Authorized-agent request id (UUID)",
                                               json_schema_extra={"format": "uuid"})) -> uuid.UUID:
    parsed = _parse_job_id(request_id)
    if parsed is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid authorized-agent request id")
    return parsed


def _require_gdpr_admin(current_user: dict[str, Any]) -> None:
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")


@router.post(
    "/authorized-agent",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit an erasure or export request as a CCPA authorized agent",
    description="Multipart form: `subject_email` (the data subject's account email), `request_type` "
                "(`erasure` or `export`) and `document`, the authorization the data subject signed, as a PDF "
                "(at most `GATEWAY_GDPR_AGENT_DOCUMENT_MAX_BYTES`, default 10 MB). Answers 202 "
                "`pending_review` -- the same whether or not the email belongs to an account. A gdpr-admin "
                "reviews it within 10 business days (`review_due_at`). Once approved, the data subject is "
                "emailed a confirmation link (unless a power of attorney was recorded); follow it with "
                "GET /gdpr/authorized-agent/requests/{request_id}, which then gives the `job_id`.\n\n"
                "400 not a PDF, a bad email, or your own account (use POST /gdpr/erasure or /gdpr/export); "
                "413 document too large; 503 the request could not be stored.\n\n"
                "**Rate limit:** per client IP, `GATEWAY_GDPR_AGENT_RATE_LIMIT` (default 10/hour); 429 above it.",
)
@limiter.limit(lambda: get_settings().gdpr_agent_rate_limit)
async def submit_agent_request(
    request: Request,
    subject_email: str = Form(..., min_length=3, max_length=320),
    request_type: Literal["erasure", "export"] = Form(...),
    document: UploadFile = File(..., description="The signed authorization (PDF)"),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    limit = settings.gdpr_agent_document_max_bytes
    data = await document.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"The authorization document must be at most {limit} bytes")
    if not data.startswith(_PDF_MAGIC):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The authorization document must be a PDF")
    body = {"subject_email": subject_email, "request_type": request_type,
            "document_base64": base64.b64encode(data).decode()}
    return await _forward(client, settings, "POST", "/authorized-agent", json=body,
                          headers=_headers(settings, current_user["sub"]))


@router.get(
    "/authorized-agent/requests",
    summary="List your own authorized-agent requests",
    description="Your requests as an authorized agent, the latest first: status (`pending_review`, `approved`, "
                "`rejected`), the review deadline, and once approved the `job_id` (the erasure job, public at "
                "GET /gdpr/erasure/jobs/{job_id}, or the export job at GET /gdpr/export/jobs/{job_id}).",
)
async def list_agent_requests(
    limit: int = Query(100, ge=1, le=500),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "GET", "/authorized-agent/requests", params={"limit": limit},
                          headers=_headers(settings, current_user["sub"]))


@router.get(
    "/authorized-agent/requests/{request_id}",
    summary="Get one of your own authorized-agent requests",
    description="404 when the request is not yours.",
)
async def get_agent_request(
    request_id: uuid.UUID = Depends(_agent_request_id),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "GET", f"/authorized-agent/requests/{request_id}",
                          headers=_headers(settings, current_user["sub"]))


@router.get(
    "/admin/authorized-agents",
    summary="List authorized-agent requests for review (gdpr-admin only)",
    description="`status`: `pending_review` (default; the soonest due first, `overdue` past the 10-business-day "
                "deadline), `approved`, `rejected` or `all`. Each shows the agent, the data subject's email and "
                "whether it matched an account (`subject_found`), and the document's size and SHA-256. "
                "Requires the `gdpr-admin` Keycloak realm role.",
)
async def list_agent_requests_for_review(
    status_filter: Literal["pending_review", "approved", "rejected", "all"] = Query("pending_review", alias="status"),
    limit: int = Query(100, ge=1, le=500),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    _require_gdpr_admin(current_user)
    return await _forward(client, settings, "GET", "/admin/authorized-agents",
                          params={"status": status_filter, "limit": limit},
                          headers={"X-Internal-Token": settings.gdpr_internal_token})


@router.get(
    "/admin/authorized-agents/{request_id}/document",
    summary="Download the signed authorization of an authorized-agent request (gdpr-admin only)",
    description="The PDF the agent uploaded, as an attachment. Requires the `gdpr-admin` Keycloak realm role.",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
async def get_agent_document(
    request_id: uuid.UUID = Depends(_agent_request_id),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    _require_gdpr_admin(current_user)
    resp = await _forward_response(client, settings, "GET", f"/admin/authorized-agents/{request_id}/document",
                                   headers={"X-Internal-Token": settings.gdpr_internal_token})
    # Uploaded by someone else: download it, never render it in the gateway's origin.
    return Response(content=resp.content, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="authorization-{request_id}.pdf"',
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "sandbox",
    })


class AgentApproveBody(BaseModel):
    power_of_attorney: bool = Field(False, description="The agent holds a power of attorney (Cal. Prob. Code "
                                                       "§§ 4121-4130): run without the data subject confirming.")
    note: str | None = Field(None, max_length=2000)


class AgentRejectBody(BaseModel):
    note: str = Field(..., min_length=1, max_length=2000, description="Why; seen by gdpr-admins only.")


@router.post(
    "/admin/authorized-agents/{request_id}/approve",
    summary="Approve an authorized-agent request (gdpr-admin only)",
    description="Makes the erasure or export request for the data subject, recorded with the agent "
                "(`agent_id`). The data subject is emailed a confirmation link first (`job_status: "
                "pending_confirmation`) unless `power_of_attorney` is true. 409 with `detail.error`: "
                "`already_reviewed`, `no_matching_account` (reject it instead), `own_request` (you are its agent) "
                "or `confirmation_unavailable` -- no email can be sent to the data subject (email not set up, or "
                "no address on the account); the request keeps waiting, and is never run unconfirmed. 503 the "
                "email could not be sent (still waiting; approve again). Requires the `gdpr-admin` Keycloak "
                "realm role.",
)
async def approve_agent_request(
    request: Request,
    body: AgentApproveBody,
    request_id: uuid.UUID = Depends(_agent_request_id),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    _require_gdpr_admin(current_user)
    return await _forward(client, settings, "POST", f"/admin/authorized-agents/{request_id}/approve",
                          json=body.model_dump(), headers={
                              "X-Internal-Token": settings.gdpr_internal_token,
                              "X-Requested-By": current_user["sub"],
                              "X-Public-Base-URL": public_base_url(str(request.base_url), settings),
                          })


@router.post(
    "/admin/authorized-agents/{request_id}/reject",
    summary="Reject an authorized-agent request (gdpr-admin only)",
    description="`note` (required) says why. 409 `already_reviewed`, or `own_request` (you are its agent). "
                "Requires the `gdpr-admin` Keycloak realm role.",
)
async def reject_agent_request(
    body: AgentRejectBody,
    request_id: uuid.UUID = Depends(_agent_request_id),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    _require_gdpr_admin(current_user)
    return await _forward(client, settings, "POST", f"/admin/authorized-agents/{request_id}/reject",
                          json=body.model_dump(), headers={"X-Internal-Token": settings.gdpr_internal_token,
                                                           "X-Requested-By": current_user["sub"]})


# ── GD-3 / VIE01-248: data retention policy engine ──────────────────────────
#
# All three routes require the gdpr-admin role -- unlike erasure/export,
# there's no "self" variant here (a retention policy isn't a per-user
# resource). The ticket's own text says "GET /api/0.5/gdpr/retention/...";
# the version is not hardcoded here: like every other route, these are
# mounted at /api/{GATEWAY_API_VERSION}/gdpr/... (0.5 by default).

@router.get(
    "/retention/policy",
    summary="Get the current data retention policy table (gdpr-admin only)",
    responses={200: _passthrough(RetentionPolicyListResponse)},
)
async def get_retention_policy(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "GET", "/retention/policy", headers={"X-Internal-Token": settings.gdpr_internal_token})


@router.put(
    "/retention/policy",
    summary="Update one or more retention policy rows (gdpr-admin only)",
    responses={200: _passthrough(RetentionPolicyListResponse)},
)
async def update_retention_policy(
    updates: list[dict[str, Any]],
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(
        client, settings, "PUT", "/retention/policy", json=updates,
        headers={"X-Internal-Token": settings.gdpr_internal_token, "X-Requested-By": current_user["sub"]},
    )


@router.get(
    "/retention/policy/dry-run",
    summary="Count records that WOULD be deleted if enforcement ran now (gdpr-admin only, read-only)",
    responses={200: _passthrough(RetentionDryRunResponse)},
)
async def dry_run_retention_policy(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "GET", "/retention/policy/dry-run", headers={"X-Internal-Token": settings.gdpr_internal_token})


# ── GD-4 / VIE01-249: data subject access request (right of access) ─────────
#
# A normal account's DSAR is answered synchronously (200, the report
# itself); one with more than GD_DSAR_ASYNC_THRESHOLD indexed items -- or
# whose assembly overruns Module 33's sync budget -- gets 202
# {job_id, status: "pending"} instead, polled via GET /dsar/jobs/{job_id}.
# Module 33's status code is passed through unchanged so a client can tell
# the two apart without inspecting the body. The poll endpoint stays
# JWT-gated with an ownership check, same as export's and for the same
# reason: a DSAR doesn't revoke the requester's session.

async def _dsar(client: httpx.AsyncClient, settings: Settings, headers: dict[str, str]) -> JSONResponse:
    resp = await _forward_response(client, settings, "GET", "/dsar", headers=headers)
    return JSONResponse(status_code=resp.status_code, content=resp.json())


@router.get(
    "/dsar",
    summary="Get a summary of all personal data RAPTOR holds about you",
    description="Structured summary (counts and categories, not content) of your personal data across every "
                "RAPTOR data store (GDPR Article 15 / CCPA § 1798.100). 200 with the report for a normal "
                "account; 202 with {job_id, status: \"pending\"} for an account with more than 10k indexed "
                "items -- poll GET /gdpr/dsar/jobs/{job_id}.",
    responses={200: _passthrough(DSARReport), 202: _passthrough(DSARPendingResponse)},
)
async def get_self_dsar(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _dsar(client, settings, _headers(settings, current_user["sub"]))


@router.get(
    "/dsar/jobs/{job_id}",
    summary="Get an async DSAR job's status and, once completed, its report",
    responses={200: _passthrough(DSARJob)},
)
async def get_dsar_job(
    job_id: uuid.UUID = Depends(_dsar_job_id),
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    job = await _forward(client, settings, "GET", f"/dsar/jobs/{job_id}", headers={"X-Internal-Token": settings.gdpr_internal_token})
    if job.get("user_id") != current_user["sub"] and not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This DSAR job belongs to a different user")
    return job


@router.get(
    "/dsar/{user_id}",
    summary="Get the personal-data summary for another user (gdpr-admin only)",
    description="Same as GET /gdpr/dsar, but for any user_id. Requires the `gdpr-admin` Keycloak realm role.",
    responses={200: _passthrough(DSARReport), 202: _passthrough(DSARPendingResponse)},
)
async def get_admin_dsar(
    user_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _dsar(client, settings, _headers(settings, user_id, requested_by=current_user["sub"]))


# ── GD-5 / VIE01-250: consent management ────────────────────────────────────
#
# Self only -- consent is the data subject's own choice, so there's no
# gdpr-admin variant. The caller's address (client_ip) goes to Module 33 as
# X-Forwarded-For, which stores only its SHA-256 in gdpr_consent_history.

class ConsentUpdate(BaseModel):
    granted: bool


def _consent_headers(settings: Settings, request: Request, user_id: str) -> dict[str, str]:
    headers = _headers(settings, user_id)
    address = client_ip(request)
    if address:
        headers["X-Forwarded-For"] = address
    return headers


@router.get(
    "/consent",
    summary="Get your consent for each data processing purpose",
    description="memory, analytics, benchmark, voice_recording, face_detection and voice_clone -- each with granted, "
                "granted_at and a description (GDPR Article 7).",
    responses={200: _passthrough(ConsentResponse)},
)
async def get_consent(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "GET", "/consent", headers=_headers(settings, current_user["sub"]))


@router.put(
    "/consent/{purpose}",
    summary="Grant or withdraw your consent for one data processing purpose",
    description="Withdrawing memory, benchmark, voice_recording, face_detection or voice_clone consent also deletes "
                "that purpose's data (a partial erasure -- your account stays); the response carries the erasure "
                "job's id. face_detection: your faces, face groups and named people are deleted, and face detection, "
                "seed photos and People Search stop. voice_clone: your cloned-voice speaker embeddings are deleted, "
                "and voice cloning stops.",
    responses={200: _passthrough(ConsentUpdateResponse)},
)
async def put_consent(
    purpose: str,
    body: ConsentUpdate,
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(
        client, settings, "PUT", f"/consent/{purpose}", json=body.model_dump(),
        headers=_consent_headers(settings, request, current_user["sub"]),
    )


# ── GD-7 / VIE01-252: data access audit log ─────────────────────────────────
#
# Records are written by AuditMiddleware (app/middlewares/audit_middleware.py)
# for every request to a personal-data route; Module 33 stores them. The
# admin listing is gdpr-admin only; /audit-log/my is always scoped to the
# caller's own JWT sub, never a caller-chosen id.

@router.get(
    "/audit-log",
    summary="Data access audit log (gdpr-admin only)",
    description="Every recorded access to personal data, newest first. Filters: `user_id` (whose data), "
                "`from`/`to` (ISO 8601). Paginated with `page` / `page_size` (max 1000).",
    responses={200: _passthrough(GdprPage)},
)
async def get_audit_log(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(
        client, settings, "GET", "/audit-log", params=dict(request.query_params),
        headers={"X-Internal-Token": settings.gdpr_internal_token},
    )


@router.get(
    "/audit-log/my",
    summary="Who accessed your personal data",
    description="Accesses to your own data, newest first: accessor (shown as a SHA-256 hash when it wasn't you), "
                "endpoint and time. Paginated with `page` / `page_size` (max 1000).",
    responses={200: _passthrough(GdprPage)},
)
async def get_my_audit_log(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    params = {k: v for k, v in request.query_params.items() if k in ("page", "page_size")}
    return await _forward(
        client, settings, "GET", "/audit-log/my", params=params,
        headers=_headers(settings, current_user["sub"]),
    )


# ── V05-10 / VIE01-364: operator view of every GDPR job ─────────────────────
#
# Erasure, export, DSAR and consent-withdrawal jobs in one list -- to find
# partial failures (with the stores still failing) and stuck jobs, instead
# of opening one job id at a time. gdpr-admin only.

@router.get(
    "/jobs",
    summary="List GDPR jobs for operators (gdpr-admin only)",
    description="Erasure, export, DSAR and consent-withdrawal jobs, newest first, each with `failed_stores`. "
                "Filters: `type`, `status` (e.g. `partial_failure`), `user_id`, `from`/`to` (ISO 8601, on "
                "requested_at), `stuck_hours` (only jobs still pending/in progress after that many hours). "
                "Paginated with `page` / `page_size` (max 1000). Retry a failed erasure with "
                "POST /gdpr/erasure/jobs/{job_id}/retry.",
    responses={200: _passthrough(GdprPage)},
)
async def list_jobs(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(
        client, settings, "GET", "/jobs", params=dict(request.query_params),
        headers={"X-Internal-Token": settings.gdpr_internal_token},
    )


@router.get(
    "/jobs/summary",
    summary="GDPR job counts by type and status (gdpr-admin only)",
    description="How many jobs of each type are in each status, the total in `partial_failure`, and how many "
                "are stuck (still pending/in progress after `stuck_hours`, default 24).",
    responses={200: _passthrough(GdprJobsSummary)},
)
async def get_jobs_summary(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    params = {k: v for k, v in request.query_params.items() if k == "stuck_hours"}
    return await _forward(
        client, settings, "GET", "/jobs/summary", params=params,
        headers={"X-Internal-Token": settings.gdpr_internal_token},
    )


# ── PRIV-X3 / VIE01-357: rectification, restriction, objection ─────────────
#
# Rectification (Art. 16): your own Keycloak profile -- email, firstName,
# lastName, one field per request. There is no separate ArcadeDB user
# profile to propagate to: a user's name and email are stored in Keycloak
# only. Restriction (Art. 18): self-service on, gdpr-admin only to lift;
# while on, every write request outside /gdpr/* is refused with 451 (see
# app/middlewares/processing_restriction.py). Objection (Art. 21): stops one
# purpose's future processing (its consent is withdrawn) without deleting
# past data -- unlike PUT /consent/{purpose}=false, which also erases it.

class RectifyBody(BaseModel):
    field: str
    value: str


class RestrictBody(BaseModel):
    reason: str | None = None


class LiftRestrictionBody(BaseModel):
    user_id: str


class ObjectBody(BaseModel):
    processing_purpose: str


@router.post(
    "/rectify",
    summary="Correct your own profile data (GDPR Article 16)",
    description="One field per request: `email`, `firstName` or `lastName` (your Keycloak profile -- the only "
                "place RAPTOR stores them). A changed email is marked unverified. Response: `fields_updated`, "
                "`propagation_status`. An email change is refused (409) while the server has no mail server to "
                "send the verification link; ask an administrator instead.",
    responses={200: _passthrough(RectifyResponse)},
)
async def rectify(
    body: RectifyBody,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "POST", "/rectify", json=body.model_dump(),
                          headers=_headers(settings, current_user["sub"]))


@router.post(
    "/restrict",
    summary="Restrict processing of your data (GDPR Article 18)",
    description="While restricted, every write request you make (uploads, chat, processing, ...) is refused with "
                "451 `{\"reason\": \"processing_restricted\"}`; reads and your GDPR rights (export, erasure, "
                "consent, objection) stay available. Only a gdpr-admin can lift it. Restricting again while "
                "restricted returns the restriction in force.",
    responses={200: _passthrough(RestrictionStatus)},
)
async def restrict(
    body: RestrictBody | None = None,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "POST", "/restrict", json=(body or RestrictBody()).model_dump(),
                          headers=_headers(settings, current_user["sub"]))


@router.post(
    "/restrict/lift",
    summary="Lift a user's processing restriction (gdpr-admin only)",
    description="Body: `user_id` (whose restriction). 404 if that user isn't restricted. "
                "Requires the `gdpr-admin` Keycloak realm role.",
    responses={200: _passthrough(RestrictionStatus)},
)
async def lift_restriction(
    body: LiftRestrictionBody,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "POST", "/restrict/lift", json=body.model_dump(),
                          headers={"X-Internal-Token": settings.gdpr_internal_token,
                                   "X-Requested-By": current_user["sub"]})


@router.post(
    "/object",
    summary="Object to one processing purpose (GDPR Article 21)",
    description="`processing_purpose`: memory, analytics, benchmark, voice_recording, face_detection or voice_clone. "
                "Stops future processing "
                "for that purpose (its consent is withdrawn) but does not delete past data -- request an "
                "erasure for that. Response: `purposes_stopped`, `data_deleted: false`.",
    responses={200: _passthrough(ObjectResponse)},
)
async def object_to_processing(
    body: ObjectBody,
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "POST", "/object", json=body.model_dump(),
                          headers=_consent_headers(settings, request, current_user["sub"]))


# ── PRIV-X6: CCPA/CPRA consumer rights ─────────────────────────────────────
#
# Correction (§ 1798.106), limiting the use of sensitive personal information
# (§ 1798.121) and opting out of sale/sharing (§ 1798.120), self only. Module
# 33 owns the state (Keycloak attributes + gdpr_consent_history) and records
# every request with its 45-day response deadline. Under /gdpr/ so a
# restricted user keeps these rights and the access log records them.

class CcpaCorrectBody(BaseModel):
    field: str
    value: str = Field(min_length=1, max_length=255)  # Module 33's CorrectRequest bounds


class CcpaLimitBody(BaseModel):
    limit: bool = True


@router.post(
    "/ccpa/correct",
    summary="Correct your personal information (CCPA § 1798.106)",
    description="Same rules as POST /gdpr/rectify -- one of `email`, `firstName` or `lastName` per request -- "
                "recorded as a CCPA correction request. Response: `request_id`, `status`, `fields_corrected`, "
                "`requested_at`, `response_due_by` (45 days), `completed_at`.",
)
async def ccpa_correct(
    body: CcpaCorrectBody,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "POST", "/ccpa/correct", json=body.model_dump(),
                          headers=_headers(settings, current_user["sub"]))


@router.post(
    "/ccpa/limit-sensitive",
    summary="Limit the use of your sensitive personal information (CCPA § 1798.121)",
    description="Turns voice recording, face detection, voice cloning and benchmark storage off, and keeps them "
                "off -- granting them is refused (409) and benchmark schema uploads, runs and optimizations "
                "are refused (403) -- until you lift the limit with `{\"limit\": false}`. Stored data is not "
                "deleted; request an erasure for that. Response: `sensitive_limit`, `changed`, "
                "`purposes_stopped`, `data_deleted: false`, `categories`.",
)
async def ccpa_limit_sensitive(
    request: Request,
    body: CcpaLimitBody | None = None,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "POST", "/ccpa/limit-sensitive",
                          json=(body or CcpaLimitBody()).model_dump(),
                          headers=_consent_headers(settings, request, current_user["sub"]))


@router.post(
    "/ccpa/opt-out-of-sale",
    summary="Opt out of the sale or sharing of your personal information (CCPA § 1798.120)",
    description="RAPTOR sells and shares no personal information; this records your choice. Repeating it "
                "changes nothing. Response: `opted_out`, `changed`, `sells_data: false`, "
                "`shares_data_for_cross_context_behavioral_advertising: false`.",
)
async def ccpa_opt_out_of_sale(
    request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "POST", "/ccpa/opt-out-of-sale",
                          headers=_consent_headers(settings, request, current_user["sub"]))


@router.get(
    "/ccpa/privacy-rights",
    summary="Your CCPA rights status",
    description="Opt-out of sale, sensitive-data limit and the purposes it covers, your CCPA requests with "
                "their deadlines, and your erasure/export/DSAR requests.",
)
async def ccpa_privacy_rights(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    return await _forward(client, settings, "GET", "/ccpa/privacy-rights",
                          headers=_headers(settings, current_user["sub"]))


# ── PRIV-X4 / VIE01-358: legal holds and erasure exceptions ────────────────
#
# A gdpr-admin places a legal hold (GDPR Art. 17(3)) on a user. While it is
# active, POST /erasure answers {"status": "DEFERRED", "reason": "legal_hold",
# "hold_until": ...} and records the request; Module 33's daily expiry job
# runs it once the hold ends. Every erasure response lists in
# exception_fields the data kept by law, with its legal basis.

class LegalHoldBody(BaseModel):
    user_id: str
    reason: str
    hold_until: date
    authority: str


@router.post(
    "/admin/legal-hold",
    summary="Place a legal hold on a user's erasure (gdpr-admin only)",
    description="Body: `user_id`, `reason` (e.g. `regulatory_audit`), `hold_until` (a future date; the hold "
                "ends at its start, UTC) and `authority` (e.g. `DPO`). Until then an erasure request for that "
                "user is deferred, not carried out. 409 if the user already has an open hold, is being erased "
                "or was erased. Requires the `gdpr-admin` Keycloak realm role.",
    responses={200: _passthrough(LegalHold)},
)
async def place_legal_hold(
    body: LegalHoldBody,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "POST", "/admin/legal-hold", json=body.model_dump(mode="json"),
                          headers={"X-Internal-Token": settings.gdpr_internal_token,
                                   "X-Requested-By": current_user["sub"]})


@router.get(
    "/admin/legal-holds",
    summary="List active legal holds (gdpr-admin only)",
    description="Every legal hold in force now, the soonest to end first. Requires the `gdpr-admin` Keycloak "
                "realm role.",
    responses={200: _passthrough(LegalHoldList)},
)
async def list_legal_holds(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "GET", "/admin/legal-holds",
                          headers={"X-Internal-Token": settings.gdpr_internal_token})

# ── PRIV-X5: re-applying erasures after a backup restore ───────────────────
#
# Restoring 03 rolls back gdpr_erasure_jobs with everything else, so the
# erasures completed after the backup are exported first (the ledger) and
# carried out again afterwards (docs/_internal/backup-restore-v0.5.md).

_LEDGER_MAX = 1000  # as Module 33's MAX_LEDGER_ENTRIES


class ReapplyBody(BaseModel):
    since: datetime | None = None
    erasures: list[dict[str, Any]] | None = Field(None, max_length=_LEDGER_MAX)


@router.get(
    "/admin/erasure/ledger",
    summary="Export completed erasures before a backup restore (gdpr-admin only)",
    description="Every completed erasure job (completed at or after `since`, if given), oldest first, as "
                "`{exported_at, since, erasures: [...]}`. Export it before restoring a backup and keep it until "
                "POST /gdpr/admin/erasure/reapply has used it -- it lists erased users' ids. "
                "Requires the `gdpr-admin` Keycloak realm role.",
)
async def export_erasure_ledger(
    since: datetime | None = None,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    params = {"since": since.isoformat()} if since else None
    return await _forward(client, settings, "GET", "/admin/erasure/ledger", params=params,
                          headers={"X-Internal-Token": settings.gdpr_internal_token})


@router.post(
    "/admin/erasure/reapply",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Carry out completed erasures again after a backup restore (gdpr-admin only)",
    description="Body: exactly one of `erasures` (the `erasures` of the ledger exported before the restore, at "
                f"most {_LEDGER_MAX} per request) or `since` (re-erase every user whose erasure completed since "
                "then, from the jobs still in the database -- when 03 was not restored). Ledger records the "
                "restore lost are put back; each user then gets a new erasure job, run one at a time in the "
                "background. Answers 202 with `records_restored`, `jobs` and `skipped` (an erasure running now, "
                "or a legal hold). Requires the `gdpr-admin` Keycloak realm role.",
)
async def reapply_erasures(
    body: ReapplyBody,
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    resp = await _forward_response(client, settings, "POST", "/admin/erasure/reapply",
                                   json=body.model_dump(mode="json", exclude_none=True),
                                   headers={"X-Internal-Token": settings.gdpr_internal_token,
                                            "X-Requested-By": current_user["sub"]})
    return JSONResponse(status_code=resp.status_code, content=resp.json())


# ── GD-9 / VIE01-xxx: Article 30 Record of Processing Activities (RoPA) ─────
#
# Read-only registry of all processing activities -- gdpr-admin only,
# no "self" variant (a RoPA is a controller-level record, not per-user).
# CCPA equivalent is a separate endpoint with sells_data: false hardcoded.

@router.get(
    "/processing-records",
    summary="Get the Article 30 Record of Processing Activities (gdpr-admin only)",
    description="Returns the controller's full RoPA as required by GDPR Article 30. "
                "Requires the `gdpr-admin` Keycloak realm role.",
    responses={200: _passthrough(ProcessingRecords)},
)
async def get_processing_records(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "GET", "/processing-records",
                          headers={"X-Internal-Token": settings.gdpr_internal_token})


@router.get(
    "/processing-records/ccpa",
    summary="Get the CCPA equivalent of the processing records (gdpr-admin only)",
    description="Same as GET /gdpr/processing-records but shaped for CCPA: sells_data is always false. "
                "Requires the `gdpr-admin` Keycloak realm role.",
    responses={200: _passthrough(CcpaProcessingRecords)},
)
async def get_processing_records_ccpa(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
):
    if not _is_gdpr_admin(current_user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Requires the gdpr-admin role")
    return await _forward(client, settings, "GET", "/processing-records/ccpa",
                          headers={"X-Internal-Token": settings.gdpr_internal_token})

