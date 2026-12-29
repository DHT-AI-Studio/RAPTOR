"""PRIV-X6: internal CCPA/CPRA endpoints -- correction (§ 1798.106), limiting
the use of sensitive personal information (§ 1798.121), opt-out of sale or
sharing (§ 1798.120) and the user's current CCPA rights status.

Identity comes from the X-User-ID Module 13 injects after its own JWT check --
same trust pattern as rights.py. X-Forwarded-For is the end user's; only its
SHA-256 is stored. Never reachable from outside the raptor network
(X-Internal-Token, on the router).
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Header, HTTPException, Request
from keycloak.exceptions import KeycloakError

from app.models.ccpa import (
    CorrectRequest,
    CorrectResponse,
    LimitSensitiveRequest,
    LimitSensitiveResponse,
    OptOutResponse,
    PrivacyRightsResponse,
    SensitiveLimitStatus,
)
from app.services.ccpa_service import CcpaService
from app.services.consent_store import ConsentStoreError, UserNotFound, hash_ip
from app.services.rights_service import RightsError

logger = logging.getLogger("privacy_compliance.ccpa_router")
router = APIRouter(prefix="/ccpa", tags=["ccpa"])


def _require_user(x_user_id: str | None) -> str:
    if not x_user_id:
        raise HTTPException(status_code=400, detail="Missing X-User-ID header")
    return x_user_id


def _service(request: Request) -> CcpaService:
    return request.app.state.ccpa_service


async def _call(coro):
    try:
        return await coro
    except RightsError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except UserNotFound:
        raise HTTPException(status_code=404, detail="User not found in Keycloak")
    except ConsentStoreError as exc:
        logger.error("ccpa write not persisted: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    except KeycloakError as exc:
        if exc.response_code == 409:  # e.g. the new email belongs to another account
            raise HTTPException(status_code=409, detail="Keycloak rejected the change: value already in use")
        logger.error("Keycloak call failed: %s", exc)
        raise HTTPException(status_code=502, detail="Keycloak request failed")


@router.post("/correct", response_model=CorrectResponse)
async def correct(body: CorrectRequest, request: Request, x_user_id: str = Header(None, alias="X-User-ID")):
    """Same rules as POST /rectify (one of email, firstName, lastName per request),
    recorded as a CCPA correction with its 45-day response deadline."""
    return await _call(_service(request).correct(_require_user(x_user_id), body.field, body.value))


@router.post("/limit-sensitive", response_model=LimitSensitiveResponse)
async def limit_sensitive(
    request: Request,
    body: LimitSensitiveRequest | None = None,
    x_user_id: str = Header(None, alias="X-User-ID"),
    x_forwarded_for: str = Header(None, alias="X-Forwarded-For"),
):
    """Turns voice recording, face detection, voice cloning and benchmark storage
    off and keeps them off until the limit is lifted ({"limit": false}). Stored
    data is not deleted -- that is an erasure request."""
    user_id = _require_user(x_user_id)
    limit = body.limit if body else True
    return await _call(_service(request).limit_sensitive(user_id, limit, hash_ip(x_forwarded_for)))


@router.post("/opt-out-of-sale", response_model=OptOutResponse)
async def opt_out_of_sale(
    request: Request,
    x_user_id: str = Header(None, alias="X-User-ID"),
    x_forwarded_for: str = Header(None, alias="X-Forwarded-For"),
):
    """RAPTOR sells and shares no personal information; this records the user's
    choice as evidence. Idempotent."""
    user_id = _require_user(x_user_id)
    return await _call(_service(request).opt_out_of_sale(user_id, hash_ip(x_forwarded_for)))


@router.get("/privacy-rights", response_model=PrivacyRightsResponse)
async def privacy_rights(request: Request, x_user_id: str = Header(None, alias="X-User-ID")):
    return await _call(_service(request).privacy_rights(_require_user(x_user_id)))


@router.get("/sensitive-limit/status", response_model=SensitiveLimitStatus)
async def sensitive_limit_status(request: Request, x_user_id: str = Header(None, alias="X-User-ID")):
    """Module 13 asks this before a benchmark schema upload, run or optimization:
    the ticket excludes a limited user's benchmark runs."""
    limited = await _call(_service(request).is_limited(_require_user(x_user_id)))
    return SensitiveLimitStatus(sensitive_limit=limited)
