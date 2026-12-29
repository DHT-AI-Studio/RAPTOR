"""PRIV-X6: refuse benchmark schema uploads, runs and optimizations while the
caller's CCPA sensitive-data limit is on (the ticket excludes a limited user's
benchmark runs).

The limit is a Keycloak user attribute only Module 33 reads, so it is asked
through Module 33's GET /ccpa/sensitive-limit/status, once per request. A
lookup that fails denies (503), the same as ConsentCheck.
"""
from __future__ import annotations

import logging
from typing import Any

import httpx
from fastapi import Depends, HTTPException

from app.api.dependencies import get_current_user, get_http_client
from app.core.config import Settings, get_settings

_logger = logging.getLogger(__name__)
_TIMEOUT = 5.0


async def require_no_sensitive_limit(
    current_user: dict[str, Any] = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
) -> None:
    user_id = current_user["sub"]
    try:
        resp = await client.get(
            f"{settings.privacy_compliance_url}/ccpa/sensitive-limit/status",
            headers={"X-Internal-Token": settings.gdpr_internal_token, "X-User-ID": user_id},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        limited = resp.json()["sensitive_limit"]
        if not isinstance(limited, bool):
            raise TypeError("sensitive_limit is not a boolean")
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        _logger.error("CCPA sensitive-limit check failed for user=%s -- denying: %s", user_id, exc)
        raise HTTPException(status_code=503, detail={"error": "CCPA_LIMIT_CHECK_UNAVAILABLE",
                                                     "message": "the CCPA sensitive-data limit could not be checked"}) from exc
    if limited:
        raise HTTPException(status_code=403, detail={
            "error": "PERMISSION_DENIED",
            "message": "benchmark is off under your CCPA limit on sensitive personal information"})
