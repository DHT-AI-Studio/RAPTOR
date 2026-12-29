"""Shared internal-caller auth for every route in this service.

This service has no JWT/session verification of its own -- it's never reachable
from outside the raptor network, only from Module 13 (training submit/status/
list/cancel/delete) and Module 22 (local inference, for scoring a just-trained
model). X-Branch-ID is only trusted when it comes with the shared secret both
sides hold; without a correct token, X-Branch-ID is just an unverified claim
anyone on the internal network could send. Empty configured token means this
service rejects every call rather than silently trusting an unauthenticated one.

Keyed by branch_id, not the bare sub: same convention as the rest of the platform
(09-12/13's processing-cache ownership, storage_service.py, kafka_service.py, ...)
-- today every caller's branch_id equals their JWT sub, but the two are kept
distinct for when they stop being the same (e.g. several users sharing one branch).
"""
from __future__ import annotations

from fastapi import Header, HTTPException

from ..config import settings


def require_caller_identity(
    x_internal_token: str | None = Header(None, alias="X-Internal-Token"),
    x_branch_id: str | None = Header(None, alias="X-Branch-ID"),
) -> str:
    if not settings.training_internal_token or x_internal_token != settings.training_internal_token:
        raise HTTPException(status_code=401, detail="Missing or invalid X-Internal-Token")
    if not x_branch_id:
        raise HTTPException(status_code=400, detail="Missing X-Branch-ID")
    return x_branch_id
