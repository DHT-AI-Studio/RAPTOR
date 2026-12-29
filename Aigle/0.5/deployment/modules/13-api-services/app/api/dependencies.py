"""Shared FastAPI dependencies for the gateway."""
from __future__ import annotations

from typing import Any

import httpx
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer

from app.core.config import Settings, get_settings
from app.core.rate_limiter import check_rate_limit, is_gpu_route
from app.core.security import check_uma_permission, verify_jwt
from app.services.storage_service import StorageService

# OAuth2 Password Flow for Swagger UI - points to SSO login endpoint
_bearer = OAuth2PasswordBearer(tokenUrl=f"/api/{get_settings().api_version}/sso/login", auto_error=True)


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Return the shared async HTTP client from app state."""
    client = getattr(request.app.state, "http_client", None)
    if not client:
        raise RuntimeError("HTTP client is not initialised")
    return client


def get_storage_service(
    client: httpx.AsyncClient = Depends(get_http_client),
    settings: Settings = Depends(get_settings),
) -> StorageService:
    """Return a StorageService instance backed by the shared HTTP client."""
    return StorageService(client, settings)


async def get_current_user(
    request: Request,
    token: str = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Validate the bearer token via JWT signature check and module 06 /auth/permission check."""
    payload = await verify_jwt(request, settings=settings)
    if "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid token payload",
        )
    await check_uma_permission(token, request.url.path)

    redis = getattr(request.app.state, "redis_client", None)
    if redis is not None:
        # BF05-23: every route counts against the general budget; GPU-backed routes also count
        # against the GPU budget. Each has its own Redis-outage policy (see config.py).
        await check_rate_limit(
            redis, payload["sub"], settings.rate_limit_per_user_per_minute,
            scope="api", fail_closed=settings.rate_limit_on_redis_failure == "closed",
        )
        if is_gpu_route(request.method, request.scope["path"], settings.api_version, settings.rate_limit_gpu_routes):
            await check_rate_limit(
                redis, payload["sub"], settings.rate_limit_gpu_per_user_per_minute,
                scope="gpu", fail_closed=settings.rate_limit_gpu_on_redis_failure == "closed",
            )

    # GD-7 / VIE01-252: the verified identity, for AuditMiddleware to read
    # once the response is ready (it never decodes tokens itself).
    request.state.user = payload
    return payload


# BF05-7 / VIE01-432: platform-wide model actions (set the default model, download models and
# datasets) need this realm role, checked here even where UMA also denies -- same pattern as
# guardrail.py's _require_guardrail_admin. The role is created in Keycloak (Module 06), not here.
MODEL_ADMIN_ROLE = "model-admin"


def has_realm_role(payload: dict[str, Any], role: str) -> bool:
    return role in ((payload.get("realm_access") or {}).get("roles") or [])


async def require_model_admin(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if not has_realm_role(current_user, MODEL_ADMIN_ROLE):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Requires the {MODEL_ADMIN_ROLE} role")
    return current_user
