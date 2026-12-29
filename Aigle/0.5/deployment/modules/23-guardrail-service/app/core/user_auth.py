"""CF-3 / GRD-X2: user (admin) authentication for Module 23's admin routes.

Admin routes -- policy CRUD (`/guardrail/policies*`, `/guardrail/{policy_id}`) and the global
switches (`/guardrail/system/*`) -- require TWO identities on the same request:

  * `Authorization: Bearer <service token>`: the calling workload. Already enforced for every
    route by ServiceAuthMiddleware (app/core/service_auth.py), which sets
    `request.state.service_id`.
  * `X-User-Authorization: Bearer <user JWT>`: the human behind the call, forwarded by the
    gateway (module 13 guardrail.py). Enforced here.

`require_guardrail_admin` (a FastAPI dependency mounted on the admin routers in app/main.py):
  1. the service must be in ADMIN_ALLOWED_CLIENTS (default `svc-13-api-gateway`), so another
     workload (e.g. svc-07-aiml, which only needs /guardrail/policy/decide) cannot reach admin
     routes even if it obtains a user token;
  2. the user token is verified by raptor-keycloak-api (`GET /admin/keycloak/user/authenticate`,
     token forwarded as Bearer): signature, exp, issuer, and "not a service account";
  3. the verified realm roles must contain ADMIN_ROLE (default `guardrail-admin`).

401 = no / malformed user credential, or keycloak-api rejected it.
403 = valid user without the role, a service token in the user slot, or a non-allowed service.
503 = keycloak-api unreachable / unusable answer. Fail closed: never allow.

Like ServiceAuthMiddleware, this is a no-op unless SERVICE_AUTH_ENABLED is true, so dev setups
without Keycloak keep working. Positive answers are cached briefly (keyed by a SHA-256 of the
token, never the token). Tokens are never logged; only the subject/username and outcome are.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any

import httpx
from fastapi import HTTPException, Request, status

from app.core.config import get_settings
from app.core.service_auth import parse_allowlist

logger = logging.getLogger(__name__)

USER_AUTH_HEADER = "x-user-authorization"
_VERIFY_TIMEOUT = 5.0
_CACHE_MAX = 512
_DEFAULT_REALM = "dhtsolution"

# Tests replace this with an httpx.MockTransport; production uses the default transport.
_transport: httpx.AsyncBaseTransport | None = None
# sha256(token) -> (verified body, monotonic expiry)
_cache: dict[str, tuple[dict[str, Any], float]] = {}


def reset_cache() -> None:
    _cache.clear()


def describe(settings: Any) -> str:
    """One line stating how admin (user) auth is configured (no secrets)."""
    if not settings.service_auth_enabled:
        return "[user-auth] disabled (SERVICE_AUTH_ENABLED is not true): admin routes need no user token"
    return (f"[user-auth] enabled on admin routes: verify_url={settings.user_auth_verify_url.strip()} "
            f"role={settings.admin_role!r} "
            f"admin_clients={sorted(parse_allowlist(settings.admin_allowed_clients)) or 'any authenticated service'}")


def _fail(code: int, detail: str) -> HTTPException:
    headers = {"WWW-Authenticate": 'Bearer realm="user"'} if code == status.HTTP_401_UNAUTHORIZED else None
    return HTTPException(status_code=code, detail=detail, headers=headers)


def _user_token(request: Request) -> str:
    raw = request.headers.get(USER_AUTH_HEADER)
    if raw is None:
        raise _fail(401, "Missing X-User-Authorization (admin routes need the calling user's token)")
    scheme, _, token = raw.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise _fail(401, "Malformed X-User-Authorization header")
    return token


async def _verify(settings: Any, token: str) -> dict[str, Any]:
    """Ask raptor-keycloak-api whether `token` is a valid end-user token; return its body."""
    key = hashlib.sha256(token.encode()).hexdigest()
    now = time.monotonic()
    hit = _cache.get(key)
    if hit is not None and hit[1] > now:
        return hit[0]
    _cache.pop(key, None)

    url = settings.user_auth_verify_url.strip()
    try:
        async with httpx.AsyncClient(timeout=_VERIFY_TIMEOUT, transport=_transport) as client:
            resp = await client.get(url, params={"realm_name": _DEFAULT_REALM},
                                    headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as exc:
        logger.debug("[user-auth] verifier unreachable: %s", type(exc).__name__)
        raise _fail(503, "Authentication service unavailable") from None

    if resp.status_code == 401:
        raise _fail(401, "Invalid user token")
    if resp.status_code == 403:
        raise _fail(403, "X-User-Authorization must carry a user token, not a service token")
    if resp.status_code != 200:
        logger.debug("[user-auth] verifier error HTTP %s", resp.status_code)
        raise _fail(503, "Authentication service unavailable")
    try:
        body = resp.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("roles"), list):
        raise _fail(503, "Authentication service unavailable")
    if body.get("authenticated") is not True or not body.get("subject"):
        raise _fail(401, "User token not authenticated")

    cache_seconds = max(0.0, float(settings.service_auth_cache_seconds))
    ttl = min(cache_seconds, float(body["expires_in"])) if isinstance(body.get("expires_in"), (int, float)) \
        else cache_seconds
    if ttl > 0:
        if len(_cache) >= _CACHE_MAX:
            _cache.clear()
        _cache[key] = (body, now + ttl)
    return body


async def require_guardrail_admin(request: Request) -> None:
    """Dependency for admin routers: verified service (by the middleware) + verified admin user."""
    settings = get_settings()
    if not settings.service_auth_enabled:
        return

    service_id = getattr(request.state, "service_id", None)
    allowed = parse_allowlist(settings.admin_allowed_clients)
    if allowed and service_id not in allowed:
        logger.warning("[user-auth] denied 403 %s: service %r may not call admin routes",
                       request.url.path, service_id)
        raise _fail(403, "This service may not call admin routes")

    token = _user_token(request)
    try:
        body = await _verify(settings, token)
    except HTTPException as exc:
        logger.warning("[user-auth] denied %s %s: %s (service=%s)", exc.status_code, request.url.path,
                       exc.detail, service_id)
        raise

    roles = body.get("roles") or []
    if settings.admin_role not in roles:
        logger.warning("[user-auth] denied 403 %s: user %s lacks role %r (service=%s)",
                       request.url.path, body.get("username") or body.get("subject"), settings.admin_role,
                       service_id)
        raise _fail(403, f"Requires the {settings.admin_role} role")

    request.state.admin_subject = body.get("subject")
    request.state.admin_username = body.get("username")
    logger.info("[user-auth] admin %s %s by user=%s via service=%s", request.method, request.url.path,
                body.get("username") or body.get("subject"), service_id)
