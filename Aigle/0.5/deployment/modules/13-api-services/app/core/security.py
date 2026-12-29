"""Security utilities for JWT verification and permission checks via module 06 auth service."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx
import jwt
from fastapi import HTTPException, Request, status
from fastapi.security import HTTPBearer
from jwt import ExpiredSignatureError, InvalidTokenError

from app.core.config import Settings, get_settings

_logger = logging.getLogger(__name__)

bearer_scheme = HTTPBearer(auto_error=True)

# "<realm>:<kid>" -> RSA public key. Every key from a JWKS fetch is cached, not just one, so a
# token signed by either of two keys Keycloak has published during a rotation window verifies.
_jwks_keys: dict[str, Any] = {}
# realm -> last fetch time (time.monotonic()). An unknown kid triggers at most one refetch per
# realm per _JWKS_REFETCH_INTERVAL -- a forged or stale-kid token can't force unlimited calls.
_jwks_fetched_at: dict[str, float] = {}
_JWKS_REFETCH_INTERVAL = 30.0
# realm -> (event loop, lock). One lock per running loop, not a module-level asyncio.Lock() --
# a lock created under one loop is unusable from another, and tests each run their own loop.
_jwks_locks: dict[str, tuple[Any, asyncio.Lock]] = {}


# One pooled client per running loop for the per-request UMA check: reuses connections instead
# of a fresh DNS lookup + TCP connect on every gateway request.
_uma_client: tuple[Any, httpx.AsyncClient] | None = None
_UMA_RETRY_DELAY = 0.2
# Raised before the request reached module 06 (DNS, refused, stale pooled connection), so a
# second attempt is safe; a read timeout is not retried.
_UMA_TRANSIENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)


def _uma_http() -> httpx.AsyncClient:
    global _uma_client
    loop = asyncio.get_running_loop()
    if _uma_client is None or _uma_client[0] is not loop:
        # keepalive_expiry under uvicorn's 5 s keep-alive on 06, so idle connections close here first.
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=4.0)
        _uma_client = (loop, httpx.AsyncClient(timeout=5.0, limits=limits))
    return _uma_client[1]


async def close_uma_client() -> None:
    global _uma_client
    if _uma_client is not None:
        client, _uma_client = _uma_client[1], None
        await client.aclose()


def reset_jwks_cache() -> None:
    """Test-only: clear the module-level JWKS cache between tests."""
    _jwks_keys.clear()
    _jwks_fetched_at.clear()
    _jwks_locks.clear()


def _lock_for(realm: str) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    entry = _jwks_locks.get(realm)
    if entry is None or entry[0] is not loop:
        entry = (loop, asyncio.Lock())
        _jwks_locks[realm] = entry
    return entry[1]


class AuthenticationError(HTTPException):
    """HTTPException subclass for authentication failures. A 401 carries a bearer challenge."""

    def __init__(self, status_code: int, detail: str) -> None:
        headers = {"WWW-Authenticate": "Bearer"} if status_code == status.HTTP_401_UNAUTHORIZED else None
        super().__init__(status_code=status_code, detail=detail, headers=headers)


def _extract_bearer_token(request: Request) -> str:
    header = request.headers.get("Authorization")
    if not header:
        raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Missing Authorization header")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Invalid authorization scheme")
    return token


async def _get_signing_key(token: str) -> Any:
    """The RSA public key matching `token`'s kid, fetched asynchronously and cached per
    realm+kid. The realm is always this gateway's configured keycloak_realm -- never read from
    the token, so a token cannot pick which realm's JWKS gets trusted to verify it. A kid not
    yet cached triggers a JWKS fetch that caches every key in the response (Keycloak can publish
    two during a rotation window); an unknown kid right after a fetch (forged token, or a kid
    that genuinely doesn't exist) does not trigger another one until _JWKS_REFETCH_INTERVAL has
    passed for that realm."""
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Invalid token") from exc

    realm = get_settings().keycloak_realm
    kid = header.get("kid")
    cache_key = f"{realm}:{kid}"
    if kid and cache_key in _jwks_keys:
        return _jwks_keys[cache_key]

    # A burst of requests that all miss the cache at once must not each fire their own
    # Keycloak round trip -- serialize per realm and re-check the cache once inside.
    async with _lock_for(realm):
        if kid and cache_key in _jwks_keys:
            return _jwks_keys[cache_key]

        if time.monotonic() - _jwks_fetched_at.get(realm, 0.0) < _JWKS_REFETCH_INTERVAL:
            raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Unknown signing key")

        keycloak_url = get_settings().keycloak_url.rstrip("/")
        jwks_url = f"{keycloak_url}/realms/{realm}/protocol/openid-connect/certs"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(jwks_url)
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            _logger.warning("JWKS fetch from %s failed: %s", jwks_url, exc)
            raise AuthenticationError(status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication service is unavailable") from exc
        _jwks_fetched_at[realm] = time.monotonic()

        found = None
        for key in resp.json().get("keys", []):
            if key.get("use") == "sig" and key.get("kty") == "RSA" and key.get("kid"):
                parsed = jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(key))
                _jwks_keys[f"{realm}:{key['kid']}"] = parsed
                if key["kid"] == kid:
                    found = parsed

    if found is None:
        raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Unknown signing key")
    return found


async def check_uma_permission(token: str, request_path: str) -> None:
    """Call module 06 /auth/permission to verify the token has access to request_path."""
    settings = get_settings()
    url = f"{settings.auth_service_url}/auth/permission"

    async def _get() -> httpx.Response:
        return await _uma_http().get(url, params={"request_path": request_path}, headers={"Authorization": f"Bearer {token}"})

    try:
        try:
            resp = await _get()
        except _UMA_TRANSIENT as exc:
            _logger.info("UMA check for %s failed (%s), retrying once", request_path, exc)
            await asyncio.sleep(_UMA_RETRY_DELAY)
            resp = await _get()
    except Exception as exc:
        _logger.warning("Auth service unreachable for %s: %s", request_path, exc)
        raise AuthenticationError(status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication service is unavailable") from exc

    # Module 06 passes Keycloak's own answer through: 401 = the token or its session is no longer
    # valid (expired, logged out, revoked), 403 = a valid session without access to this path.
    # Keycloak's wording only goes to the log, never to the caller.
    if resp.status_code == 200:
        return
    _logger.info("UMA check for %s refused: %s %s", request_path, resp.status_code, resp.text[:500])
    if resp.status_code == 401:
        raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Session expired or ended; please log in again")
    if resp.status_code == 403:
        raise AuthenticationError(status.HTTP_403_FORBIDDEN, "You do not have permission to access this resource")
    raise AuthenticationError(status.HTTP_502_BAD_GATEWAY, "Authentication service returned an error")


async def verify_jwt(request: Request, settings: Settings | None = None) -> dict[str, Any]:
    token = _extract_bearer_token(request)
    settings = settings or get_settings()
    expected_issuer = f"{settings.keycloak_public_url.rstrip('/')}/realms/{settings.keycloak_realm}"

    try:
        public_key = await _get_signing_key(token)
        return jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            issuer=expected_issuer,
            audience=settings.keycloak_client_id,
            options={"require": ["exp", "iss", "sub"]},
        )
    except ExpiredSignatureError as exc:
        _logger.warning("JWT expired")
        raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Token expired") from exc
    except InvalidTokenError as exc:
        # VIE01-442: bad signature/issuer/audience is an invalid token too -- 401, not 403.
        _logger.warning("JWT invalid", exc_info=exc)
        raise AuthenticationError(status.HTTP_401_UNAUTHORIZED, "Invalid token") from exc
