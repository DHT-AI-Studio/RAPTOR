"""CF-3 / GRD-X2: service-to-service authentication for Module 23.

Callers present `Authorization: Bearer <token>`, a service token obtained from
raptor-keycloak-api (`GET /admin/keycloak/client/token`). This pure-ASGI middleware
does not verify the token itself: it asks raptor-keycloak-api
(`GET /admin/keycloak/client/authenticate`, the token forwarded as Bearer) and lets the
request through only when the answer is HTTP 200 with `"authenticated": true`.

401 = no / malformed credential, or keycloak-api rejected the token (expired, bad
      signature, wrong issuer ...).
403 = valid token, but not a service identity, or not in the optional allowlist.
503 = keycloak-api unreachable / answered something unusable. Fail closed: never allow.

`/health` and `/metrics` (and the interactive docs) stay open for probes and
Prometheus. The middleware does nothing unless SERVICE_AUTH_ENABLED is true, and
refuses to start if it is enabled without SERVICE_AUTH_VERIFY_URL. Positive answers
are cached briefly (keyed by a SHA-256 of the token, never the token). Tokens are
never logged; only the service id and the outcome are.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

import httpx
import jwt
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

# Exact-match only: a prefix match would let `/health/../guard/..` style paths slip through.
EXEMPT_PATHS = frozenset({"/health", "/metrics", "/", "/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"})
_VERIFY_TIMEOUT = 5.0
_CACHE_MAX = 512
_DEFAULT_REALM = "dhtsolution"


class ServiceAuthConfigError(RuntimeError):
    """SERVICE_AUTH_ENABLED is true but the configuration is incomplete."""


def parse_allowlist(raw: str) -> frozenset[str]:
    return frozenset(item.strip() for item in (raw or "").split(",") if item.strip())


def _unverified_summary(token: str) -> str:
    """What the token *claims* (header + iss/aud/azp/exp), read without trusting it, for DEBUG
    logs only. Never includes the token itself or any other claim."""
    try:
        header = jwt.get_unverified_header(token)
        claims = jwt.decode(token, options={"verify_signature": False, "verify_aud": False,
                                            "verify_exp": False, "verify_iss": False})
    except jwt.PyJWTError as exc:
        return f"unreadable token ({type(exc).__name__})"
    exp = claims.get("exp")
    remaining = f"{int(exp - time.time())}s from now" if isinstance(exp, (int, float)) else "absent"
    return (f"alg={header.get('alg')} kid={header.get('kid')} iss={claims.get('iss')!r} "
            f"aud={claims.get('aud')!r} azp={claims.get('azp')!r} client_id={claims.get('client_id')!r} "
            f"exp={remaining}")


def describe(settings: Any) -> str:
    """One line stating whether service auth is on and how it is configured (no secrets)."""
    if not settings.service_auth_enabled:
        return "[service-auth] disabled (SERVICE_AUTH_ENABLED is not true): all routes are unauthenticated"
    allowed = sorted(parse_allowlist(settings.service_auth_allowed_clients))
    return (f"[service-auth] enabled: verify_url={settings.service_auth_verify_url.strip()} "
            f"allowed_clients={allowed or 'any authenticated service'} "
            f"cache={max(0.0, float(settings.service_auth_cache_seconds))}s")


class _AuthFailure(Exception):
    def __init__(self, status: int, message: str, service: str | None = None) -> None:
        self.status = status
        self.message = message
        self.service = service


class ServiceAuthMiddleware:
    def __init__(self, app: ASGIApp, settings: Any, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.app = app
        self.enabled = bool(settings.service_auth_enabled)
        self._transport = transport  # tests inject httpx.MockTransport; production uses the default
        self._cache: dict[str, tuple[str, float]] = {}
        if not self.enabled:
            logger.info(describe(settings))
            return
        self.verify_url = settings.service_auth_verify_url.strip()
        self.allowed = parse_allowlist(settings.service_auth_allowed_clients)
        self.cache_seconds = max(0.0, float(settings.service_auth_cache_seconds))
        if not self.verify_url:
            raise ServiceAuthConfigError("SERVICE_AUTH_ENABLED=true but not configured: SERVICE_AUTH_VERIFY_URL")
        logger.info(describe(settings))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.enabled or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "http" and scope.get("path") in EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return

        if logger.isEnabledFor(logging.DEBUG):
            auth = next((v for n, v in scope.get("headers") or [] if n == b"authorization"), None)
            logger.debug("[service-auth] %s %s from %s: Authorization header %s",
                         scope.get("method", "WS"), scope.get("path"), (scope.get("client") or ("?",))[0],
                         "absent" if auth is None else f"present (scheme={auth.decode('latin-1').split(' ')[0]!r})")
        try:
            service_id = await self._authenticate(scope)
        except _AuthFailure as failure:
            logger.warning(
                "[service-auth] denied %s %s: %s%s",
                failure.status,
                scope.get("path"),
                failure.message,
                f" (service={failure.service})" if failure.service else "",
            )
            await self._reject(scope, receive, send, failure)
            return

        logger.debug("[service-auth] accepted %s as service=%s", scope.get("path"), service_id)
        scope.setdefault("state", {})["service_id"] = service_id
        await self.app(scope, receive, send)

    async def _authenticate(self, scope: Scope) -> str:
        token = self._bearer(scope)
        service_id = await self._verify(token)
        if self.allowed and service_id not in self.allowed:
            logger.debug("[service-auth] reject: service %r is not in the allowlist %s", service_id, sorted(self.allowed))
            raise _AuthFailure(403, "service not authorized", service_id)
        return service_id

    async def _verify(self, token: str) -> str:
        """Ask raptor-keycloak-api whether `token` is a valid service token; return its client id."""
        key = hashlib.sha256(token.encode()).hexdigest()
        now = time.monotonic()
        hit = self._cache.get(key)
        if hit is not None and hit[1] > now:
            logger.debug("[service-auth] token accepted from cache (service=%s)", hit[0])
            return hit[0]
        self._cache.pop(key, None)

        url = self.verify_url
        logger.debug("[service-auth] verifying token: GET %s (Bearer forwarded)", url)
        try:
            async with httpx.AsyncClient(timeout=_VERIFY_TIMEOUT, transport=self._transport) as client:
                resp = await client.get(url, params={"realm_name": _DEFAULT_REALM},
                                        headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as exc:
            logger.debug("[service-auth] verifier unreachable: %s: %s", type(exc).__name__, exc)
            raise _AuthFailure(503, "authentication service unavailable") from None
        logger.debug("[service-auth] verifier answered HTTP %s", resp.status_code)

        if resp.status_code in (401, 403):
            logger.debug("[service-auth] reject: keycloak-api said %s: %s | token: %s", resp.status_code,
                         self._detail(resp), _unverified_summary(token))
            raise _AuthFailure(resp.status_code, "invalid token" if resp.status_code == 401 else "not a service identity")
        if resp.status_code != 200:
            logger.debug("[service-auth] verifier error HTTP %s: %s", resp.status_code, self._detail(resp))
            raise _AuthFailure(503, "authentication service unavailable")
        try:
            body = resp.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            logger.debug("[service-auth] verifier returned a non-object body")
            raise _AuthFailure(503, "authentication service unavailable")
        if body.get("authenticated") is not True:
            logger.debug("[service-auth] reject: response has authenticated=%r", body.get("authenticated"))
            raise _AuthFailure(401, "token not authenticated")
        service_id = body.get("client_id")
        if not isinstance(service_id, str) or not service_id:
            logger.debug("[service-auth] reject: response carries no client_id")
            raise _AuthFailure(401, "token carries no service identity")

        ttl = min(self.cache_seconds, float(body["expires_in"])) if isinstance(body.get("expires_in"), (int, float)) \
            else self.cache_seconds
        if ttl > 0:
            if len(self._cache) >= _CACHE_MAX:
                self._cache = {k: v for k, v in self._cache.items() if v[1] > now}
                if len(self._cache) >= _CACHE_MAX:
                    self._cache.clear()
            self._cache[key] = (service_id, now + ttl)
        return service_id

    @staticmethod
    def _detail(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            return str(body.get("detail", ""))[:200] if isinstance(body, dict) else ""
        except ValueError:
            return ""

    @staticmethod
    def _bearer(scope: Scope) -> str:
        for name, value in scope.get("headers") or []:
            if name == b"authorization":
                scheme, _, token = value.decode("latin-1").partition(" ")
                token = token.strip()
                if scheme.lower() == "bearer" and token:
                    return token
                raise _AuthFailure(401, "malformed authorization header")
        raise _AuthFailure(401, "missing credentials")

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send, failure: _AuthFailure) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        detail = {401: "Unauthorized", 403: "Forbidden"}.get(failure.status, "Service Unavailable")
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if failure.status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send({"type": "http.response.start", "status": failure.status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
