"""Module 15's own service identity for calling Module 23.

Same method as module 07 (07-ai-ml-services/src/api/service_identity.py) and module 13
(13-api-services/app/services/service_identity.py):

1. At startup the chat service creates its Keycloak client (default ``svc-15-chat``) through
   raptor-keycloak-api's ``POST /admin/keycloak/client``, logging in with the platform admin
   (``POST /SSO/login``, realm master, admin-cli). That endpoint makes a confidential client with
   *service account roles enabled* (standard flow and direct access grants off). The generated
   secret (``openssl rand -hex 32``) is written to a persistent volume *before* the client is created.
2. Tokens come from ``GET /admin/keycloak/client/token`` (HTTP Basic client_id:secret), are cached
   and renewed shortly before they expire.
3. Every LLM call to Module 23's OpenAI-compatible proxy carries ``Authorization: Bearer <token>``
   (``ServiceTokenAuth`` below, attached to the LangChain client); a 401 triggers one retry with a
   fresh token.

Settings (src/core/config.py): SERVICE_AUTH_CLIENT_ID / _CLIENT_SECRET / _SECRET_FILE,
PERMANENT_MASTER_ADMIN_USER / PERMANENT_ADMIN_PASSWORD, KEYCLOAK_API_URL, KEYCLOAK_REALM.

Secrets (admin password, client secret) and tokens are never logged. Everything is fail-open: a
failure here only means the call to Module 23 goes out without credentials and Module 23 decides.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import subprocess
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path

import httpx

from ..core.config import Settings
from ..core.config import settings as _default_settings

logger = logging.getLogger(__name__)

_TIMEOUT = 10.0
_TOKEN_TIMEOUT = 5.0
_REFRESH_MARGIN = 30.0  # renew the token this many seconds before it expires
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

_transport: httpx.AsyncBaseTransport | None = None  # tests inject httpx.MockTransport

_token: str | None = None
_token_expires_at = 0.0  # time.monotonic()
_lock: tuple[asyncio.AbstractEventLoop, asyncio.Lock] | None = None


def reset_token_cache() -> None:
    global _token, _token_expires_at, _lock
    _token, _token_expires_at, _lock = None, 0.0, None


def _token_lock() -> asyncio.Lock:
    """One lock per event loop (an asyncio.Lock must not be shared across loops)."""
    global _lock
    loop = asyncio.get_running_loop()
    if _lock is None or _lock[0] is not loop:
        _lock = (loop, asyncio.Lock())
    return _lock[1]


def _s(settings: Settings | None) -> Settings:
    return settings if settings is not None else _default_settings


def client_id(settings: Settings | None = None) -> str:
    return _s(settings).SERVICE_AUTH_CLIENT_ID.strip() or "svc-15-chat"


def api_url(settings: Settings | None = None) -> str:
    return _s(settings).KEYCLOAK_API_URL.rstrip("/")


def realm(settings: Settings | None = None) -> str:
    return _s(settings).KEYCLOAK_REALM.strip() or "dhtsolution"


def secret_file(settings: Settings | None = None) -> Path:
    return Path(_s(settings).SERVICE_AUTH_SECRET_FILE.strip() or "/app/service-auth/client-secret")


def token_url(settings: Settings | None = None) -> str:
    """raptor-keycloak-api's GET endpoint that returns this client's access token."""
    return f"{api_url(settings)}/admin/keycloak/client/token?realm_name={realm(settings)}"


def has_admin_credentials(settings: Settings | None = None) -> bool:
    s = _s(settings)
    return bool(s.PERMANENT_MASTER_ADMIN_USER.strip() and s.PERMANENT_ADMIN_PASSWORD)


def client_secret(settings: Settings | None = None) -> str:
    """The secret to authenticate with: settings override, else the persisted file, else ''."""
    s = _s(settings)
    if s.SERVICE_AUTH_CLIENT_SECRET:
        return s.SERVICE_AUTH_CLIENT_SECRET
    try:
        return secret_file(s).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def generate_secret() -> str:
    """`openssl rand -hex 32`; the same 64 hex characters from `secrets` if openssl isn't usable."""
    try:
        out = subprocess.run(["openssl", "rand", "-hex", "32"], capture_output=True, text=True,
                             timeout=10, check=True).stdout.strip()
        if _HEX64.match(out):
            return out
        logger.debug("[service-identity] openssl returned unexpected output; using secrets.token_hex")
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("[service-identity] openssl unavailable (%s); using secrets.token_hex", type(exc).__name__)
    return secrets.token_hex(32)


def _persist(path: Path, secret: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(secret)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _ensure_secret(s: Settings) -> str:
    """Settings override or stored secret if present; otherwise generate one and persist it first."""
    existing = client_secret(s)
    if existing:
        return existing
    secret = generate_secret()
    _persist(secret_file(s), secret)  # before the POST: a secret Keycloak holds must never be lost
    logger.info("[service-identity] generated a new client secret for %s and stored it at %s",
                client_id(s), secret_file(s))
    return secret


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "")[:200]
    if isinstance(body, dict):
        return str(body.get("detail") or body.get("error_description") or body.get("error") or "")[:200]
    return ""


def _client(timeout: float = _TIMEOUT) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, transport=_transport)


async def _admin_token(http: httpx.AsyncClient, s: Settings) -> str:
    url = f"{api_url(s)}/SSO/login"
    logger.debug("[service-identity] admin login: POST %s realm=master client_id=admin-cli user=%s",
                 url, s.PERMANENT_MASTER_ADMIN_USER)
    resp = await http.post(url, data={"username": s.PERMANENT_MASTER_ADMIN_USER,
                                      "password": s.PERMANENT_ADMIN_PASSWORD,
                                      "realm_name": "master", "client_id": "admin-cli"})
    logger.debug("[service-identity] admin login -> HTTP %s %s", resp.status_code,
                 _error_text(resp) if resp.status_code >= 400 else "")
    resp.raise_for_status()
    body = resp.json()
    token = body if isinstance(body, str) else (body.get("access_token") if isinstance(body, dict) else None)
    if not token:
        raise ValueError("admin login returned no access token")
    return token


async def _create_client(http: httpx.AsyncClient, s: Settings, admin_token: str, secret: str) -> str:
    """POST /admin/keycloak/client. Returns 'created' or 'exists'; raises on anything else."""
    url = f"{api_url(s)}/admin/keycloak/client"
    logger.debug("[service-identity] create client: POST %s client_id=%s realm=%s", url, client_id(s), realm(s))
    resp = await http.post(url, params={"realm_name": realm(s)},
                           json={"client_id": client_id(s), "client_secret": secret},
                           headers={"Authorization": f"Bearer {admin_token}"})
    logger.debug("[service-identity] create client -> HTTP %s %s", resp.status_code,
                 _error_text(resp) if resp.status_code >= 400 else "")
    if resp.status_code == 201:
        return "created"
    if resp.status_code == 409:
        return "exists"
    resp.raise_for_status()
    raise ValueError(f"unexpected HTTP {resp.status_code} creating the client")


async def _check_token(http: httpx.AsyncClient, s: Settings, secret: str) -> bool:
    """Can the stored secret fetch a token? Logs the fix when Keycloak says the secret is wrong."""
    resp = await http.get(token_url(s), auth=(client_id(s), secret))
    logger.debug("[service-identity] token check: GET %s -> HTTP %s %s", token_url(s), resp.status_code,
                 _error_text(resp) if resp.status_code >= 400 else "")
    if resp.status_code == 200:
        return True
    if resp.status_code == 401:
        logger.error(
            "[service-identity] client %s exists in Keycloak but rejects the stored secret (%s). "
            "The secret volume was probably recreated: delete the client %s in the Keycloak admin "
            "console and restart this container, or set CHAT_SERVICE_AUTH_CLIENT_SECRET to the known secret.",
            client_id(s), _error_text(resp), client_id(s))
    return False


async def ensure_client(settings: Settings | None = None, attempts: int = 12, delay: float = 10.0,
                        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> bool:
    """Create the Keycloak client if it doesn't exist and confirm its secret works.

    Retries while raptor-keycloak-api is unreachable. Returns True when a token can be fetched.
    Never raises (fail-open)."""
    s = _s(settings)
    if not has_admin_credentials(s):
        logger.debug("[service-identity] PERMANENT_MASTER_ADMIN_USER / PERMANENT_ADMIN_PASSWORD not set: "
                     "not creating the %s client", client_id(s))
        return False
    try:
        secret = _ensure_secret(s)
    except OSError as exc:
        logger.error("[service-identity] cannot persist the client secret at %s (%s): not creating the client, "
                     "Module 23 calls will carry no credentials. Mount a writable volume there.",
                     secret_file(s), type(exc).__name__)
        return False
    for attempt in range(1, attempts + 1):
        try:
            async with _client() as http:
                outcome = await _create_client(http, s, await _admin_token(http, s), secret)
                logger.info("[service-identity] Keycloak client %s %s", client_id(s),
                            "created" if outcome == "created" else "already exists")
                return await _check_token(http, s, secret)
        except Exception as exc:  # noqa: BLE001 -- fail-open: any failure just means no credentials yet
            logger.warning("[service-identity] attempt %d/%d to create client %s failed: %s: %s",
                           attempt, attempts, client_id(s), type(exc).__name__,
                           str(exc).replace(secret, "***").replace(s.PERMANENT_ADMIN_PASSWORD, "***"))
            if attempt < attempts:
                await sleep(delay)
    logger.warning("[service-identity] giving up creating client %s; Module 23 calls carry no credentials",
                   client_id(s))
    return False


async def _service_token(s: Settings, secret: str, *, force: bool) -> str:
    """A cached client_credentials access token from raptor-keycloak-api. Raises on any failure."""
    global _token, _token_expires_at
    async with _token_lock():
        if not force and _token and time.monotonic() < _token_expires_at - _REFRESH_MARGIN:
            logger.debug("[service-identity] using cached service token for client_id=%s (%.0fs left)",
                         client_id(s), _token_expires_at - time.monotonic())
            return _token
        logger.debug("[service-identity] requesting service token: GET %s client_id=%s (HTTP Basic)",
                     token_url(s), client_id(s))
        async with _client(_TOKEN_TIMEOUT) as http:
            resp = await http.get(token_url(s), auth=(client_id(s), secret))
        if resp.status_code >= 400:
            logger.debug("[service-identity] raptor-keycloak-api refused the token request: HTTP %s %s "
                         "(401 = unknown client or wrong secret: is the %s client created?)",
                         resp.status_code, _error_text(resp), client_id(s))
        resp.raise_for_status()
        body = resp.json()
        token = body.get("access_token") if isinstance(body, dict) else None
        if not isinstance(token, str) or not token:
            raise ValueError("token endpoint returned no access_token")
        _token = token
        _token_expires_at = time.monotonic() + float(body.get("expires_in", 60))
        logger.debug("[service-identity] got service token for client_id=%s expires_in=%ss",
                     client_id(s), body.get("expires_in"))
        return token


async def authorization_headers(settings: Settings | None = None, *, force: bool = False) -> dict[str, str]:
    """`{"Authorization": "Bearer <service token>"}` for a call to Module 23, or `{}` when this service
    has no secret yet or raptor-keycloak-api can't issue a token (fail-open)."""
    s = _s(settings)
    secret = client_secret(s)
    if not secret:
        logger.debug("[service-identity] no client secret for %s yet (created at startup; needs "
                     "PERMANENT_MASTER_ADMIN_USER/PERMANENT_ADMIN_PASSWORD and a writable %s): calling "
                     "Module 23 WITHOUT credentials", client_id(s), secret_file(s))
        return {}
    try:
        return {"Authorization": f"Bearer {await _service_token(s, secret, force=force)}"}
    except Exception as exc:  # noqa: BLE001 -- fail-open
        logger.warning("[service-identity] could not get a service token from raptor-keycloak-api (%s: %s); "
                       "calling Module 23 without credentials", type(exc).__name__, str(exc).replace(secret, "***"))
        return {}


class ServiceTokenAuth(httpx.Auth):
    """httpx auth for the LangChain client that talks to Module 23.

    Replaces the placeholder ``Authorization: Bearer not-needed`` with the service token on every
    request (fetched lazily, cached, so a client built before the secret exists starts authenticating
    as soon as it does), and on a 401 retries once with a fresh token. With no token available the
    request goes out unchanged (fail-open)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        headers = await authorization_headers(self._settings)
        if headers:
            request.headers["Authorization"] = headers["Authorization"]
        response = yield request
        if headers and response.status_code == 401:
            logger.debug("[service-identity] Module 23 answered 401 to a Bearer token; fetching a fresh token "
                         "and retrying once. Check Module 23's log for the reason.")
            fresh = await authorization_headers(self._settings, force=True)
            if fresh:
                request.headers["Authorization"] = fresh["Authorization"]
                yield request
