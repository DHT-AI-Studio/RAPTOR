"""Module 07's own service identity for calling Module 23 (CF-3 / GRD-X2).

At startup 07 creates its Keycloak client (default ``svc-07-aiml``) through
raptor-keycloak-api's ``POST /admin/keycloak/client`` and keeps the generated secret on a
persistent volume. ``guardrail_hook`` then fetches tokens with
``GET /admin/keycloak/client/token`` and sends them to Module 23 as ``Authorization: Bearer``.

Variables (code defaults, env overrides):
  SERVICE_AUTH_CLIENT_ID        client id                              (svc-07-aiml)
  SERVICE_AUTH_CLIENT_SECRET    explicit secret override               (unset: file, else generated)
  SERVICE_AUTH_SECRET_FILE      where the generated secret is kept     (/app/service-auth/client-secret)
  KEYCLOAK_API_URL              raptor-keycloak-api base URL           (http://raptor-keycloak-api:8800)
  KEYCLOAK_REALM                realm                                  (dhtsolution)
  PERMANENT_MASTER_ADMIN_USER / PERMANENT_ADMIN_PASSWORD
                                admin login used only to create the client

Secrets (admin password, client secret) and tokens are never logged. Everything is fail-open:
a failure here only means 07 calls Module 23 without credentials, never that inference stops.
"""
from __future__ import annotations

import logging
import os
import re
import secrets
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

_DEFAULT_CLIENT_ID = "svc-07-aiml"
_DEFAULT_API_URL = "http://raptor-keycloak-api:8800"
_DEFAULT_REALM = "dhtsolution"
_DEFAULT_SECRET_FILE = "/app/service-auth/client-secret"
_TIMEOUT = 10.0
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _configure_debug_logging() -> None:
    """Same opt-in as guardrail_hook: GUARDRAIL_LOG_LEVEL=DEBUG gives this logger its own handler."""
    level = os.getenv("GUARDRAIL_LOG_LEVEL", "").strip().upper()
    if not level or not isinstance(getattr(logging, level, None), int):
        return
    logger.setLevel(getattr(logging, level))
    if not any(getattr(h, "_service_identity", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        handler._service_identity = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False


_configure_debug_logging()


def client_id() -> str:
    return os.getenv("SERVICE_AUTH_CLIENT_ID", "").strip() or _DEFAULT_CLIENT_ID


def api_url() -> str:
    return (os.getenv("KEYCLOAK_API_URL", "").strip() or _DEFAULT_API_URL).rstrip("/")


def realm() -> str:
    return os.getenv("KEYCLOAK_REALM", "").strip() or _DEFAULT_REALM


def secret_file() -> Path:
    return Path(os.getenv("SERVICE_AUTH_SECRET_FILE", "").strip() or _DEFAULT_SECRET_FILE)


def token_url() -> str:
    """raptor-keycloak-api's GET endpoint that returns this client's access token."""
    return f"{api_url()}/admin/keycloak/client/token?realm_name={realm()}"


def has_admin_credentials() -> bool:
    return bool(os.getenv("PERMANENT_MASTER_ADMIN_USER", "").strip() and os.getenv("PERMANENT_ADMIN_PASSWORD"))


def client_secret() -> str:
    """The secret to authenticate with: env override, else the persisted file, else ''."""
    env = os.getenv("SERVICE_AUTH_CLIENT_SECRET", "")
    if env:
        return env
    try:
        return secret_file().read_text(encoding="utf-8").strip()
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


def _persist(secret: str) -> None:
    path = secret_file()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(secret)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _ensure_secret() -> str:
    """Env override or stored secret if present; otherwise generate one and persist it first."""
    existing = client_secret()
    if existing:
        return existing
    secret = generate_secret()
    _persist(secret)  # before the POST: a secret Keycloak holds must never be lost
    logger.info("[service-identity] generated a new client secret for %s and stored it at %s",
                client_id(), secret_file())
    return secret


def _error_text(resp: requests.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "")[:200]
    if isinstance(body, dict):
        return str(body.get("detail") or body.get("error_description") or body.get("error") or "")[:200]
    return ""


def _admin_token() -> str:
    url = f"{api_url()}/SSO/login"
    logger.debug("[service-identity] admin login: POST %s realm=master client_id=admin-cli user=%s",
                 url, os.getenv("PERMANENT_MASTER_ADMIN_USER", ""))
    resp = requests.post(
        url,
        data={"username": os.getenv("PERMANENT_MASTER_ADMIN_USER", ""),
              "password": os.getenv("PERMANENT_ADMIN_PASSWORD", ""),
              "realm_name": "master", "client_id": "admin-cli"},
        timeout=_TIMEOUT,
    )
    logger.debug("[service-identity] admin login -> HTTP %s %s", resp.status_code,
                 _error_text(resp) if resp.status_code >= 400 else "")
    resp.raise_for_status()
    body = resp.json()
    token = body if isinstance(body, str) else (body.get("access_token") if isinstance(body, dict) else None)
    if not token:
        raise ValueError("admin login returned no access token")
    return token


def _create_client(admin_token: str, secret: str) -> str:
    """POST /admin/keycloak/client. Returns 'created' or 'exists'; raises on anything else."""
    url = f"{api_url()}/admin/keycloak/client"
    logger.debug("[service-identity] create client: POST %s client_id=%s realm=%s", url, client_id(), realm())
    resp = requests.post(
        url, params={"realm_name": realm()},
        json={"client_id": client_id(), "client_secret": secret},
        headers={"Authorization": f"Bearer {admin_token}"}, timeout=_TIMEOUT,
    )
    logger.debug("[service-identity] create client -> HTTP %s %s", resp.status_code,
                 _error_text(resp) if resp.status_code >= 400 else "")
    if resp.status_code == 201:
        return "created"
    if resp.status_code == 409:
        return "exists"
    resp.raise_for_status()
    raise ValueError(f"unexpected HTTP {resp.status_code} creating the client")


def _check_token(secret: str) -> bool:
    """Can the stored secret fetch a token? Logs the fix when Keycloak says the secret is wrong."""
    resp = requests.get(token_url(), auth=(client_id(), secret), timeout=_TIMEOUT)
    logger.debug("[service-identity] token check: GET %s -> HTTP %s %s", token_url(), resp.status_code,
                 _error_text(resp) if resp.status_code >= 400 else "")
    if resp.status_code == 200:
        return True
    if resp.status_code == 401:
        logger.error(
            "[service-identity] client %s exists in Keycloak but rejects the stored secret (%s). "
            "The secret volume was probably recreated: delete the client %s in the Keycloak admin "
            "console and restart this container, or set SERVICE_AUTH_CLIENT_SECRET to the known secret.",
            client_id(), _error_text(resp), client_id())
    return False


def ensure_client(attempts: int = 12, delay: float = 10.0,
                  sleep: Callable[[float], None] = time.sleep) -> bool:
    """Create the Keycloak client if it doesn't exist and confirm its secret works.

    Retries while raptor-keycloak-api is unreachable. Returns True when a token can be fetched.
    Never raises (fail-open)."""
    if not has_admin_credentials():
        logger.debug("[service-identity] PERMANENT_MASTER_ADMIN_USER / PERMANENT_ADMIN_PASSWORD not set: "
                     "not creating the %s client", client_id())
        return False
    try:
        secret = _ensure_secret()
    except OSError as exc:
        logger.error("[service-identity] cannot persist the client secret at %s (%s): not creating the client, "
                     "Module 23 calls will carry no credentials. Mount a writable volume there.",
                     secret_file(), type(exc).__name__)
        return False
    for attempt in range(1, attempts + 1):
        try:
            outcome = _create_client(_admin_token(), secret)
            logger.info("[service-identity] Keycloak client %s %s", client_id(),
                        "created" if outcome == "created" else "already exists")
            return _check_token(secret)
        except Exception as exc:  # noqa: BLE001 -- fail-open: any failure just means no credentials yet
            logger.warning("[service-identity] attempt %d/%d to create client %s failed: %s: %s",
                           attempt, attempts, client_id(), type(exc).__name__, str(exc).replace(secret, "***"))
            if attempt < attempts:
                sleep(delay)
    logger.warning("[service-identity] giving up creating client %s; Module 23 calls carry no credentials",
                   client_id())
    return False
