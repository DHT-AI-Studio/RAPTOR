"""CF-3 / GRD-X2: module 13's own service identity (svc-13-api-gateway) toward module 23.

Same method as module 07 (07-ai-ml-services/src/api/service_identity.py): create the Keycloak
client through raptor-keycloak-api (POST /admin/keycloak/client), keep the generated secret on a
volume, fetch tokens with GET /admin/keycloak/client/token, send them to module 23 as Bearer.
raptor-keycloak-api is replaced by an httpx.MockTransport; nothing touches Keycloak.
"""
import asyncio
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import httpx
import pytest
from app.core.config import get_settings
from app.services import service_identity as si

API = "http://keycloak-api:8800"
ADMIN_PW = "admin-pw-should-never-be-logged"


class _KeycloakApi:
    """Scriptable stand-in for raptor-keycloak-api's three endpoints."""

    def __init__(self):
        self.calls: list[httpx.Request] = []
        self.create_status = 201
        self.token_status = 200
        self.token_n = 0
        self.expires_in = 300
        self.login_error: Exception | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        path = request.url.path
        if path == "/SSO/login":
            if self.login_error is not None:
                raise self.login_error
            return httpx.Response(200, json={"access_token": "admin-token"})
        if path == "/admin/keycloak/client" and request.method == "POST":
            return httpx.Response(self.create_status, json={"detail": "x"})
        if path == "/admin/keycloak/client/token":
            if self.token_status != 200:
                return httpx.Response(self.token_status, json={"detail": "Invalid client credentials"})
            self.token_n += 1
            return httpx.Response(200, json={"access_token": f"svc-token-{self.token_n}",
                                             "token_type": "Bearer", "expires_in": self.expires_in})
        return httpx.Response(404)

    def paths(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.calls]


@pytest.fixture
def api(monkeypatch):
    fake = _KeycloakApi()
    monkeypatch.setattr(si, "_transport", httpx.MockTransport(fake))
    si.reset_token_cache()
    yield fake
    si.reset_token_cache()


def _settings(tmp_path, **over):
    base = {
        "auth_service_url": API,
        "keycloak_realm": "dhtsolution",
        "service_auth_client_id": "svc-13-api-gateway",
        "service_auth_client_secret": "",
        "service_auth_secret_file": str(tmp_path / "service-auth" / "client-secret"),
        "permanent_master_admin_user": "dhtsolution",
        "permanent_admin_password": ADMIN_PW,
    }
    base.update(over)
    return get_settings().model_copy(update=base)


def _run(coro):
    return asyncio.run(coro)


async def _no_sleep(_):
    return None


# ── defaults ─────────────────────────────────────────────────────────────────────

def test_default_client_id_is_svc_13_api_gateway_not_the_shared_07_value(monkeypatch):
    """The shared .env sets SERVICE_AUTH_CLIENT_ID=svc-07-aiml for module 07; module 13 must not pick it up."""
    monkeypatch.setenv("SERVICE_AUTH_CLIENT_ID", "svc-07-aiml")
    from app.core.config import Settings
    assert Settings().service_auth_client_id == "svc-13-api-gateway"


def test_token_url_points_at_keycloak_api(tmp_path):
    assert si.token_url(_settings(tmp_path)) == f"{API}/admin/keycloak/client/token?realm_name=dhtsolution"


# ── ensure_client ────────────────────────────────────────────────────────────────

def test_creates_client_with_generated_secret_persisted_first(tmp_path, api):
    s = _settings(tmp_path)
    assert _run(si.ensure_client(s, attempts=1, sleep=_no_sleep)) is True
    assert api.paths() == ["POST /SSO/login", "POST /admin/keycloak/client", "GET /admin/keycloak/client/token"]
    secret_path = tmp_path / "service-auth" / "client-secret"
    secret = secret_path.read_text()
    assert len(secret) == 64 and all(c in "0123456789abcdef" for c in secret)
    assert oct(secret_path.stat().st_mode & 0o777) == "0o600"
    login = api.calls[0]
    assert b"realm_name=master" in login.content and b"client_id=admin-cli" in login.content
    create = api.calls[1]
    assert create.headers["authorization"] == "Bearer admin-token"
    assert create.url.params["realm_name"] == "dhtsolution"
    import json
    assert json.loads(create.content) == {"client_id": "svc-13-api-gateway", "client_secret": secret}


def test_existing_client_409_reuses_stored_secret(tmp_path, api):
    s = _settings(tmp_path)
    path = tmp_path / "service-auth" / "client-secret"
    path.parent.mkdir(parents=True)
    path.write_text("a" * 64)
    api.create_status = 409
    assert _run(si.ensure_client(s, attempts=1, sleep=_no_sleep)) is True
    assert path.read_text() == "a" * 64
    import base64
    basic = base64.b64decode(api.calls[-1].headers["authorization"].split()[1]).decode()
    assert basic == "svc-13-api-gateway:" + "a" * 64


def test_wrong_stored_secret_logs_an_error_with_the_fix(tmp_path, api, caplog):
    api.create_status = 409
    api.token_status = 401
    with caplog.at_level("ERROR", logger=si.logger.name):
        assert _run(si.ensure_client(_settings(tmp_path), attempts=1, sleep=_no_sleep)) is False
    assert "rejects the stored secret" in caplog.text and "svc-13-api-gateway" in caplog.text


def test_retries_while_keycloak_api_is_down_then_gives_up(tmp_path, api):
    api.login_error = httpx.ConnectError("refused")
    slept = []

    async def sleep(d):
        slept.append(d)

    assert _run(si.ensure_client(_settings(tmp_path), attempts=3, delay=7.0, sleep=sleep)) is False
    assert slept == [7.0, 7.0]


def test_no_admin_credentials_means_no_creation(tmp_path, api):
    s = _settings(tmp_path, permanent_master_admin_user="", permanent_admin_password="")
    assert _run(si.ensure_client(s, attempts=1, sleep=_no_sleep)) is False
    assert api.calls == []


def test_unwritable_secret_location_fails_open(tmp_path, api):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    s = _settings(tmp_path, service_auth_secret_file=str(blocker / "sub" / "client-secret"))
    assert _run(si.ensure_client(s, attempts=1, sleep=_no_sleep)) is False
    assert api.calls == []


def test_secrets_and_tokens_are_never_logged(tmp_path, api, caplog):
    s = _settings(tmp_path)
    with caplog.at_level("DEBUG"):
        _run(si.ensure_client(s, attempts=1, sleep=_no_sleep))
        _run(si.authorization_headers(s))
    secret = (tmp_path / "service-auth" / "client-secret").read_text()
    assert secret not in caplog.text
    assert ADMIN_PW not in caplog.text
    assert "admin-token" not in caplog.text
    assert "svc-token-" not in caplog.text


# ── authorization_headers / token cache ──────────────────────────────────────────

def test_headers_empty_when_no_secret_yet(tmp_path, api):
    assert _run(si.authorization_headers(_settings(tmp_path))) == {}
    assert api.calls == []


def test_env_secret_override_is_used(tmp_path, api):
    s = _settings(tmp_path, service_auth_client_secret="pinned-secret")
    assert _run(si.authorization_headers(s)) == {"Authorization": "Bearer svc-token-1"}


def test_token_is_cached_and_renewed_near_expiry(tmp_path, api, monkeypatch):
    s = _settings(tmp_path, service_auth_client_secret="pinned-secret")
    now = [1000.0]
    monkeypatch.setattr(si.time, "monotonic", lambda: now[0])

    async def scenario():
        first = await si.authorization_headers(s)
        again = await si.authorization_headers(s)
        now[0] += 300 - 29  # inside the 30s refresh margin
        renewed = await si.authorization_headers(s)
        return first, again, renewed

    first, again, renewed = _run(scenario())
    assert first == again == {"Authorization": "Bearer svc-token-1"}
    assert renewed == {"Authorization": "Bearer svc-token-2"}


def test_token_endpoint_failure_fails_open(tmp_path, api):
    api.token_status = 401
    s = _settings(tmp_path, service_auth_client_secret="wrong")
    assert _run(si.authorization_headers(s)) == {}


# ── send_with_service_auth ───────────────────────────────────────────────────────

def test_send_attaches_bearer_and_retries_once_with_a_fresh_token_on_401(tmp_path, api):
    s = _settings(tmp_path, service_auth_client_secret="pinned-secret")
    seen = []

    async def send(headers):
        seen.append(headers.get("Authorization"))
        return httpx.Response(401 if len(seen) == 1 else 200)

    resp = _run(si.send_with_service_auth(send, s))
    assert resp.status_code == 200
    assert seen == ["Bearer svc-token-1", "Bearer svc-token-2"]


def test_send_without_credentials_sends_once_without_header(tmp_path, api):
    seen = []

    async def send(headers):
        seen.append(dict(headers))
        return httpx.Response(401)

    resp = _run(si.send_with_service_auth(send, _settings(tmp_path)))
    assert resp.status_code == 401
    assert seen == [{}]


# ── startup wiring (app.main) ────────────────────────────────────────────────────

def test_startup_creates_client_once_then_retries_in_background(tmp_path, monkeypatch):
    from app import main
    calls = []

    async def ensure(settings=None, attempts=12, delay=10.0, sleep=None):
        calls.append(attempts)
        return len(calls) > 1  # first quick attempt fails, background retry succeeds

    monkeypatch.setattr(si, "ensure_client", ensure)

    async def scenario():
        task = await main._start_service_identity(_settings(tmp_path))
        assert task is not None
        await task
        return task

    _run(scenario())
    assert calls == [1, 12]


def test_startup_skips_without_admin_credentials(tmp_path, monkeypatch):
    from app import main
    calls = []

    async def ensure(*a, **k):
        calls.append(1)
        return True

    monkeypatch.setattr(si, "ensure_client", ensure)
    s = _settings(tmp_path, permanent_master_admin_user="", permanent_admin_password="")
    assert _run(main._start_service_identity(s)) is None
    assert calls == []


def test_guardrail_log_level_opts_the_guardrail_loggers_in(tmp_path, monkeypatch):
    import logging

    from app import main
    names = ("app.services.service_identity", "app.middlewares.guardrail")
    saved = {n: logging.getLogger(n).level for n in names}
    saved_root = (logging.root.level, list(logging.root.handlers))
    try:
        main.configure_logging(get_settings().model_copy(update={"log_level": "INFO",
                                                                 "guardrail_log_level": "DEBUG"}))
        for n in names:
            assert logging.getLogger(n).isEnabledFor(logging.DEBUG)
        assert not logging.getLogger("app.routers.chat").isEnabledFor(logging.DEBUG)
    finally:
        for n, lvl in saved.items():
            logging.getLogger(n).setLevel(lvl)
        logging.root.setLevel(saved_root[0])
        logging.root.handlers[:] = saved_root[1]
