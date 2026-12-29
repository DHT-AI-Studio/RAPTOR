"""Module 15's own Keycloak client (svc-15-chat) toward module 23.

Same method as modules 07 and 13: create the client through raptor-keycloak-api at startup (service
account roles on, via POST /admin/keycloak/client), keep the generated secret on a volume, fetch
tokens with GET /admin/keycloak/client/token and send them to module 23 as Bearer.

keycloak-api and module 23 are httpx.MockTransport stand-ins; nothing here needs a network.
"""
import asyncio
import json
import logging
import os
import sys

os.environ.setdefault("REDIS_HOST", "localhost")

_MODULE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(_MODULE_ROOT, "src"))
sys.path.insert(0, _MODULE_ROOT)

import base64

import httpx
import pytest
from src.core.config import Settings
from src.services import service_identity as si

ADMIN_PW = "admin-pw-123"


def _settings(tmp_path, **kw) -> Settings:
    base = {"SERVICE_AUTH_SECRET_FILE": str(tmp_path / "svc" / "client-secret"),
            "PERMANENT_MASTER_ADMIN_USER": "admin", "PERMANENT_ADMIN_PASSWORD": ADMIN_PW}
    base.update(kw)
    return Settings(**base)


class FakeKeycloakApi:
    """raptor-keycloak-api: admin login, client creation, token endpoint."""

    def __init__(self, client_exists=False, token_status=200, expires_in=300, down=0):
        self.calls, self.client_exists, self.token_status, self.expires_in = [], client_exists, token_status, expires_in
        self.down, self.tokens_issued, self.created_with = down, 0, None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.method, request.url.path))
        if self.down > 0:
            self.down -= 1
            raise httpx.ConnectError("keycloak-api is starting")
        if request.url.path == "/SSO/login":
            return httpx.Response(200, json="admin-access-token")
        if request.url.path == "/admin/keycloak/client" and request.method == "POST":
            assert request.headers["authorization"] == "Bearer admin-access-token"
            if self.client_exists:
                return httpx.Response(409, json={"detail": "exists"})
            self.created_with = json.loads(request.content)
            return httpx.Response(201, json={"client_id": self.created_with["client_id"]})
        if request.url.path == "/admin/keycloak/client/token":
            if self.token_status != 200:
                return httpx.Response(self.token_status, json={"detail": "bad client"})
            self.tokens_issued += 1
            return httpx.Response(200, json={"access_token": f"svc-token-{self.tokens_issued}", "expires_in": self.expires_in})
        return httpx.Response(404)


@pytest.fixture
def kc(monkeypatch):
    api = FakeKeycloakApi()
    monkeypatch.setattr(si, "_transport", httpx.MockTransport(api.handler))
    si.reset_token_cache()
    yield api
    si.reset_token_cache()


def run(coro):
    return asyncio.run(coro)


# --- naming and settings ---------------------------------------------------------------------

def test_default_client_id_is_svc_15_chat(tmp_path):
    assert si.client_id(_settings(tmp_path)) == "svc-15-chat"
    assert Settings().SERVICE_AUTH_CLIENT_ID == "svc-15-chat"


def test_client_id_can_be_overridden_but_never_blank(tmp_path):
    assert si.client_id(_settings(tmp_path, SERVICE_AUTH_CLIENT_ID="svc-15-other")) == "svc-15-other"
    assert si.client_id(_settings(tmp_path, SERVICE_AUTH_CLIENT_ID="  ")) == "svc-15-chat"


def test_admin_credentials_gate_client_creation(tmp_path):
    assert si.has_admin_credentials(_settings(tmp_path))
    assert not si.has_admin_credentials(_settings(tmp_path, PERMANENT_ADMIN_PASSWORD=""))
    assert not si.has_admin_credentials(_settings(tmp_path, PERMANENT_MASTER_ADMIN_USER=""))


# --- creating the client ---------------------------------------------------------------------

def test_first_start_creates_the_client_with_a_generated_secret(tmp_path, kc):
    s = _settings(tmp_path)
    assert run(si.ensure_client(s, attempts=1, delay=0)) is True
    assert kc.created_with["client_id"] == "svc-15-chat"
    secret = kc.created_with["client_secret"]
    assert len(secret) == 64 and int(secret, 16) >= 0  # openssl rand -hex 32
    assert si.secret_file(s).read_text() == secret
    assert oct(si.secret_file(s).stat().st_mode & 0o777) == "0o600"
    assert [c for c in kc.calls if c[0] == "POST"] == [("POST", "/SSO/login"), ("POST", "/admin/keycloak/client")]


def test_secret_is_persisted_before_the_client_is_created(tmp_path, monkeypatch, kc):
    s = _settings(tmp_path)
    seen = {}
    orig = kc.handler

    def spy(request):
        if request.url.path == "/admin/keycloak/client" and request.method == "POST":
            seen["on_disk"] = si.secret_file(s).read_text()
        return orig(request)

    monkeypatch.setattr(si, "_transport", httpx.MockTransport(spy))
    run(si.ensure_client(s, attempts=1, delay=0))
    assert seen["on_disk"] == kc.created_with["client_secret"]


def test_existing_client_with_stored_secret_is_fine_after_restart(tmp_path, kc):
    s = _settings(tmp_path)
    run(si.ensure_client(s, attempts=1, delay=0))
    stored = si.secret_file(s).read_text()
    kc.client_exists, kc.created_with = True, None
    assert run(si.ensure_client(s, attempts=1, delay=0)) is True  # 409 -> "exists", token check passes
    assert si.secret_file(s).read_text() == stored and kc.created_with is None


def test_pinned_secret_is_used_instead_of_a_generated_one(tmp_path, kc):
    s = _settings(tmp_path, SERVICE_AUTH_CLIENT_SECRET="p" * 40)
    assert run(si.ensure_client(s, attempts=1, delay=0)) is True
    assert kc.created_with["client_secret"] == "p" * 40
    assert not si.secret_file(s).exists()


def test_wrong_secret_for_an_existing_client_is_reported_not_raised(tmp_path, kc, caplog):
    s = _settings(tmp_path)
    kc.client_exists, kc.token_status = True, 401
    with caplog.at_level(logging.ERROR, logger=si.logger.name):
        assert run(si.ensure_client(s, attempts=1, delay=0)) is False
    assert "rejects the stored secret" in caplog.text and "svc-15-chat" in caplog.text
    assert "CHAT_SERVICE_AUTH_CLIENT_SECRET" in caplog.text


def test_retries_while_keycloak_api_is_down_then_succeeds(tmp_path, kc):
    kc.down = 2
    sleeps = []

    async def fake_sleep(d):
        sleeps.append(d)

    assert run(si.ensure_client(_settings(tmp_path), attempts=5, delay=7.0, sleep=fake_sleep)) is True
    assert sleeps == [7.0, 7.0]


def test_gives_up_quietly_after_the_last_attempt(tmp_path, kc, caplog):
    kc.down = 99
    s = _settings(tmp_path)

    async def no_sleep(d):
        pass

    with caplog.at_level(logging.WARNING, logger=si.logger.name):
        assert run(si.ensure_client(s, attempts=3, delay=0, sleep=no_sleep)) is False
    assert "giving up creating client svc-15-chat" in caplog.text


def test_without_admin_credentials_nothing_is_called(tmp_path, kc):
    s = _settings(tmp_path, PERMANENT_ADMIN_PASSWORD="")
    assert run(si.ensure_client(s, attempts=1, delay=0)) is False
    assert kc.calls == [] and not si.secret_file(s).exists()


def test_unwritable_secret_location_does_not_create_the_client(tmp_path, kc, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    s = _settings(tmp_path, SERVICE_AUTH_SECRET_FILE=str(blocker / "sub" / "client-secret"))
    with caplog.at_level(logging.ERROR, logger=si.logger.name):
        assert run(si.ensure_client(s, attempts=1, delay=0)) is False
    assert kc.calls == [] and "cannot persist the client secret" in caplog.text


def test_secrets_never_reach_the_logs(tmp_path, kc, caplog):
    s = _settings(tmp_path)
    kc.down = 1
    with caplog.at_level(logging.DEBUG, logger=si.logger.name):
        async def go():
            async def no_sleep(d):
                pass
            await si.ensure_client(s, attempts=3, delay=0, sleep=no_sleep)
            await si.authorization_headers(s)
        run(go())
    stored = si.secret_file(s).read_text()
    for forbidden in (stored, ADMIN_PW, "admin-access-token", "svc-token-1"):
        assert forbidden not in caplog.text


# --- tokens ----------------------------------------------------------------------------------

def test_token_is_fetched_with_basic_auth_and_cached(tmp_path, kc):
    s = _settings(tmp_path)
    run(si.ensure_client(s, attempts=1, delay=0))
    secret = si.client_secret(s)
    token_requests = []
    orig = kc.handler

    def spy(request):
        if request.url.path == "/admin/keycloak/client/token":
            token_requests.append(request.headers["authorization"])
        return orig(request)

    si._transport = httpx.MockTransport(spy)

    async def go():
        return [await si.authorization_headers(s) for _ in range(3)]

    heads = run(go())
    assert heads[0] == heads[1] == heads[2] and heads[0]["Authorization"].startswith("Bearer svc-token-")
    assert len(token_requests) == 1
    assert base64.b64decode(token_requests[0].split()[1]).decode() == f"svc-15-chat:{secret}"


def test_token_is_renewed_before_it_expires(tmp_path, kc):
    s = _settings(tmp_path)
    run(si.ensure_client(s, attempts=1, delay=0))
    kc.expires_in = 10  # inside the 30 s refresh margin: never served from cache

    async def go():
        return await si.authorization_headers(s), await si.authorization_headers(s)

    first, second = run(go())
    assert first != second


def test_no_secret_yet_means_no_headers_and_no_calls(tmp_path, kc):
    assert run(si.authorization_headers(_settings(tmp_path))) == {}
    assert kc.calls == []


def test_token_failure_is_fail_open(tmp_path, kc, caplog):
    s = _settings(tmp_path, SERVICE_AUTH_CLIENT_SECRET="s" * 40)
    kc.token_status = 401
    with caplog.at_level(logging.WARNING, logger=si.logger.name):
        assert run(si.authorization_headers(s)) == {}
    assert "calling Module 23 without credentials" in caplog.text and "s" * 40 not in caplog.text


# --- ServiceTokenAuth: what module 23 sees -----------------------------------------------------

class FakeModule23:
    def __init__(self, reject_first=False):
        self.seen, self.reject_first = [], reject_first

    def handler(self, request):
        self.seen.append(request.headers.get("authorization"))
        if self.reject_first and len(self.seen) == 1:
            return httpx.Response(401, json={"detail": "expired"})
        return httpx.Response(200, json={"ok": True})


def _call_module23(m23, s, placeholder="Bearer not-needed"):
    async def go():
        async with httpx.AsyncClient(auth=si.ServiceTokenAuth(s), transport=httpx.MockTransport(m23.handler)) as c:
            return await c.post("http://raptor-guardrail-service:8026/v1/chat/completions", json={},
                                headers={"Authorization": placeholder})
    return run(go())


def test_module_23_receives_the_service_token_not_the_placeholder(tmp_path, kc):
    s = _settings(tmp_path)
    run(si.ensure_client(s, attempts=1, delay=0))
    m23 = FakeModule23()
    assert _call_module23(m23, s).status_code == 200
    assert m23.seen == ["Bearer svc-token-2"]  # token 1 was the startup check


def test_a_401_triggers_one_retry_with_a_fresh_token(tmp_path, kc):
    s = _settings(tmp_path)
    run(si.ensure_client(s, attempts=1, delay=0))
    m23 = FakeModule23(reject_first=True)
    assert _call_module23(m23, s).status_code == 200
    assert len(m23.seen) == 2 and m23.seen[0] != m23.seen[1] and all(h.startswith("Bearer svc-token-") for h in m23.seen)


def test_a_persistent_401_is_returned_after_exactly_one_retry(tmp_path, kc):
    s = _settings(tmp_path)
    run(si.ensure_client(s, attempts=1, delay=0))

    class Always401(FakeModule23):
        def handler(self, request):
            self.seen.append(request.headers.get("authorization"))
            return httpx.Response(401)

    m23 = Always401()
    assert _call_module23(m23, s).status_code == 401
    assert len(m23.seen) == 2


def test_without_a_secret_the_request_goes_out_unchanged(tmp_path, kc):
    m23 = FakeModule23()
    assert _call_module23(m23, _settings(tmp_path)).status_code == 200
    assert m23.seen == ["Bearer not-needed"]
