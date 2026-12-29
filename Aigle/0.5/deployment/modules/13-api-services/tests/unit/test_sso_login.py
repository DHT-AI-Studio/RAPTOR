"""
Unit tests for /api/{v}/sso/login (and logout error) hardening (BF05-3 / VIE01-428), and the
header-only logout (BF05-13 / VIE01-438).

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_sso_login.py -v

Module 06 is replaced by stubbing sso._post_login, and Redis by a small
in-memory fake on app.state.redis_client, so nothing external is needed.
Checks: realm/client come from settings (caller values ignored), every failed
sign-in is the same 401, Module 06's reply is only logged (with X-Request-ID),
failed logins are limited per IP and per username, and outages are a plain 503.
"""
import logging
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import httpx
import pytest
from app.core.config import get_settings
from app.main import app
from app.routers import sso
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

V = get_settings().api_version
LOGIN = f"/api/{V}/sso/login"

client = TestClient(app)


class FakeRedis:
    """Just enough of redis.asyncio.Redis for the login limiter."""

    def __init__(self, broken=False):
        self.data = {}
        self.broken = broken

    async def mget(self, *keys):
        if self.broken:
            raise RedisError("down")
        return [self.data.get(k) for k in keys]

    def pipeline(self):
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def incr(self, key):
        self.ops.append(key)
        return self

    def expire(self, key, seconds):
        return self

    async def execute(self):
        if self.redis.broken:
            raise RedisError("down")
        for key in self.ops:
            self.redis.data[key] = self.redis.data.get(key, 0) + 1
        return []


class FakeAuth:
    """Stands in for Module 06: records what it was sent, answers with `reply`."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def __call__(self, url, data):
        self.calls.append(data)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(app.state, "redis_client", fake, raising=False)
    return fake


def _stub_auth(monkeypatch, reply):
    fake = FakeAuth(reply)
    monkeypatch.setattr(sso, "_post_login", fake)
    return fake


def _login(username="alice", password="pw", **extra):
    return client.post(LOGIN, data={"username": username, "password": password, **extra})


def test_success_uses_configured_realm_and_client_not_callers(monkeypatch, redis):
    auth = _stub_auth(monkeypatch, httpx.Response(200, json="tok-123"))
    resp = _login(realm_name="master", client_id="admin-cli")

    assert resp.status_code == 200
    assert resp.json() == {"access_token": "tok-123", "token_type": "bearer"}
    settings = get_settings()
    assert auth.calls[0]["realm_name"] == settings.keycloak_realm
    assert auth.calls[0]["client_id"] == settings.keycloak_client_id


@pytest.mark.parametrize("status, body", [
    (400, {"detail": "Invalid user credentials"}),
    (401, {"detail": "Invalid client or Invalid client credentials"}),
    (404, {"detail": "Realm does not exist"}),
    (400, {"detail": "Account is not fully set up"}),
    (403, {"detail": "Account disabled"}),
])
def test_every_failed_sign_in_is_the_same_401(monkeypatch, redis, caplog, status, body):
    _stub_auth(monkeypatch, httpx.Response(status, json=body))
    with caplog.at_level(logging.INFO, logger="app.routers.sso"):
        resp = client.post(LOGIN, data={"username": "alice", "password": "pw"},
                           headers={"X-Request-ID": "req-428"})

    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid credentials" and resp.json()["status"] == 401
    assert resp.headers["WWW-Authenticate"] == "Bearer"
    # Module 06's own reply is in the server log against the request ID, not in the response.
    assert body["detail"] not in resp.text
    assert any("req-428" in r.getMessage() and body["detail"] in r.getMessage() for r in caplog.records)


def test_username_limit_returns_429_with_retry_after(monkeypatch, redis):
    monkeypatch.setattr(get_settings(), "sso_login_username_failures_per_minute", 3)
    monkeypatch.setattr(get_settings(), "sso_login_ip_failures_per_minute", 0)
    auth = _stub_auth(monkeypatch, httpx.Response(400, json={"detail": "Invalid user credentials"}))

    assert [_login("Alice").status_code for _ in range(3)] == [401, 401, 401]
    resp = _login("alice ")  # same account, different case/spacing
    assert resp.status_code == 429
    assert 1 <= int(resp.headers["Retry-After"]) <= 60
    assert len(auth.calls) == 3  # the blocked attempt never reached Module 06
    # Redis holds a hash, never the raw username.
    assert not any("alice" in k.lower() for k in redis.data)
    # Another account from the same IP is unaffected (IP limit off here).
    assert _login("bob").status_code == 401


def test_ip_limit_spans_usernames(monkeypatch, redis):
    monkeypatch.setattr(get_settings(), "sso_login_ip_failures_per_minute", 4)
    monkeypatch.setattr(get_settings(), "sso_login_username_failures_per_minute", 0)
    _stub_auth(monkeypatch, httpx.Response(400, json={"detail": "Invalid user credentials"}))

    assert [_login(f"user{i}").status_code for i in range(4)] == [401] * 4
    assert _login("someone-else").status_code == 429


def test_successful_logins_do_not_count(monkeypatch, redis):
    monkeypatch.setattr(get_settings(), "sso_login_username_failures_per_minute", 2)
    _stub_auth(monkeypatch, httpx.Response(200, json="tok"))
    assert all(_login().status_code == 200 for _ in range(5))
    assert redis.data == {}


def test_redis_down_fails_open(monkeypatch):
    monkeypatch.setattr(app.state, "redis_client", FakeRedis(broken=True), raising=False)
    _stub_auth(monkeypatch, httpx.Response(400, json={"detail": "Invalid user credentials"}))
    assert _login().status_code == 401


def test_auth_service_unreachable_is_plain_503(monkeypatch, redis):
    _stub_auth(monkeypatch, httpx.ConnectError("connection refused to raptor-keycloak-api:8800"))
    resp = _login()
    assert resp.status_code == 503
    assert resp.json()["detail"] == "Authentication service unavailable" and resp.json()["status"] == 503
    assert redis.data == {}  # an outage is not a failed login


def test_auth_service_5xx_is_plain_503(monkeypatch, redis):
    _stub_auth(monkeypatch, httpx.Response(500, json={"detail": "Traceback: KeyError 'access_token'"}))
    resp = _login()
    assert resp.status_code == 503
    assert "Traceback" not in resp.text
    assert redis.data == {}


def test_malformed_token_reply_is_plain_503(monkeypatch, redis):
    _stub_auth(monkeypatch, httpx.Response(200, json={"unexpected": "shape"}))
    resp = _login()
    assert resp.status_code == 503
    assert "unexpected" not in resp.text


# --- logout: Module 06's reply is never echoed either (review follow-up) ---
LOGOUT = f"/api/{V}/sso/logout"


def _stub_logout(monkeypatch, reply, sent=None):
    async def verified(request, settings=None):
        return {"sub": "u-1"}

    async def fake(url, token):
        if sent is not None:
            sent.append(token)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(sso, "verify_jwt", verified)
    monkeypatch.setattr(sso, "_post_logout", fake)


def _logout(**kw):
    return client.post(LOGOUT, headers={"Authorization": "Bearer tok", "X-Request-ID": "req-logout"}, **kw)


def test_logout_success(monkeypatch):
    _stub_logout(monkeypatch, httpx.Response(204))
    resp = _logout()
    assert resp.status_code == 200


# --- BF05-13 / VIE01-438: the bearer header alone is enough; the realm comes from the verified token ---

def test_logout_needs_no_cookie(monkeypatch):
    sent = []
    _stub_logout(monkeypatch, httpx.Response(204), sent)
    assert _logout().status_code == 200                      # no cookie at all
    assert sent == ["tok"]                                   # only the bearer token goes to Module 06


def test_a_realm_cookie_from_the_caller_is_not_passed_on(monkeypatch):
    seen = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, **kw):
            seen.append(kw)
            return httpx.Response(204)

    async def verified(request, settings=None):
        return {"sub": "u-1"}
    monkeypatch.setattr(sso, "verify_jwt", verified)
    monkeypatch.setattr(sso.httpx, "AsyncClient", _Client)
    assert _logout(cookies={"realm_name": "master"}).status_code == 200
    assert seen == [{"headers": {"Authorization": "Bearer tok"}}]


def test_logout_with_an_invalid_token_is_401_and_never_reaches_module06(monkeypatch):
    called = []

    async def fake(url, token):
        called.append(token)
        return httpx.Response(204)
    monkeypatch.setattr(sso, "_post_logout", fake)
    resp = client.post(LOGOUT, headers={"Authorization": "Bearer not.a.jwt"})
    assert resp.status_code == 401 and called == []


def test_logout_without_a_token_is_401(monkeypatch):
    _stub_logout(monkeypatch, httpx.Response(204))
    assert client.post(LOGOUT).status_code == 401


@pytest.mark.parametrize("status, expected", [(401, 401), (404, 404), (500, 503)])
def test_logout_failure_never_echoes_module06(monkeypatch, caplog, status, expected):
    _stub_logout(monkeypatch, httpx.Response(status, text="Traceback: user 1234 not found in realm"))
    with caplog.at_level(logging.INFO, logger="app.routers.sso"):
        resp = _logout()
    assert resp.status_code == expected
    assert "Traceback" not in resp.text
    assert any("req-logout" in r.getMessage() and "Traceback" in r.getMessage() for r in caplog.records)


def test_logout_auth_service_unreachable_is_plain_503(monkeypatch):
    _stub_logout(monkeypatch, httpx.ConnectError("connection refused to raptor-keycloak-api:8800"))
    resp = _logout()
    assert resp.status_code == 503
    assert resp.json()["detail"] == "Authentication service unavailable" and resp.json()["status"] == 503


# --- BF05-13 / VIE01-438: login sets no cookies (nothing read them; the token goes in the header) ---

@pytest.mark.parametrize("public_url", ["", "https://host:8013"])
def test_login_sets_no_cookies(monkeypatch, redis, public_url):
    monkeypatch.setattr(get_settings(), "public_url", public_url)
    _stub_auth(monkeypatch, httpx.Response(200, json="tok-123"))
    resp = _login()
    assert resp.status_code == 200 and resp.json()["access_token"] == "tok-123"
    assert resp.headers.get_list("set-cookie") == []


def test_logout_clears_cookies_left_by_older_versions(monkeypatch):
    _stub_logout(monkeypatch, httpx.Response(204))
    resp = _logout(cookies={"realm_name": "dhtsolution", "access_token": "old"})
    assert resp.status_code == 200
    cleared = " ".join(resp.headers.get_list("set-cookie"))
    assert "realm_name=" in cleared and "access_token=" in cleared
