"""CF-3 / GRD-X2 dual identity: Module 23 admin routes need a service token AND an admin user token.

main.app's real routers are mounted behind the real ServiceAuthMiddleware on a bare FastAPI app
(main.app's lifespan needs Postgres and Redis). raptor-keycloak-api is an httpx.MockTransport
that answers both GET /admin/keycloak/client/authenticate (service token, Authorization) and
GET /admin/keycloak/user/authenticate (user token, forwarded from X-User-Authorization).
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from app import main
from app.core import user_auth
from app.core.service_auth import ServiceAuthMiddleware
from app.services import state
from fastapi import FastAPI
from fastapi.testclient import TestClient

SVC_URL = "http://raptor-keycloak-api:8800/admin/keycloak/client/authenticate"
USER_URL = "http://raptor-keycloak-api:8800/admin/keycloak/user/authenticate"

SERVICES = {"svc-13-token": "svc-13-api-gateway", "svc-07-token": "svc-07-aiml"}
USERS = {
    "admin-jwt": ["user_basic", "user_standard", "guardrail-admin"],
    "basic-jwt": ["user_basic", "user_standard"],
    "dev-jwt": ["Developer"],
}


def _settings(**over):
    base = {
        "service_auth_enabled": True,
        "service_auth_verify_url": SVC_URL,
        "service_auth_allowed_clients": "",
        "service_auth_cache_seconds": 30.0,
        "user_auth_verify_url": USER_URL,
        "admin_role": "guardrail-admin",
        "admin_allowed_clients": "svc-13-api-gateway",
    }
    base.update(over)
    return SimpleNamespace(**base)


class _KeycloakApi:
    """Fake raptor-keycloak-api. `user_answer` overrides the user-verify reply (Response or exception)."""

    def __init__(self):
        self.calls: list[httpx.Request] = []
        self.user_answer = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        token = request.headers["authorization"].removeprefix("Bearer ")
        if str(request.url).startswith(SVC_URL):
            if token in SERVICES:
                return httpx.Response(200, json={"authenticated": True, "client_id": SERVICES[token],
                                                 "roles": [], "expires_in": 300})
            if token in USERS:
                return httpx.Response(403, json={"detail": "not a service-account token"})
            return httpx.Response(401, json={"detail": "invalid token"})
        assert str(request.url).startswith(USER_URL)
        if self.user_answer is not None:
            if isinstance(self.user_answer, Exception):
                raise self.user_answer
            return self.user_answer
        if token in USERS:
            return httpx.Response(200, json={"authenticated": True, "subject": f"sub-{token}",
                                             "username": token, "roles": USERS[token], "expires_in": 300})
        if token in SERVICES:
            return httpx.Response(403, json={"detail": "not a user token"})
        return httpx.Response(401, json={"detail": "invalid token"})

    def user_calls(self):
        return [c for c in self.calls if str(c.url).startswith(USER_URL)]


@pytest.fixture
def kc(monkeypatch):
    api = _KeycloakApi()
    transport = httpx.MockTransport(api)
    monkeypatch.setattr(user_auth, "_transport", transport)
    monkeypatch.setattr(user_auth, "get_settings", lambda: _settings())
    user_auth.reset_cache()

    async def _noop(*a, **k):
        return None

    monkeypatch.setattr(state, "set_enabled", _noop)
    monkeypatch.setattr(main, "_missing_guard_models", lambda *a, **k: _noop())

    app = FastAPI()
    app.router.routes.extend(main.app.routes)
    app.add_middleware(ServiceAuthMiddleware, settings=_settings(), transport=transport)
    api.client = TestClient(app, raise_server_exceptions=False)
    yield api
    user_auth.reset_cache()


def _h(service="svc-13-token", user=None, raw_user=None):
    h = {"Authorization": f"Bearer {service}"} if service else {}
    if user:
        h["X-User-Authorization"] = f"Bearer {user}"
    if raw_user is not None:
        h["X-User-Authorization"] = raw_user
    return h


DISABLE = "/guardrail/system/disable"


def test_service_and_admin_user_together_are_allowed(kc):
    r = kc.client.post(DISABLE, headers=_h(user="admin-jwt"))
    assert r.status_code == 200, r.text
    assert r.json() == {"enabled": False}


def test_service_token_alone_is_401_on_admin_routes(kc):
    """The reviewer's scenario through a leaked/compromised service: no user, no admin action."""
    r = kc.client.post(DISABLE, headers=_h())
    assert r.status_code == 401
    assert "X-User-Authorization" in r.json()["detail"]


def test_admin_user_token_alone_is_401(kc):
    """The user token in Authorization is not a service token: the middleware stops it first."""
    r = kc.client.post(DISABLE, headers={"Authorization": "Bearer admin-jwt"})
    assert r.status_code in (401, 403)
    assert kc.user_calls() == []


@pytest.mark.parametrize("user", ["basic-jwt", "dev-jwt"])
def test_authenticated_user_without_guardrail_admin_is_403(kc, user):
    r = kc.client.post(DISABLE, headers=_h(user=user))
    assert r.status_code == 403
    assert r.json()["detail"] == "Requires the guardrail-admin role"


def test_service_token_in_the_user_slot_is_403(kc):
    assert kc.client.post(DISABLE, headers=_h(user="svc-13-token")).status_code == 403


def test_invalid_user_token_is_401(kc):
    r = kc.client.post(DISABLE, headers=_h(user="forged"))
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Bearer")


@pytest.mark.parametrize("raw", ["admin-jwt", "Basic admin-jwt", "Bearer ", ""])
def test_malformed_user_header_is_401(kc, raw):
    assert kc.client.post(DISABLE, headers=_h(raw_user=raw)).status_code == 401


def test_non_gateway_service_is_403_even_with_an_admin_user(kc):
    """svc-07-aiml only needs /guardrail/policy/decide; it may not use admin routes."""
    r = kc.client.post(DISABLE, headers=_h(service="svc-07-token", user="admin-jwt"))
    assert r.status_code == 403
    assert kc.user_calls() == []  # rejected before the user token is even sent anywhere


@pytest.mark.parametrize("answer", [httpx.ConnectError("down"), httpx.Response(500), httpx.Response(200, text="x"),
                                    httpx.Response(200, json={"authenticated": True})])
def test_verifier_problems_fail_closed_503(kc, answer):
    kc.user_answer = answer
    assert kc.client.post(DISABLE, headers=_h(user="admin-jwt")).status_code == 503


def test_positive_user_answer_is_cached(kc):
    kc.client.post(DISABLE, headers=_h(user="admin-jwt"))
    kc.client.post(DISABLE, headers=_h(user="admin-jwt"))
    assert len(kc.user_calls()) == 1


def test_every_admin_route_requires_the_user_token_and_data_plane_does_not(kc):
    admin_paths, checked = ("/guardrail/policies", "/guardrail/system/"), 0
    for path, methods in main.app.openapi()["paths"].items():
        concrete = path.replace("{", "").replace("}", "")
        is_admin = path.startswith(admin_paths) or path == "/guardrail/{policy_id}"
        for method in methods:
            code = kc.client.request(method.upper(), concrete, headers=_h()).status_code
            if is_admin:
                assert code == 401, f"{method} {path} admin route reachable with a service token only"
                checked += 1
            elif path.startswith(("/guardrail/policy/decide", "/policy/", "/guard/")):
                assert code not in (401, 403), f"{method} {path} data-plane route now needs a user token"
    assert checked >= 15


def test_disabled_service_auth_needs_no_user_token(kc, monkeypatch):
    monkeypatch.setattr(user_auth, "get_settings", lambda: _settings(service_auth_enabled=False))
    app = FastAPI()
    app.router.routes.extend(main.app.routes)
    app.add_middleware(ServiceAuthMiddleware, settings=_settings(service_auth_enabled=False))
    assert TestClient(app).post(DISABLE).status_code == 200


def test_tokens_are_not_logged(kc, caplog):
    with caplog.at_level("DEBUG"):
        kc.client.post(DISABLE, headers=_h(user="basic-jwt"))
        kc.client.post(DISABLE, headers=_h(user="admin-jwt"))
    assert "Bearer basic-jwt" not in caplog.text and "Bearer admin-jwt" not in caplog.text


def test_describe():
    assert "disabled" in user_auth.describe(_settings(service_auth_enabled=False))
    line = user_auth.describe(_settings())
    assert "guardrail-admin" in line and "svc-13-api-gateway" in line
