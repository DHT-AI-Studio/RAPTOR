"""
guardrail.py's policy CRUD / system-switch proxy ("Guardrail Proxy" tag).

Two user gates: get_current_user (JWT + module 06 /auth/permission, UMA) and then the
`guardrail-admin` realm role (_require_guardrail_admin), since UMA on /guardrail/* admits
user_basic. Once both pass, the gateway calls module 23 with a dual identity: its own
service token (svc-13-api-gateway) in Authorization and the caller's JWT in
X-User-Authorization, so module 23 can re-verify the admin user itself.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_guardrail_proxy.py -v
"""
import os
import sys
from typing import ClassVar
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from fastapi.testclient import TestClient

GUARDRAIL = f"/api/{get_settings().api_version}/guardrail"
POLICY_ID = str(uuid4())
_user: dict = {}


class _FakeResponse:
    """Stands in for the httpx.Response forward_request() reads (.json(), .content)."""
    def __init__(self, status_code=200, json_body=None):
        self.status_code = status_code
        self._json = json_body if json_body is not None else {}
        self.content = b"{}" if json_body is not None else b""

    def json(self):
        return self._json


class _FakeAsyncClient:
    """Replaces the httpx.AsyncClient() guardrail.py's forward_request() constructs
    inline (it does not use the shared get_http_client dependency, unlike the other
    proxy routers), so dependency_overrides can't reach it -- patch the class instead."""
    calls: ClassVar[list] = []
    response = _FakeResponse()

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def request(self, method, url, headers=None, params=None, content=None, **kw):
        _FakeAsyncClient.calls.append({"method": method, "url": url, "content": content,
                                       "headers": {k.lower(): v for k, v in (headers or {}).items()}})
        return _FakeAsyncClient.response


@pytest.fixture
def fake():
    _FakeAsyncClient.calls = []
    _FakeAsyncClient.response = _FakeResponse(200, {"ok": True})

    async def _current():
        return _user

    saved = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = _current
    _user.clear()
    _user.update({"sub": "jwt-verified-user-42", "realm_access": {"roles": ["user_basic", "guardrail-admin"]}})
    with patch("app.routers.guardrail.httpx.AsyncClient", _FakeAsyncClient):
        yield _FakeAsyncClient
    if saved is None:
        app.dependency_overrides.pop(get_current_user, None)
    else:
        app.dependency_overrides[get_current_user] = saved


client = TestClient(app)
AUTH = {"Authorization": "Bearer x"}


ROUTES = [
    ("GET", "/policies", {}),
    ("GET", "/policies/active", {}),
    ("GET", "/policies/template", {}),
    ("GET", f"/policies/{POLICY_ID}", {}),
    ("POST", "/policies", {"params": {"name": "n", "version": "v"}, "content": b"desc"}),
    ("POST", "/policies/upload", {"files": {"file": ("policy.yaml", b"desc", "text/plain")},
                                   "data": {"name": "n", "version": "v"}}),
    ("PUT", f"/{POLICY_ID}", {"json": {"raw_content": "x"}}),
    ("PUT", f"/policies/{POLICY_ID}/activate", {}),
    ("PUT", f"/policies/{POLICY_ID}/deactivate", {}),
    ("DELETE", f"/policies/{POLICY_ID}", {}),
    ("POST", "/system/enable", {}),
    ("POST", "/system/disable", {}),
    ("POST", "/system/policy/enable", {}),
    ("POST", "/system/policy/disable", {}),
    ("GET", "/system/status", {}),
]


@pytest.mark.parametrize(("method", "path", "kwargs"), ROUTES)
def test_every_route_forwards_for_a_guardrail_admin(fake, method, path, kwargs):
    r = client.request(method, f"{GUARDRAIL}{path}", headers=AUTH, **kwargs)
    assert r.status_code < 400, f"{method} {path} should be forwarded, got {r.status_code}: {r.text}"
    assert len(fake.calls) == 1
    assert fake.calls[0]["headers"]["x-user-authorization"] == AUTH["Authorization"]


@pytest.mark.parametrize("roles", [["user_basic", "user_standard"], ["Developer"], []])
@pytest.mark.parametrize(("method", "path", "kwargs"), ROUTES)
def test_every_route_is_403_without_guardrail_admin_and_never_reaches_module_23(fake, method, path, kwargs, roles):
    """UMA (get_current_user) passing is not enough: /guardrail/* UMA admits user_basic."""
    _user["realm_access"] = {"roles": roles}
    r = client.request(method, f"{GUARDRAIL}{path}", headers=AUTH, **kwargs)
    assert r.status_code == 403
    assert r.json()["detail"] == "Requires the guardrail-admin role"
    assert fake.calls == []


def test_missing_realm_access_is_403(fake):
    _user.pop("realm_access")
    assert client.post(f"{GUARDRAIL}/system/disable", headers=AUTH).status_code == 403
    assert fake.calls == []


def test_every_proxy_route_is_admin_gated():
    """Guard against a new endpoint being added without the role check."""
    from app.routers.guardrail import require_guardrail_admin, router
    assert any(d.dependency is require_guardrail_admin for d in router.dependencies)


def test_permission_denied_never_reaches_module_23(fake):
    from fastapi import HTTPException

    async def _denied():
        raise HTTPException(status_code=403, detail="access_denied")

    app.dependency_overrides[get_current_user] = _denied
    r = client.get(f"{GUARDRAIL}/policies", headers=AUTH)
    assert r.status_code == 403
    assert fake.calls == []


def test_disable_actually_forwards_to_module_23(fake):
    fake.response = _FakeResponse(200, {"enabled": False})
    r = client.post(f"{GUARDRAIL}/system/disable", headers=AUTH)
    assert r.status_code == 200 and r.json() == {"enabled": False}
    assert fake.calls[0]["url"].endswith("/guardrail/system/disable")


def test_forwards_service_token_and_user_jwt_as_dual_identity(fake, monkeypatch):
    """CF-3 / GRD-X2: Authorization = the gateway's service token, X-User-Authorization = the
    admin's own JWT, so module 23 can verify both identities on the same call."""
    from app.services import service_identity

    async def headers(settings=None, *, force=False):
        return {"Authorization": "Bearer svc-13-token"}

    monkeypatch.setattr(service_identity, "authorization_headers", headers)
    r = client.post(f"{GUARDRAIL}/system/disable", headers={"Authorization": "Bearer user-jwt"})
    assert r.status_code == 200
    [call] = fake.calls
    assert call["headers"]["authorization"] == "Bearer svc-13-token"
    assert call["headers"]["x-user-authorization"] == "Bearer user-jwt"


def test_without_a_service_token_the_users_jwt_is_never_sent_as_authorization(fake):
    client.post(f"{GUARDRAIL}/system/disable", headers={"Authorization": "Bearer user-jwt"})
    [call] = fake.calls
    assert "authorization" not in call["headers"]
    assert call["headers"]["x-user-authorization"] == "Bearer user-jwt"


def test_client_supplied_x_user_authorization_is_replaced_with_the_callers_real_jwt(fake):
    """A user cannot smuggle someone else's (e.g. an admin's) token past the gateway."""
    client.post(f"{GUARDRAIL}/system/disable",
                headers={"Authorization": "Bearer user-jwt", "X-User-Authorization": "Bearer stolen-admin-jwt"})
    [call] = fake.calls
    assert call["headers"]["x-user-authorization"] == "Bearer user-jwt"
    assert "stolen-admin-jwt" not in str(call["headers"])


def test_debug_log_says_whether_the_service_bearer_was_attached(fake, monkeypatch, caplog):
    from app.services import service_identity

    async def headers(settings=None, *, force=False):
        return {"Authorization": "Bearer svc-13-token"}

    monkeypatch.setattr(service_identity, "authorization_headers", headers)
    with caplog.at_level("DEBUG", logger="app.middlewares.guardrail"):
        client.get(f"{GUARDRAIL}/policies", headers=AUTH)
    assert "[guardrail-proxy] GET /guardrail/policies -> HTTP 200 (service Bearer attached: True, user token forwarded: True)" in caplog.text
    assert "svc-13-token" not in caplog.text
