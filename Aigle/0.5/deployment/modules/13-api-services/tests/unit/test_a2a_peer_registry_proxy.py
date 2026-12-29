"""
BF05-8: the gateway's peer-registry routes (/a2a/agents/register, DELETE /a2a/agents/{id},
/a2a/agents/{id}/heartbeat) need the `a2a-admin` realm role, and forward the caller's JWT `sub`
to Module 21 as X-User-ID, where it is stored as the card's owner. Listing stays open to every
authenticated user.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_a2a_peer_registry_proxy.py -v
"""
import os
import sys
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
# Same values as the other test files: settings are cached on first use and this file sorts first,
# so a different GATEWAY_KAFKA_TOPICS here would leak into every Kafka test after it.
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import httpx
import pytest
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from app.routers import agent_protocol
from fastapi.testclient import TestClient

A2A = f"/api/{get_settings().api_version}/a2a"
CARD = {"id": "peer-1", "name": "Peer", "endpoint": "https://agent.example.com"}
_user: dict = {}


class _FakeResponse:
    status_code = 200
    content = b'{"ok": true}'
    headers: ClassVar[dict] = {"content-type": "application/json"}


class _FakeAsyncClient:
    """Replaces the httpx.AsyncClient agent_protocol._proxy() constructs inline. Patched into
    agent_protocol's own `httpx` name only, so no other module sees the fake."""
    calls: ClassVar[list] = []

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def request(self, method, url, headers=None, params=None, content=None, **kw):
        _FakeAsyncClient.calls.append({"method": method, "url": url,
                                       "headers": {k.lower(): v for k, v in (headers or {}).items()}})
        return _FakeResponse()


@pytest.fixture
def fake():
    _FakeAsyncClient.calls = []

    async def _current():
        return _user

    saved = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_current_user] = _current
    _user.clear()
    _user.update({"sub": "jwt-verified-user-42", "realm_access": {"roles": ["user_basic", "a2a-admin"]}})
    fake_httpx = SimpleNamespace(AsyncClient=_FakeAsyncClient, RequestError=httpx.RequestError)
    with patch.object(agent_protocol, "httpx", fake_httpx):
        yield _FakeAsyncClient
    if saved is None:
        app.dependency_overrides.pop(get_current_user, None)
    else:
        app.dependency_overrides[get_current_user] = saved


client = TestClient(app)
AUTH = {"Authorization": "Bearer x"}

WRITE_ROUTES = [
    ("POST", "/agents/register", "/a2a/agents/register", {"json": CARD}),
    ("DELETE", "/agents/peer-1", "/a2a/agents/peer-1", {}),
    ("POST", "/agents/peer-1/heartbeat", "/a2a/agents/peer-1/heartbeat", {}),
]


@pytest.mark.parametrize(("method", "path", "upstream", "kwargs"), WRITE_ROUTES)
def test_a2a_admin_is_forwarded_with_its_sub(fake, method, path, upstream, kwargs):
    r = client.request(method, f"{A2A}{path}", headers=AUTH, **kwargs)
    assert r.status_code == 200, r.text
    assert len(fake.calls) == 1
    assert fake.calls[0]["url"].endswith(upstream)
    assert fake.calls[0]["headers"]["x-user-id"] == "jwt-verified-user-42"


@pytest.mark.parametrize(("method", "path", "upstream", "kwargs"), WRITE_ROUTES)
def test_without_a2a_admin_is_refused_and_not_forwarded(fake, method, path, upstream, kwargs):
    _user["realm_access"] = {"roles": ["user_basic", "guardrail-admin"]}
    r = client.request(method, f"{A2A}{path}", headers=AUTH, **kwargs)
    assert r.status_code == 403
    assert "a2a-admin" in r.json()["detail"]
    assert fake.calls == []


@pytest.mark.parametrize(("method", "path", "upstream", "kwargs"), WRITE_ROUTES)
def test_token_without_realm_access_is_refused(fake, method, path, upstream, kwargs):
    _user.pop("realm_access")
    r = client.request(method, f"{A2A}{path}", headers=AUTH, **kwargs)
    assert r.status_code == 403
    assert fake.calls == []


@pytest.mark.parametrize(("method", "path", "upstream", "kwargs"), WRITE_ROUTES)
def test_token_without_sub_is_refused(fake, method, path, upstream, kwargs):
    _user["sub"] = ""
    r = client.request(method, f"{A2A}{path}", headers=AUTH, **kwargs)
    assert r.status_code == 403
    assert fake.calls == []


def test_client_supplied_x_user_id_cannot_claim_another_owner(fake):
    """Ingress strips it; the gateway then sets X-User-ID from the verified JWT only."""
    r = client.post(f"{A2A}/agents/register", json=CARD, headers={**AUTH, "X-User-ID": "someone-else"})
    assert r.status_code == 200
    assert fake.calls[0]["headers"]["x-user-id"] == "jwt-verified-user-42"


def test_listing_needs_no_a2a_admin_and_sends_no_identity(fake):
    _user["realm_access"] = {"roles": ["user_basic"]}
    r = client.get(f"{A2A}/agents", headers={**AUTH, "X-User-ID": "someone-else"})
    assert r.status_code == 200
    assert "x-user-id" not in fake.calls[0]["headers"]
