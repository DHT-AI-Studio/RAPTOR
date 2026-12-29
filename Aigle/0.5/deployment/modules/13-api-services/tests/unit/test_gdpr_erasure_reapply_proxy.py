"""
PRIV-X5: the gateway routes for re-applying erasures after a backup restore
-- gdpr-admin only, forwarded to Module 33 (the re-apply with the admin as
X-Requested-By, never an X-User-ID), Module 33's 202 kept.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_gdpr_erasure_reapply_proxy.py -v
"""
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import httpx
import pytest
from app.api.dependencies import get_current_user, get_http_client
from app.core.config import get_settings
from app.main import app
from fastapi.testclient import TestClient

GDPR = f"/api/{get_settings().api_version}/gdpr"
SUB = "dpo-1"
ENTRY = {"job_id": "9b2f0c5e-1d2a-4c1e-9a6b-2f8e7d6c5b4a", "user_id": "alice", "completed_at": "2026-12-01T00:00:00Z"}
_user: dict = {}


class _FakeClient:
    def __init__(self):
        self.calls: list = []
        self.status = 200

    async def request(self, method, url, headers=None, timeout=None, json=None, **kwargs):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {}), "json": json,
                           "params": kwargs.get("params")})
        body = {"detail": "internal detail"} if self.status >= 400 else {"ok": True}
        return httpx.Response(self.status, json=body, request=httpx.Request(method, url))


@pytest.fixture
def fake():
    fake = _FakeClient()

    async def _current():
        return _user

    saved = {dep: app.dependency_overrides.get(dep) for dep in (get_current_user, get_http_client)}
    app.dependency_overrides[get_current_user] = _current
    app.dependency_overrides[get_http_client] = lambda: fake
    _user.clear()
    _user.update({"sub": SUB})
    yield fake
    for dep, prev in saved.items():
        if prev is None:
            app.dependency_overrides.pop(dep, None)
        else:
            app.dependency_overrides[dep] = prev


client = TestClient(app)
AUTH = {"Authorization": "Bearer x", "X-User-ID": "someone-else"}


def _admin():
    _user["realm_access"] = {"roles": ["gdpr-admin"]}


def test_both_routes_are_gdpr_admin_only(fake):
    assert client.get(f"{GDPR}/admin/erasure/ledger", headers=AUTH).status_code == 403
    assert client.post(f"{GDPR}/admin/erasure/reapply", json={"erasures": [ENTRY]}, headers=AUTH).status_code == 403
    assert fake.calls == []


def test_the_ledger_forwards_since(fake):
    _admin()
    assert client.get(f"{GDPR}/admin/erasure/ledger", params={"since": "2026-12-01T00:00:00Z"},
                      headers=AUTH).status_code == 200
    assert client.get(f"{GDPR}/admin/erasure/ledger", headers=AUTH).status_code == 200
    first, second = fake.calls
    assert (first["method"], first["url"].endswith("/admin/erasure/ledger")) == ("GET", True)
    assert first["params"] == {"since": "2026-12-01T00:00:00+00:00"} and second["params"] is None
    assert "X-User-ID" not in first["headers"]


def test_reapply_forwards_the_ledger_with_the_admin_and_keeps_202(fake):
    _admin()
    fake.status = 202
    r = client.post(f"{GDPR}/admin/erasure/reapply", json={"erasures": [ENTRY]}, headers=AUTH)
    assert r.status_code == 202 and r.json() == {"ok": True}
    [call] = fake.calls
    assert (call["method"], call["url"].endswith("/admin/erasure/reapply")) == ("POST", True)
    assert call["json"] == {"erasures": [ENTRY]}
    assert call["headers"]["X-Requested-By"] == SUB and "X-User-ID" not in call["headers"]


def test_an_oversized_ledger_is_refused_before_module_33(fake):
    _admin()
    r = client.post(f"{GDPR}/admin/erasure/reapply", json={"erasures": [ENTRY] * 1001}, headers=AUTH)
    assert r.status_code == 422 and fake.calls == []


def test_module_33_error_status_passes_through_without_its_text(fake):
    _admin()
    fake.status = 422
    r = client.post(f"{GDPR}/admin/erasure/reapply", json={}, headers=AUTH)
    assert r.status_code == 422 and "internal detail" not in r.text
