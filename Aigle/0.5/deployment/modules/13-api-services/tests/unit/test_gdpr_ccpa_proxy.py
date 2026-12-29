"""
PRIV-X6: the gateway's CCPA routes (/gdpr/ccpa/*) -- scoped to the JWT sub
(never a caller-supplied id), limit and opt-out passing the caller's IP on for
hashing -- and benchmark schema uploads, runs and optimizations refused while
the caller's CCPA sensitive-data limit is on (503 when it can't be checked).

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_gdpr_ccpa_proxy.py -v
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
from app.routers import benchmark as benchmark_router
from fastapi.testclient import TestClient

V = get_settings().api_version
GDPR = f"/api/{V}/gdpr"
BENCH = f"/api/{V}/benchmark"
SUB = "jwt-verified-user-42"
_user: dict = {}


class _FakeClient:
    """Module 33 for both the CCPA proxy (request) and the limit check (get)."""

    def __init__(self):
        self.calls: list = []
        self.limit_status: object = {"sensitive_limit": False}

    async def request(self, method, url, headers=None, timeout=None, json=None, **kwargs):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {}), "json": json})
        return httpx.Response(200, json={"ok": True}, request=httpx.Request(method, url))

    async def get(self, url, headers=None, timeout=None, **kwargs):
        self.calls.append({"method": "GET", "url": url, "headers": dict(headers or {}), "json": None})
        if isinstance(self.limit_status, Exception):
            raise self.limit_status
        if isinstance(self.limit_status, int):
            return httpx.Response(self.limit_status, json={}, request=httpx.Request("GET", url))
        return httpx.Response(200, json=self.limit_status, request=httpx.Request("GET", url))


@pytest.fixture
def fake(monkeypatch):
    fake = _FakeClient()
    forwarded: list = []

    async def _forward_request(request, path, **kwargs):     # Module 22, for the benchmark routes
        forwarded.append(path)
        return {"forwarded": path}

    monkeypatch.setattr(benchmark_router, "forward_request", _forward_request)
    fake.forwarded = forwarded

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
AUTH = {"Authorization": "Bearer x", "X-User-ID": "someone-else", "X-Forwarded-For": "203.0.113.7"}


# ── CCPA routes ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("method", "path", "body", "upstream"), [
    ("POST", "/ccpa/correct", {"field": "lastName", "value": "Lin"}, "/ccpa/correct"),
    ("POST", "/ccpa/limit-sensitive", None, "/ccpa/limit-sensitive"),
    ("POST", "/ccpa/opt-out-of-sale", None, "/ccpa/opt-out-of-sale"),
    ("GET", "/ccpa/privacy-rights", None, "/ccpa/privacy-rights"),
])
def test_ccpa_routes_forward_for_the_jwt_sub(fake, method, path, body, upstream):
    r = client.request(method, f"{GDPR}{path}", json=body, headers=AUTH)
    assert r.status_code == 200
    [call] = fake.calls
    assert call["method"] == method and call["url"].endswith(upstream)
    assert call["headers"]["X-User-ID"] == SUB          # never the caller-supplied header


def test_correct_forwards_the_body(fake):
    client.post(f"{GDPR}/ccpa/correct", json={"field": "lastName", "value": "Lin"}, headers=AUTH)
    assert fake.calls[0]["json"] == {"field": "lastName", "value": "Lin"}


@pytest.mark.parametrize("value", ["", "x" * 256])
def test_correct_refuses_an_empty_or_overlong_value_without_forwarding(fake, value):
    r = client.post(f"{GDPR}/ccpa/correct", json={"field": "lastName", "value": value}, headers=AUTH)
    assert r.status_code == 422
    assert fake.calls == []


def test_limit_defaults_to_on_and_can_be_lifted(fake):
    client.post(f"{GDPR}/ccpa/limit-sensitive", headers=AUTH)
    client.post(f"{GDPR}/ccpa/limit-sensitive", json={"limit": False}, headers=AUTH)
    assert [c["json"] for c in fake.calls] == [{"limit": True}, {"limit": False}]


@pytest.mark.parametrize("path", ["/ccpa/limit-sensitive", "/ccpa/opt-out-of-sale"])
def test_choices_pass_the_caller_ip_on_for_hashing(fake, path):
    client.post(f"{GDPR}{path}", headers=AUTH)
    assert fake.calls[0]["headers"]["X-Forwarded-For"] == "203.0.113.7"


# ── Benchmark under the sensitive-data limit ────────────────────────────────

SCHEMA = {"name": "s", "test_cases": [{"id": "t1", "input": {"query": "q"}}],
          "scoring": {"dimensions": [{"name": "relevance", "weight": 1.0, "method": "exact_match"}]}}
GATED = [
    ("POST", "/runs", {"schema_id": "s-1"}),
    ("POST", "/optimize", {"goal": "g"}),
    ("POST", "/optimize/exp-1/confirm", None),
]


@pytest.mark.parametrize(("method", "path", "body"), GATED)
def test_benchmark_writes_refused_while_limited(fake, method, path, body):
    fake.limit_status = {"sensitive_limit": True}
    r = client.request(method, f"{BENCH}{path}", json=body, headers=AUTH)
    assert r.status_code == 403 and "CCPA" in r.text
    assert fake.forwarded == []
    [check] = fake.calls
    assert check["url"].endswith("/ccpa/sensitive-limit/status") and check["headers"]["X-User-ID"] == SUB


def test_schema_uploads_refused_while_limited(fake):
    fake.limit_status = {"sensitive_limit": True}
    assert client.post(f"{BENCH}/schemas", json=SCHEMA, headers=AUTH).status_code == 403
    r = client.post(f"{BENCH}/schemas/upload", files={"file": ("s.json", b"{}", "application/json")}, headers=AUTH)
    assert r.status_code == 403
    assert fake.forwarded == []


def test_benchmark_runs_when_not_limited(fake):
    r = client.post(f"{BENCH}/optimize/exp-1/confirm", headers=AUTH)
    assert r.status_code == 200 and fake.forwarded == ["/optimize/exp-1/confirm"]


@pytest.mark.parametrize("failure", [httpx.ConnectError("down"), 500, {"unexpected": 1}, {"sensitive_limit": "yes"}])
def test_limit_check_that_fails_denies(fake, failure):
    fake.limit_status = failure
    r = client.post(f"{BENCH}/optimize/exp-1/confirm", headers=AUTH)
    assert r.status_code == 503 and fake.forwarded == []


def test_reads_and_stops_are_not_gated(fake, monkeypatch):
    fake.limit_status = {"sensitive_limit": True}
    r = client.post(f"{BENCH}/optimize/exp-1/stop", headers=AUTH)
    assert r.status_code == 200 and fake.calls == []
