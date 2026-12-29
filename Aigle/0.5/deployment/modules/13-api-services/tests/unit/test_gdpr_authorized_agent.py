"""
PRIV-X2: CCPA authorized-agent routes. The upload is checked here (size, PDF)
and forwarded to Module 33 as the signed-in agent; review is gdpr-admin
only; an approved agent can read the export job they asked for.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_gdpr_authorized_agent.py -v
"""
import base64
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import httpx
import pytest
from app.api.dependencies import get_current_user, get_http_client
from app.core.config import get_settings
from app.main import app
from app.routers import gdpr
from fastapi.testclient import TestClient

GDPR = f"/api/{get_settings().api_version}/gdpr"
REQ = "4b0c6f0e-1111-4000-8000-000000000000"
JOB = "9a8b7c6d-2222-4000-8000-000000000000"
PDF = b"%PDF-1.7\nsigned\n%%EOF\n"
ADMIN = {"sub": "admin-1", "realm_access": {"roles": ["gdpr-admin"]}}
_user: dict = {}


class _FakeClient:
    def __init__(self):
        self.calls: list = []
        self.answer: httpx.Response | None = None

    async def request(self, method, url, headers=None, timeout=None, **kwargs):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {}), **kwargs})
        answer = self.answer or httpx.Response(200, json={"ok": True})
        answer.request = httpx.Request(method, url)
        return answer


@pytest.fixture
def fake():
    fake = _FakeClient()

    async def _current():
        return _user

    saved = {dep: app.dependency_overrides.get(dep) for dep in (get_current_user, get_http_client)}
    app.dependency_overrides[get_current_user] = _current
    app.dependency_overrides[get_http_client] = lambda: fake
    _user.clear()
    _user.update({"sub": "agent-1"})
    gdpr.limiter.reset()
    yield fake
    gdpr.limiter.reset()
    for dep, prev in saved.items():
        if prev is None:
            app.dependency_overrides.pop(dep, None)
        else:
            app.dependency_overrides[dep] = prev


client = TestClient(app)


def _upload(data=PDF, email="carol@example.com", kind="erasure"):
    return client.post(f"{GDPR}/authorized-agent", data={"subject_email": email, "request_type": kind},
                       files={"document": ("auth.pdf", data, "application/pdf")})


def test_the_upload_is_forwarded_as_the_signed_in_agent(fake):
    fake.answer = httpx.Response(202, json={"request_id": REQ, "status": "pending_review"})
    r = _upload()
    assert r.status_code == 202 and r.json()["status"] == "pending_review"
    (call,) = fake.calls
    assert call["method"] == "POST" and call["url"].endswith("/authorized-agent")
    assert call["headers"]["X-User-ID"] == "agent-1" and "X-Requested-By" not in call["headers"]
    assert call["json"] == {"subject_email": "carol@example.com", "request_type": "erasure",
                            "document_base64": base64.b64encode(PDF).decode()}


def test_not_a_pdf_or_too_large_never_reaches_module_33(fake, monkeypatch):
    assert _upload(data=b"MZ\x90\x00 an executable").status_code == 400
    monkeypatch.setattr(get_settings(), "gdpr_agent_document_max_bytes", 16)
    assert _upload(data=PDF + b"x" * 16).status_code == 413
    assert fake.calls == []


def test_only_erasure_and_export(fake):
    assert _upload(kind="dsar").status_code == 422
    assert fake.calls == []


def test_uploads_are_rate_limited(fake, monkeypatch):
    monkeypatch.setattr(get_settings(), "gdpr_agent_rate_limit", "2/hour")
    fake.answer = httpx.Response(202, json={"request_id": REQ})
    assert [_upload().status_code for _ in range(3)] == [202, 202, 429]


def test_an_agent_reads_their_own_requests_as_themselves(fake):
    client.get(f"{GDPR}/authorized-agent/requests")
    client.get(f"{GDPR}/authorized-agent/requests/{REQ}")
    assert [c["url"].split("8033")[1] for c in fake.calls] == [
        "/authorized-agent/requests", f"/authorized-agent/requests/{REQ}"]
    assert all(c["headers"]["X-User-ID"] == "agent-1" for c in fake.calls)


def test_a_malformed_request_id_is_400_before_any_call(fake):
    _user.update(ADMIN)
    assert client.get(f"{GDPR}/authorized-agent/requests/not-a-uuid").status_code == 400
    assert client.post(f"{GDPR}/admin/authorized-agents/not-a-uuid/approve", json={}).status_code == 400
    assert fake.calls == []


@pytest.mark.parametrize(("method", "path", "body"), [
    ("GET", "/admin/authorized-agents", None),
    ("GET", f"/admin/authorized-agents/{REQ}/document", None),
    ("POST", f"/admin/authorized-agents/{REQ}/approve", {}),
    ("POST", f"/admin/authorized-agents/{REQ}/reject", {"note": "no"}),
])
def test_review_needs_gdpr_admin(fake, method, path, body):
    r = client.request(method, f"{GDPR}{path}", json=body)
    assert r.status_code == 403 and fake.calls == []


def test_approval_passes_the_admin_and_the_public_url(fake):
    _user.update(ADMIN)
    fake.answer = httpx.Response(200, json={"job_id": JOB, "job_status": "pending_confirmation"})
    r = client.post(f"{GDPR}/admin/authorized-agents/{REQ}/approve", json={"power_of_attorney": True})
    assert r.status_code == 200
    (call,) = fake.calls
    assert call["headers"]["X-Requested-By"] == "admin-1" and call["headers"]["X-Public-Base-URL"]
    assert call["json"] == {"power_of_attorney": True, "note": None}


def test_a_rejection_needs_a_note(fake):
    _user.update(ADMIN)
    assert client.post(f"{GDPR}/admin/authorized-agents/{REQ}/reject", json={}).status_code == 422
    assert client.post(f"{GDPR}/admin/authorized-agents/{REQ}/reject", json={"note": "unsigned"}).status_code == 200
    assert fake.calls[0]["headers"]["X-Requested-By"] == "admin-1"


def test_the_list_filter_is_checked_and_forwarded(fake):
    _user.update(ADMIN)
    assert client.get(f"{GDPR}/admin/authorized-agents", params={"status": "bogus"}).status_code == 422
    client.get(f"{GDPR}/admin/authorized-agents", params={"status": "all", "limit": 5})
    assert fake.calls[0]["params"] == {"status": "all", "limit": 5}


def test_the_document_is_a_download_never_rendered(fake):
    _user.update(ADMIN)
    fake.answer = httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})
    r = client.get(f"{GDPR}/admin/authorized-agents/{REQ}/document")
    assert r.status_code == 200 and r.content == PDF
    assert r.headers["content-disposition"] == f'attachment; filename="authorization-{REQ}.pdf"'
    assert r.headers["content-security-policy"] == "sandbox" and r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(("job", "code"), [
    ({"user_id": "carol", "agent_id": "agent-1"}, 200),     # the approved agent
    ({"user_id": "carol", "agent_id": None}, 403),
    ({"user_id": "carol", "agent_id": "agent-2"}, 403),
    ({"user_id": "agent-1"}, 200),                         # their own
])
def test_an_approved_agent_can_read_the_export_job(fake, job, code):
    fake.answer = httpx.Response(200, json={"job_id": JOB, **job})
    assert client.get(f"{GDPR}/export/jobs/{JOB}").status_code == code


@pytest.mark.parametrize("code", ["confirmation_unavailable", "no_matching_account", "own_request", "already_reviewed"])
def test_why_a_review_was_refused_reaches_the_admin_as_a_code(fake, code):
    _user.update(ADMIN)
    fake.answer = httpx.Response(409, json={"detail": {"error": code, "message": "SECRET-MARKER internals"}})
    r = client.post(f"{GDPR}/admin/authorized-agents/{REQ}/approve", json={})
    assert r.status_code == 409 and code in r.text and "SECRET-MARKER" not in r.text
