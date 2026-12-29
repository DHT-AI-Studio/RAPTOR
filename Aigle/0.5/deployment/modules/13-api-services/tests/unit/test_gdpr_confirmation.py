"""
PRIV-X2: the emailed confirmation link of a user's own erasure or export.
GET shows a page and changes nothing; POST confirms. No login, a fixed
message per error, nothing Module 33 says is echoed, and a user's own
request tells Module 33 the public URL the link must point to.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_gdpr_confirmation.py -v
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
from app.routers import gdpr
from fastapi.testclient import TestClient

GDPR = f"/api/{get_settings().api_version}/gdpr"
TOKEN = "erasure.3f2b8c1e-9d4a-4e6b-8f1a-2c3d4e5f6a7b.1797000000.AbC_d-123.SiGnAtUrE_-xyz"
LEAK = "SECRET-MARKER from module 33"
_user: dict = {}


class _FakeClient:
    def __init__(self):
        self.calls: list = []
        self.answer = None

    async def request(self, method, url, headers=None, timeout=None, **kwargs):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {})})
        if isinstance(self.answer, Exception):
            raise self.answer
        answer = self.answer or httpx.Response(200, json={"job_id": "j-1", "job_type": "erasure",
                                                          "status": "pending", "confirmed_at": "2026-12-16T00:00:00Z"})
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
    _user.update({"sub": "u-1"})
    gdpr.limiter.reset()
    yield fake
    gdpr.limiter.reset()
    for dep, prev in saved.items():
        if prev is None:
            app.dependency_overrides.pop(dep, None)
        else:
            app.dependency_overrides[dep] = prev


client = TestClient(app)


@pytest.mark.parametrize("kind", ["erasure", "export"])
def test_the_page_confirms_nothing_by_itself(fake, kind):
    r = client.get(f"{GDPR}/{kind}/confirm/{TOKEN}")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert '<form method="post">' in r.text and "Confirm" in r.text
    assert r.headers["cache-control"] == "no-store" and r.headers["referrer-policy"] == "no-referrer"
    assert fake.calls == []                                     # a mail scanner opening the link changes nothing


@pytest.mark.parametrize("kind", ["erasure", "export"])
def test_post_confirms_without_a_login(fake, kind):
    r = client.post(f"{GDPR}/{kind}/confirm/{TOKEN}")
    assert r.status_code == 200 and r.json()["status"] == "pending"
    [call] = fake.calls
    assert call["method"] == "POST"
    assert call["url"] == f"{get_settings().privacy_compliance_url}/{kind}/confirm/{TOKEN}"
    assert call["headers"]["X-Internal-Token"] == get_settings().gdpr_internal_token


def test_a_browser_form_gets_a_page_back(fake):
    r = client.post(f"{GDPR}/erasure/confirm/{TOKEN}", headers={"Accept": "text/html"})
    assert r.status_code == 200 and "Your erasure has started" in r.text and "j-1" in r.text


@pytest.mark.parametrize("path", [
    f"dsar/confirm/{TOKEN}",                     # not a confirmable kind
    "erasure/confirm/only.four.parts.here",
    "erasure/confirm/a.b.c.d.e%3Cscript%3E",
    f"erasure/confirm/{TOKEN}.extra",
])
def test_malformed_links_are_404_and_never_forwarded(fake, path):
    r = client.post(f"{GDPR}/{path}")
    assert r.status_code == 404 and fake.calls == []
    page = client.get(f"{GDPR}/{path}")
    assert page.status_code == 404 and "<script>" not in page.text


@pytest.mark.parametrize("code, message", [
    (404, "Unknown confirmation link"),
    (409, "This link was already used, or a newer request replaced it"),
    (410, "This link has expired; submit the request again"),
])
def test_module_33_refusals_get_a_fixed_message(fake, code, message):
    fake.answer = httpx.Response(code, json={"detail": LEAK})
    r = client.post(f"{GDPR}/erasure/confirm/{TOKEN}")
    assert r.status_code == code and r.json()["detail"] == message and LEAK not in r.text
    html_page = client.post(f"{GDPR}/erasure/confirm/{TOKEN}", headers={"Accept": "text/html"})
    assert html_page.status_code == code and message.split(",")[0] in html_page.text and LEAK not in html_page.text


@pytest.mark.parametrize("answer", [httpx.ConnectError("down"), httpx.Response(500, text=LEAK),
                                    httpx.Response(200, text="not json")])
def test_an_unavailable_privacy_service_is_a_fixed_502(fake, answer):
    fake.answer = answer
    r = client.post(f"{GDPR}/erasure/confirm/{TOKEN}")
    assert r.status_code == 502 and LEAK not in r.text


def test_confirmations_are_rate_limited_per_client(fake, monkeypatch):
    monkeypatch.setattr(get_settings(), "gdpr_public_job_rate_limit", "2/minute")
    codes = [client.post(f"{GDPR}/erasure/confirm/{TOKEN}").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


@pytest.mark.parametrize("kind", ["erasure", "export"])
def test_a_users_own_request_sends_the_public_url_for_the_link(fake, monkeypatch, kind):
    monkeypatch.setattr(get_settings(), "public_url", "https://raptor.example.com:8013")
    fake.answer = httpx.Response(200, json={"job_id": "j-1", "status": "pending_confirmation"})
    client.post(f"{GDPR}/{kind}", headers={"Authorization": "Bearer x"})
    assert fake.calls[0]["headers"]["X-Public-Base-URL"] == "https://raptor.example.com:8013"


def test_an_admins_request_for_someone_else_sends_no_link_url(fake):
    _user.update({"realm_access": {"roles": ["gdpr-admin"]}})
    fake.answer = httpx.Response(200, json={"job_id": "j-1", "status": "pending"})
    client.post(f"{GDPR}/erasure/u-2", headers={"Authorization": "Bearer x"})
    assert "X-Public-Base-URL" not in fake.calls[0]["headers"]
    assert fake.calls[0]["headers"]["X-Requested-By"] == "u-1"
