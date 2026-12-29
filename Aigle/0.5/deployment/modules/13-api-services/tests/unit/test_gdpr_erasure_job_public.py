"""
BF05-9: the public GET /gdpr/erasure/jobs/{job_id} -- no login by design, so
the id must be a UUID, nothing Module 33 says is echoed, every error carries
the request id, and each client IP is rate-limited.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_gdpr_erasure_job_public.py -v
"""
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import asyncio
import uuid

import httpx
import pytest
from app.api.dependencies import get_current_user, get_http_client
from app.core.config import get_settings
from app.main import app
from app.routers import gdpr
from fastapi.testclient import TestClient

GDPR = f"/api/{get_settings().api_version}/gdpr"
JOB = "3f2b8c1e-9d4a-4e6b-8f1a-2c3d4e5f6a7b"
LEAK = "asyncpg.exceptions.DataError: invalid input for query argument $1 SECRET-MARKER"
_user: dict = {}


class _FakeClient:
    """Module 33 stand-in. `answer` is an httpx.Response or an exception to raise."""

    def __init__(self):
        self.calls: list = []
        self.answer = None

    async def request(self, method, url, headers=None, timeout=None, params=None, **kwargs):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {})})
        if isinstance(self.answer, Exception):
            raise self.answer
        answer = self.answer or httpx.Response(200, json={"job_id": JOB, "status": "completed"})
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


def _assert_fixed_error(r, status_code, message):
    assert r.status_code == status_code, r.text
    body = r.json()
    assert r.headers["content-type"].startswith("application/problem+json")
    assert body == {"type": "about:blank", "title": body["title"], "status": status_code, "detail": message,
                    "request_id": body["request_id"]}
    assert body["request_id"] and r.headers["x-request-id"] == body["request_id"]
    assert "SECRET-MARKER" not in r.text and "Privacy service error" not in r.text


def test_valid_uuid_is_forwarded_canonically_without_a_login(fake):
    r = client.get(f"{GDPR}/erasure/jobs/{JOB.upper()}")  # no Authorization header at all
    assert r.status_code == 200 and r.json()["status"] == "completed"
    [call] = fake.calls
    assert call["method"] == "GET"
    assert call["url"] == f"{get_settings().privacy_compliance_url}/erasure/jobs/{JOB}"
    assert call["headers"]["X-Internal-Token"] == get_settings().gdpr_internal_token


@pytest.mark.parametrize("raw", ["%2e%2e", "%2E%2E", "not-a-uuid", f"{JOB}x", f"{JOB}%20", "0" * 40])
def test_non_uuid_ids_are_400_and_never_forwarded(fake, raw):
    r = client.get(f"{GDPR}/erasure/jobs/{raw}")
    _assert_fixed_error(r, 400, "Invalid erasure job id")
    assert fake.calls == []


def test_encoded_slash_never_reaches_the_route(fake):
    """%2F decodes to a real separator, so the route (and Module 33) is never reached."""
    assert client.get(f"{GDPR}/erasure/jobs/..%2Fretention%2Fpolicy").status_code == 404
    assert fake.calls == []


def test_raw_dot_dot_segment_cannot_reach_another_module_33_path(fake):
    """httpx (the gateway's own client) would turn /erasure/jobs/.. into /erasure.
    Sent raw (TestClient normalises it client-side), it must stop at the gateway."""
    assert httpx.URL("http://m33/erasure/jobs/..").raw_path == b"/erasure"  # the steering the fix closes
    sent: list = []

    async def _run():
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
            "scheme": "http", "path": f"{GDPR}/erasure/jobs/..", "raw_path": f"{GDPR}/erasure/jobs/..".encode(),
            "query_string": b"", "headers": [(b"host", b"testserver")], "client": ("203.0.113.9", 1234),
            "server": ("testserver", 80), "root_path": "", "state": {},
        }

        messages = [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            if messages:
                return messages.pop(0)
            await asyncio.Event().wait()  # the client stays connected until the response is sent

        async def send(message):
            sent.append(message)

        await app(scope, receive, send)

    asyncio.run(_run())
    assert sent[0]["status"] == 400
    assert fake.calls == []


def test_unknown_job_is_a_fixed_404(fake):
    fake.answer = httpx.Response(404, json={"detail": "Job not found SECRET-MARKER"})
    _assert_fixed_error(client.get(f"{GDPR}/erasure/jobs/{JOB}"), 404, "Erasure job not found")


@pytest.mark.parametrize("answer", [httpx.Response(500, text=LEAK), httpx.Response(401, text=LEAK),
                                    httpx.Response(422, json={"detail": LEAK}), httpx.Response(200, text=LEAK),
                                    httpx.ConnectError(LEAK)])
def test_other_downstream_outcomes_are_a_fixed_502(fake, answer):
    fake.answer = answer
    _assert_fixed_error(client.get(f"{GDPR}/erasure/jobs/{JOB}"), 502, "Privacy service unavailable")


def test_caller_request_id_is_returned(fake):
    fake.answer = httpx.Response(404)
    r = client.get(f"{GDPR}/erasure/jobs/{JOB}", headers={"X-Request-ID": "req-abc-123"})
    assert r.json()["request_id"] == "req-abc-123" and r.headers["x-request-id"] == "req-abc-123"


def test_per_ip_rate_limit(fake, monkeypatch):
    limited = get_settings().model_copy(update={"gdpr_public_job_rate_limit": "3/minute"})
    monkeypatch.setattr(gdpr, "get_settings", lambda: limited)
    codes = [client.get(f"{GDPR}/erasure/jobs/{JOB}").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    over = client.get(f"{GDPR}/erasure/jobs/{JOB}")
    assert over.json()["type"] == "urn:raptor:error:rate_limit_exceeded"
    assert "3 per 1 minute" in over.json()["detail"]            # the limit itself is still said
    assert over.headers["Retry-After"] == "60"                  # the limit's window
    assert len(fake.calls) == 3


def test_rate_limit_is_shared_across_job_ids(fake, monkeypatch):
    """One budget per client IP for the route, not one per URL -- guessing ids gets no fresh allowance,
    and malformed ids count too."""
    limited = get_settings().model_copy(update={"gdpr_public_job_rate_limit": "3/minute"})
    monkeypatch.setattr(gdpr, "get_settings", lambda: limited)
    ids = [str(uuid.uuid4()), str(uuid.uuid4()), "x", str(uuid.uuid4()), "y"]
    codes = [client.get(f"{GDPR}/erasure/jobs/{i}").status_code for i in ids]
    assert codes == [200, 200, 400, 429, 429]


def test_admin_retry_route_also_rejects_non_uuid_ids(fake):
    _user["realm_access"] = {"roles": ["gdpr-admin"]}
    r = client.post(f"{GDPR}/erasure/jobs/%2e%2e/retry", headers={"Authorization": "Bearer x"})
    assert r.status_code == 400 and r.json()["detail"] == "Invalid erasure job id"
    assert fake.calls == []
    job = uuid.UUID(JOB)
    client.post(f"{GDPR}/erasure/jobs/{job}/retry", headers={"Authorization": "Bearer x"})
    assert fake.calls[0]["url"].endswith(f"/erasure/jobs/{JOB}/retry")


def test_openapi_declares_job_id_as_uuid():
    paths = app.openapi()["paths"]
    for path, method in ((f"{GDPR}/erasure/jobs/{{job_id}}", "get"), (f"{GDPR}/erasure/jobs/{{job_id}}/retry", "post")):
        [param] = [p for p in paths[path][method]["parameters"] if p["name"] == "job_id"]
        assert param["schema"]["format"] == "uuid"
