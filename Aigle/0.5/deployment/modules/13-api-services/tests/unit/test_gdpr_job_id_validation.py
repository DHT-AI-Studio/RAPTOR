"""
BF05-9 follow-up: the JWT-gated export and DSAR job routes take UUID ids too,
and GET /gdpr/export no longer starts a job.

Live findings this covers:
  * GET .../gdpr/export/jobs/..         -> curl/Swagger collapse it to GET .../gdpr/export,
                                           which used to start a new export job (200 pending).
  * GET .../gdpr/export/jobs/not-a-uuid -> was 500 "Privacy service error: Internal Server Error".

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_gdpr_job_id_validation.py -v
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
SUB = "jwt-verified-user-42"
JOB = "3f2b8c1e-9d4a-4e6b-8f1a-2c3d4e5f6a7b"
AUTH = {"Authorization": "Bearer x"}
ROUTES = [("export", "Invalid export job id"), ("dsar", "Invalid DSAR job id")]
_user: dict = {}


class _FakeClient:
    def __init__(self):
        self.calls: list = []
        self.body: dict = {"job_id": JOB, "user_id": SUB, "status": "completed"}

    async def request(self, method, url, headers=None, timeout=None, params=None, **kwargs):
        self.calls.append({"method": method, "url": url})
        return httpx.Response(200, json=self.body, request=httpx.Request(method, url))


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


@pytest.mark.parametrize("kind,message", ROUTES)
@pytest.mark.parametrize("raw", ["not-a-uuid", "%2e%2e", "%2E%2E", f"{JOB}x", "1"])
def test_non_uuid_job_id_is_400_and_never_forwarded(fake, kind, message, raw):
    r = client.get(f"{GDPR}/{kind}/jobs/{raw}", headers=AUTH)
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == message
    assert "Privacy service error" not in r.text
    assert fake.calls == []


@pytest.mark.parametrize("kind", ["export", "dsar"])
def test_valid_uuid_is_forwarded_canonically_and_owner_checked(fake, kind):
    r = client.get(f"{GDPR}/{kind}/jobs/{JOB.upper()}", headers=AUTH)
    assert r.status_code == 200
    assert fake.calls[0]["url"] == f"{get_settings().privacy_compliance_url}/{kind}/jobs/{JOB}"
    fake.body = {"job_id": JOB, "user_id": "victim", "status": "completed"}
    assert client.get(f"{GDPR}/{kind}/jobs/{JOB}", headers=AUTH).status_code == 403


def test_get_export_no_longer_starts_a_job(fake):
    """What curl/Swagger actually send for GET .../export/jobs/.. -- it must not create an export."""
    assert httpx.URL(f"http://gw{GDPR}/export/jobs/..").raw_path == f"{GDPR}/export".encode()
    r = client.get(f"{GDPR}/export", headers=AUTH)
    assert r.status_code == 405
    assert fake.calls == []


def test_post_export_still_submits(fake):
    fake.body = {"job_id": JOB, "status": "pending"}
    r = client.post(f"{GDPR}/export", headers=AUTH)
    assert r.status_code == 200 and r.json()["status"] == "pending"
    [call] = fake.calls
    assert call["method"] == "POST" and call["url"].endswith("/export")


def test_unauthenticated_bad_id_is_still_401_first():
    """The router's JWT check runs before the id is looked at."""
    r = TestClient(app).get(f"{GDPR}/export/jobs/not-a-uuid")
    assert r.status_code == 401


def test_openapi_declares_job_ids_as_uuid_and_export_as_post_only():
    paths = app.openapi()["paths"]
    for kind in ("export", "dsar"):
        [param] = [p for p in paths[f"{GDPR}/{kind}/jobs/{{job_id}}"]["get"]["parameters"] if p["name"] == "job_id"]
        assert param["schema"]["format"] == "uuid"
    assert set(paths[f"{GDPR}/export"]) == {"post"}
