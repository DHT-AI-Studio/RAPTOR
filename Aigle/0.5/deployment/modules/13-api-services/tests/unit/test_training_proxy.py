"""
training.py's job-management proxy ("Training Proxy" tag).

Every route defaults to the caller's own JWT sub as branch_id. The optional
target_branch_id query param lets a training-admin act on someone else's
branch instead -- e.g. clearing a stuck job for an unreachable teammate.
Without that role, supplying target_branch_id is a 403 that never reaches
module 16.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_training_proxy.py -v
"""
import os
import sys
from typing import ClassVar

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from unittest.mock import patch

import pytest
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from fastapi.testclient import TestClient

TRAINING = f"/api/{get_settings().api_version}/training"
OWN_SUB = "jwt-verified-user-42"
OTHER_BRANCH = "teammate-branch-7"
_user: dict = {}


class _FakeResponse:
    def __init__(self, status_code=200, json_body=None):
        self.status_code = status_code
        self._json = json_body if json_body is not None else {}
        self.content = b"{}" if json_body is not None else b""

    def json(self):
        return self._json


class _FakeAsyncClient:
    """training.py's forward_request() constructs httpx.AsyncClient() inline, same
    as guardrail.py -- patch the class rather than use a dependency override."""
    calls: ClassVar[list] = []
    response = _FakeResponse()

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def request(self, method, url, headers=None, params=None, content=None, **kw):
        _FakeAsyncClient.calls.append({
            "method": method, "url": url, "params": params,
            "headers": {k.lower(): v for k, v in (headers or {}).items()},
        })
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
    _user.update({"sub": OWN_SUB, "realm_access": {"roles": ["user_standard"]}})
    with patch("app.routers.training.httpx.AsyncClient", _FakeAsyncClient):
        yield _FakeAsyncClient
    if saved is None:
        app.dependency_overrides.pop(get_current_user, None)
    else:
        app.dependency_overrides[get_current_user] = saved


client = TestClient(app)
AUTH = {"Authorization": "Bearer x"}

OVERRIDABLE_ROUTES = [
    ("GET", "/status/job-1", {}),
    ("GET", "/list", {}),
    ("POST", "/cancel/job-1", {}),
    ("DELETE", "/delete/job-1", {}),
]


@pytest.mark.parametrize(("method", "path", "kwargs"), OVERRIDABLE_ROUTES)
def test_defaults_to_the_callers_own_branch_id(fake, method, path, kwargs):
    r = client.request(method, f"{TRAINING}{path}", headers=AUTH, **kwargs)
    assert r.status_code < 400
    assert fake.calls[0]["headers"]["x-branch-id"] == OWN_SUB


@pytest.mark.parametrize(("method", "path", "kwargs"), OVERRIDABLE_ROUTES)
def test_target_branch_id_without_training_admin_is_403_and_never_forwards(fake, method, path, kwargs):
    r = client.request(method, f"{TRAINING}{path}", headers=AUTH,
                        params={"target_branch_id": OTHER_BRANCH}, **kwargs)
    assert r.status_code == 403
    assert "training-admin" in r.json()["detail"]
    assert fake.calls == []


@pytest.mark.parametrize(("method", "path", "kwargs"), OVERRIDABLE_ROUTES)
def test_target_branch_id_with_training_admin_is_forwarded(fake, method, path, kwargs):
    _user["realm_access"] = {"roles": ["user_standard", "training-admin"]}
    r = client.request(method, f"{TRAINING}{path}", headers=AUTH,
                        params={"target_branch_id": OTHER_BRANCH}, **kwargs)
    assert r.status_code < 400
    assert fake.calls[0]["headers"]["x-branch-id"] == OTHER_BRANCH


def test_target_branch_id_is_not_leaked_to_module_16(fake):
    _user["realm_access"] = {"roles": ["training-admin"]}
    r = client.request("GET", f"{TRAINING}/list", headers=AUTH,
                        params={"target_branch_id": OTHER_BRANCH, "status": "running"})
    assert r.status_code < 400
    assert "target_branch_id" not in fake.calls[0]["params"]
    assert fake.calls[0]["params"]["status"] == "running"


def test_submit_has_no_admin_override_and_always_uses_the_callers_own_sub(fake):
    """Submitting a job *as* someone else isn't the use case this exists for
    (clearing/inspecting an existing stuck job) -- target_branch_id is simply
    not a parameter /submit declares, so it's a stray query param FastAPI
    ignores, never reaching _resolve_branch_id at all."""
    _user["realm_access"] = {"roles": ["training-admin"]}
    body = {
        "dataset_config": {"column_mapping": {"messages": "messages"}, "dataset_name_or_path": "d"},
        "training_config": {"experiment_name": "e", "model_name_or_path": "m"},
        "task_type": "instruction",
    }
    r = client.post(f"{TRAINING}/submit", headers=AUTH,
                     params={"target_branch_id": OTHER_BRANCH}, json=body)
    assert r.status_code < 400
    assert fake.calls[0]["headers"]["x-branch-id"] == OWN_SUB
    assert "target_branch_id" not in fake.calls[0]["params"]
