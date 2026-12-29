"""BF05-7 / VIE01-432: setting the default model and downloading models/datasets need the
model-admin realm role; downloads and training submits have an hourly per-user quota.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_model_admin.py -v

Upstreams (Module 35, AI lifecycle API, Module 16) are httpx MockTransports and Redis is a small in-memory
fake, so nothing external is needed. Goes through the whole app (TestClient(app)).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document":"documents"}')
os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://auth:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://keycloak:8080")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import pytest
from app.api.dependencies import MODEL_ADMIN_ROLE, get_current_user
from app.core.config import get_settings
from app.main import app
from app.routers import aiml_life_cycle, inference, training
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

V = get_settings().api_version
SET_DEFAULT = f"/api/{V}/inference/models/default"
MODEL_DOWNLOAD = f"/api/{V}/aiml/models/download?model_source=huggingface&model_name=google/gemma-3-270m-it"
DATASET_DOWNLOAD = f"/api/{V}/aiml/datasets/download_from_network"
DATASET_BODY = {"dataset_name": "cifar10", "dataset_source": "huggingface"}
TRAINING_SUBMIT = f"/api/{V}/training/submit"
TRAINING_BODY = {
    "dataset_config": {"column_mapping": {"input": "instruction"}, "dataset_name_or_path": "rajpurkar/squad_v2"},
    "training_config": {"experiment_name": "t", "model_name_or_path": "tmp/models/google_gemma-3-270m-it"},
    "task_type": "instruction",
}

client = TestClient(app)


class FakeRedis:
    """Just enough of redis.asyncio.Redis for check_hourly_quota."""

    def __init__(self, broken=False):
        self.data = {}
        self.broken = broken

    def pipeline(self):
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.keys = []

    def incr(self, key):
        self.keys.append(key)
        return self

    def expire(self, key, seconds):
        return self

    async def execute(self):
        if self.redis.broken:
            raise RedisError("down")
        out = []
        for key in self.keys:
            self.redis.data[key] = self.redis.data.get(key, 0) + 1
            out += [self.redis.data[key], True]
        return out


@pytest.fixture
def upstream(monkeypatch):
    """Both upstreams answer 200/204; every request that reaches them is recorded."""
    seen = []
    original = httpx.AsyncClient

    def handle(request):
        seen.append(request)
        # A byte stream, not json=: inference.forward() streams the reply back.
        if request.url.path == "/models/default" and request.method == "POST":
            return httpx.Response(204, stream=httpx.ByteStream(b""))
        if request.url.path == "/submit":
            return httpx.Response(200, json={"job_id": "j-1", "status": "queued"})
        return httpx.Response(200, stream=httpx.ByteStream(b'{"ok": true}'),
                              headers={"content-type": "application/json"})

    def fake_client(*args, **kwargs):
        return original(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(inference.httpx, "AsyncClient", fake_client)
    monkeypatch.setattr(aiml_life_cycle.httpx, "AsyncClient", fake_client)
    monkeypatch.setattr(training.httpx, "AsyncClient", fake_client)
    return seen


@pytest.fixture
def redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(app.state, "redis_client", fake, raising=False)
    return fake


@pytest.fixture
def as_user():
    """Log in as a verified user with the given realm roles (None = no realm_access claim)."""
    def _set(roles, sub="user-42"):
        user = {"sub": sub}
        if roles is not None:
            user["realm_access"] = {"roles": roles}
        app.dependency_overrides[get_current_user] = lambda: user
    yield _set
    app.dependency_overrides.pop(get_current_user, None)


def _set_default():
    return client.post(SET_DEFAULT, json={"task": "text", "model": "gemma-prod"},
                       headers={"Authorization": "Bearer t"})


def _download_model():
    return client.post(MODEL_DOWNLOAD, headers={"Authorization": "Bearer t"})


def _download_dataset():
    return client.post(DATASET_DOWNLOAD, json=DATASET_BODY, headers={"Authorization": "Bearer t"})


# --- role check ---

@pytest.mark.parametrize("roles", [None, [], ["user_basic"], ["guardrail-admin", "moderation-admin"],
                                   ["Model-Admin"], ["model-admin-x"]])
@pytest.mark.parametrize("call", [_set_default, _download_model, _download_dataset])
def test_without_model_admin_is_403_before_upstream(upstream, redis, as_user, roles, call):
    as_user(roles)
    resp = call()
    assert resp.status_code == 403
    assert resp.json()["detail"] == f"Requires the {MODEL_ADMIN_ROLE} role"
    assert upstream == []
    assert redis.data == {}  # a refused caller uses up no quota


def test_model_admin_can_set_default(upstream, redis, as_user):
    as_user(["user_basic", MODEL_ADMIN_ROLE])
    assert _set_default().status_code == 204
    assert upstream[0].url.path == "/models/default"
    assert upstream[0].headers["x-user-id"] == "user-42"


@pytest.mark.parametrize("call, path", [(_download_model, "/models/download"),
                                        (_download_dataset, "/datasets/download_from_network")])
def test_model_admin_can_download(upstream, redis, as_user, call, path):
    as_user([MODEL_ADMIN_ROLE])
    assert call().status_code == 200
    assert upstream[0].url.path == path


@pytest.mark.parametrize("method, path", [
    ("GET", f"/api/{V}/inference/models"),
    ("GET", f"/api/{V}/inference/models/default"),
    ("GET", f"/api/{V}/aiml/models/local"),
    ("GET", f"/api/{V}/aiml/datasets/local"),
])
def test_read_routes_stay_open_to_any_user(upstream, redis, as_user, method, path):
    as_user(["user_basic"])
    assert client.request(method, path, headers={"Authorization": "Bearer t"}).status_code == 200


def test_no_token_is_still_401(upstream):
    assert client.post(SET_DEFAULT, json={"task": "text", "model": "x"}).status_code == 401
    assert client.post(MODEL_DOWNLOAD).status_code == 401
    assert upstream == []


# --- download quota ---

def test_download_quota_is_shared_and_returns_429(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "aiml_downloads_per_user_per_hour", 3)
    as_user([MODEL_ADMIN_ROLE])

    assert [_download_model().status_code, _download_dataset().status_code,
            _download_model().status_code] == [200, 200, 200]
    resp = _download_dataset()  # 4th download this hour, models + datasets counted together
    assert resp.status_code == 429
    body = resp.json()
    assert body["type"] == "urn:raptor:error:quota_exceeded"
    assert (body["scope"], body["limit_per_hour"]) == ("aiml_download", 3)
    assert 1 <= int(resp.headers["Retry-After"]) <= 3600
    assert len(upstream) == 3

    # Per user: another admin still has a full budget.
    as_user([MODEL_ADMIN_ROLE], sub="other-admin")
    assert _download_model().status_code == 200


def test_set_default_has_no_quota(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "aiml_downloads_per_user_per_hour", 1)
    as_user([MODEL_ADMIN_ROLE])
    assert all(_set_default().status_code == 204 for _ in range(3))


def test_quota_zero_is_off(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "aiml_downloads_per_user_per_hour", 0)
    as_user([MODEL_ADMIN_ROLE])
    assert all(_download_model().status_code == 200 for _ in range(5))
    assert redis.data == {}


def test_redis_down_fails_open(monkeypatch, upstream, as_user):
    monkeypatch.setattr(app.state, "redis_client", FakeRedis(broken=True), raising=False)
    monkeypatch.setattr(get_settings(), "aiml_downloads_per_user_per_hour", 1)
    as_user([MODEL_ADMIN_ROLE])
    assert [_download_model().status_code for _ in range(3)] == [200, 200, 200]


# --- training submit quota (open to every user, only the count is limited) ---

def _submit(body=None):
    return client.post(TRAINING_SUBMIT, json=TRAINING_BODY if body is None else body,
                       headers={"Authorization": "Bearer t"})


def test_training_submit_needs_no_admin_role_but_has_a_quota(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "training_submits_per_user_per_hour", 2)
    as_user(["user_basic"])
    assert [_submit().status_code, _submit().status_code] == [200, 200]
    resp = _submit()
    assert resp.status_code == 429
    body = resp.json()
    assert body["type"] == "urn:raptor:error:quota_exceeded"
    assert (body["scope"], body["limit_per_hour"]) == ("training_submit", 2)
    assert 1 <= int(resp.headers["Retry-After"]) <= 3600
    assert len(upstream) == 2
    assert all(r.url.path.endswith("/submit") for r in upstream)

    # Per user: someone else still has a full budget.
    as_user(["user_basic"], sub="other-user")
    assert _submit().status_code == 200


def test_training_and_download_budgets_are_separate(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "training_submits_per_user_per_hour", 1)
    monkeypatch.setattr(get_settings(), "aiml_downloads_per_user_per_hour", 1)
    as_user([MODEL_ADMIN_ROLE])
    assert _download_model().status_code == 200
    assert _submit().status_code == 200
    assert _download_model().status_code == 429
    assert _submit().status_code == 429


def test_invalid_training_body_uses_no_quota(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "training_submits_per_user_per_hour", 1)
    as_user(["user_basic"])
    assert _submit({"task_type": "instruction"}).status_code == 422
    assert redis.data == {}
    assert _submit().status_code == 200


def test_other_training_routes_have_no_quota(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "training_submits_per_user_per_hour", 1)
    as_user(["user_basic"])
    for _ in range(3):
        assert client.get(f"/api/{V}/training/list", headers={"Authorization": "Bearer t"}).status_code == 200
    assert redis.data == {}


def test_training_quota_zero_is_off(monkeypatch, upstream, redis, as_user):
    monkeypatch.setattr(get_settings(), "training_submits_per_user_per_hour", 0)
    as_user(["user_basic"])
    assert all(_submit().status_code == 200 for _ in range(5))
    assert redis.data == {}


def test_training_quota_fails_open_when_redis_is_down(monkeypatch, upstream, as_user):
    monkeypatch.setattr(app.state, "redis_client", FakeRedis(broken=True), raising=False)
    monkeypatch.setattr(get_settings(), "training_submits_per_user_per_hour", 1)
    as_user(["user_basic"])
    assert [_submit().status_code for _ in range(3)] == [200, 200, 200]
