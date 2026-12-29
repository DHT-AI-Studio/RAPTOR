"""
BF05-24 / VIE01-449: liveness and readiness are separate, and GET / says what it does.

Before: /health always returned ok (a Kafka start failure was only a log line, Redis and Keycloak were
never looked at) and GET / was documented as a liveness probe but answered 307 -> /docs.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_health_probes.py -v
"""
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import asyncio

import httpx
import pytest
from aiokafka.errors import KafkaError
from app.core import health
from app.core.config import get_settings
from app.main import app
from fastapi.testclient import TestClient

V = get_settings().api_version
client = TestClient(app, follow_redirects=False)  # no `with`: lifespan (Kafka, Redis, ...) does not start

LIVE_PATHS = ["/health/live", f"/api/{V}/health/live"]
READY_PATHS = ["/health/ready", f"/api/{V}/health/ready"]
OLD_PATHS = ["/health", f"/api/{V}/health"]


class _Redis:
    def __init__(self, error=None):
        self.error = error

    async def ping(self):
        if self.error:
            raise self.error
        return True


class _KafkaClient:
    def __init__(self, error=None, delay=0.0):
        self.error, self.delay = error, delay

    async def fetch_all_metadata(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return object()


class _Producer:
    def __init__(self, **kw):
        self.client = _KafkaClient(**kw)


class _Http:
    """Stands in for app.state.http_client: Keycloak's discovery document."""

    def __init__(self, status=200, error=None):
        self.status, self.error, self.urls = status, error, []

    async def get(self, url, **kwargs):
        self.urls.append(url)
        if self.error:
            raise self.error
        return httpx.Response(self.status, request=httpx.Request("GET", url))


@pytest.fixture
def deps():
    """Healthy Keycloak, Redis and Kafka on app.state; each test breaks what it needs to."""
    state = app.state
    saved = {k: getattr(state, k, None) for k in ("redis_client", "http_client", "kafka_producer", "kafka_started")}
    state.redis_client, state.http_client = _Redis(), _Http()
    state.kafka_producer, state.kafka_started = _Producer(), True
    health.clear_cache()
    yield state
    for k, v in saved.items():
        setattr(state, k, v)
    health.clear_cache()


# --- liveness ------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", LIVE_PATHS + OLD_PATHS)
def test_liveness_is_ok_even_when_every_dependency_is_down(path, deps):
    boom = RuntimeError("down")
    deps.redis_client, deps.http_client = _Redis(boom), _Http(error=boom)
    deps.kafka_producer, deps.kafka_started = _Producer(error=boom), False
    r = client.get(path)
    assert r.status_code == 200
    assert r.json()["version"] == V


@pytest.mark.parametrize("path", LIVE_PATHS + OLD_PATHS)
def test_liveness_does_no_io(path, deps):
    deps.redis_client = _Redis(AssertionError("liveness must not touch Redis"))
    deps.http_client = _Http(error=AssertionError("liveness must not touch Keycloak"))
    deps.kafka_producer = _Producer(error=AssertionError("liveness must not touch Kafka"))
    assert client.get(path).status_code == 200


@pytest.mark.parametrize("path", OLD_PATHS)
def test_old_health_paths_keep_their_body(path, monkeypatch):
    for k in ("RAPTOR_GIT_SHA", "RAPTOR_GIT_DESCRIBE", "RAPTOR_BUILD_TIME"):
        monkeypatch.delenv(k, raising=False)
    assert client.get(path).json() == {"version": V, "status": "ok", "git_sha": "unknown",
                                       "git_describe": "unknown", "build_time": "unknown"}


@pytest.mark.parametrize("path", OLD_PATHS)
def test_health_reports_the_build(path, monkeypatch):
    monkeypatch.setenv("RAPTOR_GIT_SHA", "4362fb01" + "0" * 32)
    monkeypatch.setenv("RAPTOR_GIT_DESCRIBE", "v0.5.1")
    monkeypatch.setenv("RAPTOR_BUILD_TIME", "2026-12-27T08:00:00Z")
    body = client.get(path).json()
    assert (body["git_sha"], body["git_describe"], body["build_time"]) == (
        "4362fb01" + "0" * 32, "v0.5.1", "2026-12-27T08:00:00Z")


@pytest.mark.parametrize("path", LIVE_PATHS)
def test_live_body(path):
    assert client.get(path).json() == {"version": V, "status": "alive"}


# --- readiness -----------------------------------------------------------------------------------

@pytest.mark.parametrize("path", READY_PATHS)
def test_ready_when_all_three_answer(path, deps):
    r = client.get(path)
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"keycloak": "ok", "redis": "ok", "kafka": "ok"}}
    assert deps.http_client.urls == [
        (
            f"{get_settings().keycloak_url.rstrip('/')}/realms/{get_settings().keycloak_realm}"
            "/.well-known/openid-configuration"
        )
    ]


def _break(deps, name):
    if name == "redis":
        deps.redis_client = _Redis(ConnectionError("redis password=hunter2 at 10.0.0.5"))
    elif name == "keycloak":
        deps.http_client = _Http(error=httpx.ConnectError("keycloak at 10.0.0.6 refused"))
    elif name == "kafka":
        deps.kafka_producer = _Producer(error=KafkaError("brokers 10.0.0.7 unreachable"))


@pytest.mark.parametrize("path", READY_PATHS)
@pytest.mark.parametrize("name", ["keycloak", "redis", "kafka"])
def test_not_ready_names_only_the_failing_dependency(path, name, deps):
    _break(deps, name)
    r = client.get(path)
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"] == {n: ("down" if n == name else "ok") for n in ("keycloak", "redis", "kafka")}


def test_not_ready_when_kafka_producer_never_started(deps):
    # The brokers answer now, but lifespan() saw start() fail: every upload would still fail.
    deps.kafka_started = False
    r = client.get("/health/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["kafka"] == "down"


def test_not_ready_when_lifespan_never_ran():
    # No app.state at all (nothing started): not ready, never a 500.
    for key in ("redis_client", "http_client", "kafka_producer", "kafka_started"):
        if hasattr(app.state, key):
            delattr(app.state, key)
    health.clear_cache()
    r = client.get("/health/ready")
    assert r.status_code == 503
    assert set(r.json()["checks"].values()) == {"down"}


def test_keycloak_non_2xx_is_down(deps):
    deps.http_client = _Http(status=503)
    r = client.get("/health/ready")
    assert r.status_code == 503 and r.json()["checks"]["keycloak"] == "down"


def test_response_never_leaks_why(deps):
    for name in ("keycloak", "redis", "kafka"):
        _break(deps, name)
    r = client.get("/health/ready")
    assert r.status_code == 503
    for secret in ("hunter2", "10.0.0.", "refused", "unreachable", "password"):
        assert secret not in r.text


def test_slow_dependency_is_down_within_the_timeout(deps, monkeypatch):
    monkeypatch.setattr(health, "CHECK_TIMEOUT_S", 0.05)
    deps.kafka_producer = _Producer(delay=5)
    r = client.get("/health/ready")
    assert r.status_code == 503 and r.json()["checks"]["kafka"] == "down"


def test_result_is_cached_briefly(deps):
    assert client.get("/health/ready").status_code == 200
    deps.redis_client = _Redis(ConnectionError("now down"))
    assert client.get("/health/ready").status_code == 200  # cached
    health.clear_cache()
    assert client.get("/health/ready").status_code == 503


# --- root route ----------------------------------------------------------------------------------

def test_root_redirects_to_docs():
    r = client.get("/")
    assert r.status_code == 307
    assert r.headers["location"] == "/docs"


def test_root_openapi_entry_matches_its_behaviour():
    op = app.openapi()["paths"]["/"]["get"]
    assert "307" in op["responses"] and "200" not in op["responses"]
    # The 307 response's own description is where a stale "this is a liveness probe" label would
    # actually show up; strip the one legitimate "see /health/live for liveness" cross-reference
    # before asserting the word isn't used to describe this route itself.
    text = (op.get("summary", "") + op.get("description", "") + op["responses"]["307"]["description"]).lower()
    assert "liveness" not in text.replace("use /health/live for liveness", "")
    assert "Location" in op["responses"]["307"]["headers"]


# --- OpenAPI -------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", READY_PATHS)
def test_ready_openapi_declares_200_and_503(path):
    responses = app.openapi()["paths"][path]["get"]["responses"]
    assert {"200", "503"} <= set(responses)


@pytest.mark.parametrize("path", LIVE_PATHS + READY_PATHS + OLD_PATHS)
def test_health_paths_are_in_openapi_and_unauthenticated(path):
    assert path in app.openapi()["paths"]
    assert "security" not in app.openapi()["paths"][path]["get"]
