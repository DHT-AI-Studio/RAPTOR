"""BF05-23 / VIE01-448: the per-user limiter is a real sliding window with an exact
Retry-After, GPU-backed routes get their own (smaller) budget, and what happens on a
Redis outage is an explicit per-budget choice (general: fail open; GPU: fail closed).

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_rate_limiter.py -v
"""
import asyncio
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.api import dependencies
from app.core import rate_limiter
from app.core.config import get_settings
from app.core.rate_limiter import (
    RATE_LIMIT_REDIS_ERRORS,
    check_rate_limit,
    is_gpu_route,
)
from fastapi import HTTPException
from redis.exceptions import ConnectionError as RedisConnectionError
from starlette.requests import Request

V = get_settings().api_version


class _Pipeline:
    def __init__(self, redis):
        self._redis = redis
        self._calls = []

    def __getattr__(self, name):
        def _queue(*args, **kwargs):
            self._calls.append((name, args, kwargs))
            return self
        return _queue

    async def execute(self):
        if self._redis.broken:
            raise RedisConnectionError("Redis is down")
        return [getattr(self._redis, "_" + name)(*a, **kw) for name, a, kw in self._calls]


class _FakeRedis:
    """Sorted sets only -- the commands check_rate_limit pipelines."""

    def __init__(self):
        self.zsets: dict[str, dict[str, float]] = {}
        self.ttl_ms: dict[str, int] = {}
        self.broken = False

    def pipeline(self, transaction=True):
        return _Pipeline(self)

    def _zremrangebyscore(self, key, lo, hi):
        z = self.zsets.get(key, {})
        gone = [m for m, s in z.items() if float(lo) <= s <= float(hi)]
        for m in gone:
            del z[m]
        return len(gone)

    def _zadd(self, key, mapping):
        self.zsets.setdefault(key, {}).update({m: float(s) for m, s in mapping.items()})
        return len(mapping)

    def _zcard(self, key):
        return len(self.zsets.get(key, {}))

    def _pexpire(self, key, ms):
        self.ttl_ms[key] = ms
        return True

    def _zrem(self, key, *members):
        z = self.zsets.get(key, {})
        return sum(1 for m in members if z.pop(m, None) is not None)

    def _zrange(self, key, start, stop, withscores=False):
        ordered = sorted(self.zsets.get(key, {}).items(), key=lambda kv: (kv[1], kv[0]))
        return ordered[start:stop + 1] if withscores else [m for m, _ in ordered[start:stop + 1]]


class _Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = _Clock(1_000_000.0)
    monkeypatch.setattr(rate_limiter.time, "time", c)
    return c


def _hit(redis, limit, **kw):
    return asyncio.run(check_rate_limit(redis, "user-1", limit, **kw))


def _status(redis, limit, **kw):
    try:
        _hit(redis, limit, **kw)
        return 200, None
    except HTTPException as exc:
        return exc.status_code, exc


# ── Sliding window ──────────────────────────────────────────────────────────

def test_allows_up_to_the_limit_then_429(clock):
    r = _FakeRedis()
    for _ in range(3):
        assert _status(r, 3)[0] == 200
    code, exc = _status(r, 3)
    assert code == 429
    assert exc.detail["error"] == "rate_limit_exceeded"
    assert exc.detail["limit_per_minute"] == 3


def test_no_double_burst_across_a_minute_boundary(clock):
    """The old fixed bucket allowed `limit` at 0:59 and another `limit` at 1:00."""
    r = _FakeRedis()
    clock.t = 1_000_059.0  # late in a minute
    for _ in range(3):
        assert _status(r, 3)[0] == 200
    clock.t = 1_000_061.0  # a new calendar minute, but only 2 s later
    assert _status(r, 3)[0] == 429


def test_retry_after_is_the_time_until_the_oldest_request_leaves_the_window(clock):
    r = _FakeRedis()
    _hit(r, 2)                # t = 0
    clock.t += 20
    _hit(r, 2)                # t = 20
    clock.t += 5              # t = 25: the t=0 request leaves at t=60
    code, exc = _status(r, 2)
    assert code == 429
    assert exc.headers["Retry-After"] == "35"


def test_a_request_is_allowed_again_once_retry_after_has_passed(clock):
    r = _FakeRedis()
    _hit(r, 1)
    clock.t += 10
    _, exc = _status(r, 1)
    assert exc.headers["Retry-After"] == "50"
    clock.t += 50.001
    assert _status(r, 1)[0] == 200


def test_rejected_requests_are_not_counted(clock):
    r = _FakeRedis()
    _hit(r, 2)
    _hit(r, 2)
    for _ in range(5):
        assert _status(r, 2)[0] == 429
    assert len(r.zsets["ratelimit:sw:api:user-1"]) == 2


def test_retry_after_is_at_least_one_second(clock):
    r = _FakeRedis()
    _hit(r, 1)
    clock.t += 59.9
    _, exc = _status(r, 1)
    assert exc.headers["Retry-After"] == "1"


def test_scopes_are_separate_budgets(clock):
    r = _FakeRedis()
    _hit(r, 1, scope="api")
    assert _status(r, 1, scope="gpu")[0] == 200
    assert _status(r, 1, scope="api")[0] == 429


def test_the_key_expires_shortly_after_the_window(clock):
    r = _FakeRedis()
    _hit(r, 5)
    assert r.ttl_ms["ratelimit:sw:api:user-1"] == 61_000


def test_a_limit_of_zero_is_off(clock):
    r = _FakeRedis()
    r.broken = True  # not even touched
    for _ in range(3):
        assert _status(r, 0, fail_closed=True)[0] == 200


# ── Redis outage: explicit per-budget policy ─────────────────────────────────

def _errors(scope, outcome):
    return RATE_LIMIT_REDIS_ERRORS.labels(scope=scope, outcome=outcome)._value.get()


def test_fail_open_allows_and_counts_the_outage(clock):
    r = _FakeRedis()
    r.broken = True
    before = _errors("api", "allowed")
    assert _status(r, 1, scope="api", fail_closed=False)[0] == 200
    assert _errors("api", "allowed") == before + 1


def test_fail_closed_refuses_with_503_and_counts_the_outage(clock):
    r = _FakeRedis()
    r.broken = True
    before = _errors("gpu", "refused")
    code, exc = _status(r, 1, scope="gpu", fail_closed=True)
    assert code == 503
    assert exc.detail == {"error": "rate_limiter_unavailable", "scope": "gpu"}
    assert exc.headers["Retry-After"] == "5"
    assert _errors("gpu", "refused") == before + 1


def test_default_policy_is_open_for_general_and_closed_for_gpu():
    s = get_settings()
    assert s.rate_limit_on_redis_failure == "open"
    assert s.rate_limit_gpu_on_redis_failure == "closed"
    assert s.rate_limit_per_user_per_minute == 300
    assert s.rate_limit_gpu_per_user_per_minute == 30


# ── GPU route matching ──────────────────────────────────────────────────────

_GPU = get_settings().rate_limit_gpu_routes


@pytest.mark.parametrize("method,path", [
    ("POST", f"/api/{V}/inference/text/translate"),
    ("POST", f"/api/{V}/inference/stt"),
    ("POST", f"/api/{V}/chat/completions"),
    ("POST", f"/api/{V}/chat/chat"),
    ("POST", f"/api/{V}/a2a/query"),
    ("POST", f"/api/{V}/a2a/agents/orchestrator/message"),
    ("POST", f"/api/{V}/search/hybrid"),
    ("POST", f"/api/{V}/search/video_search"),
    ("POST", f"/api/{V}/docagent/qa"),
    ("POST", f"/api/{V}/training/submit"),
    ("POST", f"/api/{V}/processing/process-file"),
    ("POST", f"/api/{V}/temporal/ingest"),
    ("POST", f"/api/{V}/temporal/reason/v1/recompute"),
    ("POST", f"/api/{V}/memory/compact/evaluate"),
])
def test_gpu_routes_match(method, path):
    assert is_gpu_route(method, path, V, _GPU)


@pytest.mark.parametrize("method,path", [
    ("GET", f"/api/{V}/inference/models"),
    ("GET", f"/api/{V}/processing/cache/all"),
    ("GET", f"/api/{V}/chat/history"),
    ("POST", f"/api/{V}/a2a/agents/register"),
    ("GET", f"/api/{V}/training/jobs"),
    ("POST", f"/api/{V}/asset/upload"),
])
def test_other_routes_do_not_match(method, path):
    assert not is_gpu_route(method, path, V, _GPU)


# ── get_current_user applies the GPU budget only on GPU routes ─────────────────

class _App:
    class state:
        redis_client = None


def _request(method, path, redis):
    _App.state.redis_client = redis
    return Request({"type": "http", "method": method, "path": path, "headers": [], "app": _App,
                    "query_string": b""})


@pytest.fixture
def auth_ok(monkeypatch):
    async def _verify(request, settings):
        return {"sub": "user-1"}

    async def _uma(token, path):
        return None

    monkeypatch.setattr(dependencies, "verify_jwt", _verify)
    monkeypatch.setattr(dependencies, "check_uma_permission", _uma)


def _call(method, path, redis, settings):
    return asyncio.run(dependencies.get_current_user(_request(method, path, redis), "tok", settings))


def test_a_gpu_route_counts_against_both_budgets(clock, auth_ok):
    r = _FakeRedis()
    settings = get_settings().model_copy(update={"rate_limit_gpu_per_user_per_minute": 2})
    path = f"/api/{V}/chat/completions"
    _call("POST", path, r, settings)
    _call("POST", path, r, settings)
    with pytest.raises(HTTPException) as exc:
        _call("POST", path, r, settings)
    assert exc.value.status_code == 429
    assert exc.value.detail["scope"] == "gpu"
    assert len(r.zsets["ratelimit:sw:api:user-1"]) == 3


def test_a_normal_route_never_touches_the_gpu_budget(clock, auth_ok):
    r = _FakeRedis()
    settings = get_settings().model_copy(update={"rate_limit_gpu_per_user_per_minute": 1})
    for _ in range(5):
        _call("GET", f"/api/{V}/processing/cache/all", r, settings)
    assert "ratelimit:sw:gpu:user-1" not in r.zsets


def test_redis_down_normal_route_passes_gpu_route_503(clock, auth_ok):
    r = _FakeRedis()
    r.broken = True
    settings = get_settings()
    assert _call("GET", f"/api/{V}/processing/cache/all", r, settings)["sub"] == "user-1"
    with pytest.raises(HTTPException) as exc:
        _call("POST", f"/api/{V}/inference/text/summarize", r, settings)
    assert exc.value.status_code == 503
