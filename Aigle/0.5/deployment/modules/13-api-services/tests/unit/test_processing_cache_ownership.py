"""
VIE01-429: GET /processing/cache/{m_type}/{key} must enforce ownership the
same way GET /processing/cache/all already does -- a record's branch_id has
to match the caller's sub, or it's 404, not leaked to whoever guesses
another user's correlation id.

Follows test_register_processing.py's convention: dependency_overrides
bypasses real JWT, app.state.redis_client is a fake Redis client.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_processing_cache_ownership.py -v
"""
import json
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.main import app
from fastapi.testclient import TestClient

OWNER = "owner-user-1"
OTHER = "other-user-2"

V = get_settings().api_version
client = TestClient(app)


class _FakeRedis:
    """Mirrors the real orchestrators' own behavior: every job key's value
    implies membership in its owner's user_jobs_z:{branch_id} sorted set,
    scored by write order (the real redis_manager.py ZADDs this alongside the
    SETEX -- see video_orchestrator_service/redis_manager.py's _index_for_owner).
    `legacy_sets` holds pre-BF05-23 user_jobs:{branch_id} SETs."""

    def __init__(self, values: dict[str, str | bytes]):
        self._values: dict[str, str] = {}
        self._zsets: dict[str, dict[str, float]] = {}
        self.legacy_sets: dict[str, set[str]] = {}
        self.set_values(values)

    def set_values(self, values: dict[str, str | bytes]):
        self._values = dict(values)
        self._zsets = {}
        for score, (key, raw) in enumerate(self._values.items()):
            try:
                branch_id = json.loads(raw).get("branch_id")
            except (json.JSONDecodeError, AttributeError):
                continue
            if branch_id:
                self._zsets.setdefault(f"user_jobs_z:{branch_id}", {})[key] = float(score)

    async def get(self, key):
        return self._values.get(key)

    async def keys(self, pattern):
        raise AssertionError("must not call KEYS")

    async def scan(self, *a, **kw):
        raise AssertionError("must not call SCAN on the request path")

    async def smembers(self, key):
        return set(self.legacy_sets.get(key, set()))

    async def delete(self, *keys):
        for k in keys:
            self.legacy_sets.pop(k, None)

    async def zadd(self, key, mapping, nx=False):
        z = self._zsets.setdefault(key, {})
        for member, score in mapping.items():
            if nx and member in z:
                continue
            z[member] = float(score)

    async def zrevrange(self, key, start, stop):
        ordered = sorted(self._zsets.get(key, {}).items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
        return [m for m, _ in ordered[start:stop + 1]]

    async def zrem(self, key, *members):
        z = self._zsets.get(key, {})
        for m in members:
            z.pop(m, None)

    async def mget(self, *keys):
        return [self._values.get(k) for k in keys]


@pytest.fixture
def current_user():
    user = {"sub": OWNER}

    async def _override():
        return user

    app.dependency_overrides[get_current_user] = _override
    yield user
    app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture
def redis(monkeypatch):
    fake = _FakeRedis({})

    monkeypatch.setattr(app.state, "redis_client", fake, raising=False)
    return fake, fake.set_values


def _single(m_type, key, headers=None):
    return client.get(f"/api/{V}/processing/cache/{m_type}/{key}", headers=headers or {"Authorization": "Bearer x"})


@pytest.mark.parametrize("m_type", ["document", "video", "image", "audio"])
def test_owner_can_read_their_own_record(current_user, redis, m_type):
    _, set_values = redis
    set_values({f"{m_type}_orchestrator:job-1": json.dumps({"step": "complete", "branch_id": OWNER})})

    resp = _single(m_type, "job-1")

    assert resp.status_code == 200
    assert resp.json()["value"]["branch_id"] == OWNER


@pytest.mark.parametrize("m_type", ["document", "video", "image", "audio"])
def test_another_users_record_is_404_not_leaked(current_user, redis, m_type):
    _, set_values = redis
    set_values({f"{m_type}_orchestrator:job-1": json.dumps({"step": "complete", "branch_id": OTHER})})

    resp = _single(m_type, "job-1")

    assert resp.status_code == 404


def test_record_without_a_verifiable_owner_is_404(current_user, redis):
    _, set_values = redis
    set_values({"document_orchestrator:job-1": json.dumps({"step": "queued"})})  # no branch_id at all

    resp = _single("document", "job-1")

    assert resp.status_code == 404


def test_non_json_value_is_404(current_user, redis):
    _, set_values = redis
    set_values({"document_orchestrator:job-1": "not-json"})

    resp = _single("document", "job-1")

    assert resp.status_code == 404


def test_missing_key_is_still_404(current_user, redis):
    resp = _single("document", "nonexistent")
    assert resp.status_code == 404


# ── GET /cache/all already filtered by branch_id before this ticket; keep it
#    covered alongside the single lookup per the ticket's own AC. ──────────

def _all(headers=None):
    return client.get(f"/api/{V}/processing/cache/all", headers=headers or {"Authorization": "Bearer x"})


@pytest.mark.parametrize("m_type", ["document", "video", "image", "audio"])
def test_list_only_returns_the_callers_own_records(current_user, redis, m_type):
    _, set_values = redis
    set_values({
        f"{m_type}_orchestrator:mine": json.dumps({"step": "complete", "branch_id": OWNER}),
        f"{m_type}_orchestrator:theirs": json.dumps({"step": "complete", "branch_id": OTHER}),
    })

    resp = _all()

    assert resp.status_code == 200
    body = resp.json()["data"]
    assert f"{m_type}_orchestrator:mine" in body
    assert f"{m_type}_orchestrator:theirs" not in body


def test_list_uses_the_callers_own_index_not_a_full_scan(current_user, redis):
    """VIE01: /cache/all must not fall back to KEYS or SCAN -- a key with no entry in
    the caller's own job index is invisible even if it exists and even if
    its branch_id happens to match (the index, not a scan, drives the lookup)."""
    fake, set_values = redis
    set_values({"document_orchestrator:mine": json.dumps({"step": "complete", "branch_id": OWNER})})
    # Simulate a key that exists with a matching branch_id but was never
    # indexed (e.g. written before this feature existed).
    fake._values["document_orchestrator:unindexed"] = json.dumps({"step": "complete", "branch_id": OWNER})

    resp = _all()

    assert resp.status_code == 200
    body = resp.json()["data"]
    assert "document_orchestrator:mine" in body
    assert "document_orchestrator:unindexed" not in body


def test_list_prunes_a_stale_index_entry_whose_job_key_expired(current_user, redis):
    fake, set_values = redis
    set_values({"document_orchestrator:mine": json.dumps({"step": "complete", "branch_id": OWNER})})
    # The job's own key expired (TTL), but the index entry is still there.
    fake._zsets[f"user_jobs_z:{OWNER}"]["document_orchestrator:expired"] = 99.0

    resp = _all()

    assert resp.status_code == 200
    assert "document_orchestrator:expired" not in resp.json()["data"]
    assert "document_orchestrator:expired" not in fake._zsets[f"user_jobs_z:{OWNER}"]


# ── BF05-23 / VIE01-448: bounded pagination over the sorted-set index ──────

def _jobs(n, owner=OWNER):
    return {f"document_orchestrator:job-{i:02d}": json.dumps({"step": "complete", "branch_id": owner}) for i in range(n)}


def test_list_is_newest_first_and_bounded_by_limit(current_user, redis):
    _, set_values = redis
    set_values(_jobs(5))

    resp = client.get(f"/api/{V}/processing/cache/all?limit=2", headers={"Authorization": "Bearer x"})

    assert resp.status_code == 200
    body = resp.json()
    assert list(body["data"]) == ["document_orchestrator:job-04", "document_orchestrator:job-03"]
    assert body["count"] == 2
    assert body["limit"] == 2
    assert body["next_cursor"] is not None


def test_paging_with_next_cursor_returns_every_job_once(current_user, redis):
    _, set_values = redis
    set_values(_jobs(7))

    seen, cursor = [], None
    for _ in range(10):
        url = f"/api/{V}/processing/cache/all?limit=3" + (f"&cursor={cursor}" if cursor else "")
        body = client.get(url, headers={"Authorization": "Bearer x"}).json()
        seen.extend(body["data"])
        cursor = body["next_cursor"]
        if cursor is None:
            break

    assert seen == [f"document_orchestrator:job-{i:02d}" for i in range(6, -1, -1)]


def test_a_stale_entry_pruned_mid_page_does_not_skip_the_next_job(current_user, redis):
    fake, set_values = redis
    set_values(_jobs(4))
    del fake._values["document_orchestrator:job-02"]  # expired, still indexed

    first = client.get(f"/api/{V}/processing/cache/all?limit=2", headers={"Authorization": "Bearer x"}).json()
    second = client.get(f"/api/{V}/processing/cache/all?limit=2&cursor={first['next_cursor']}",
                        headers={"Authorization": "Bearer x"}).json()

    assert list(first["data"]) == ["document_orchestrator:job-03"]
    assert list(second["data"]) == ["document_orchestrator:job-01", "document_orchestrator:job-00"]
    assert second["next_cursor"] is None


def test_default_limit_is_100(current_user, redis):
    _, set_values = redis
    set_values(_jobs(101))

    body = _all().json()

    assert body["count"] == 100
    assert body["next_cursor"] is not None


@pytest.mark.parametrize("query", ["limit=0", "limit=501", "cursor=abc", "cursor=-1"])
def test_bad_limit_or_cursor_is_rejected(current_user, redis, query):
    resp = client.get(f"/api/{V}/processing/cache/all?{query}", headers={"Authorization": "Bearer x"})

    assert resp.status_code in (400, 422)


def test_a_legacy_user_jobs_set_is_folded_into_the_index_once(current_user, redis):
    fake, set_values = redis
    set_values({})
    fake._values["document_orchestrator:old"] = json.dumps({"step": "complete", "branch_id": OWNER})
    fake.legacy_sets[f"user_jobs:{OWNER}"] = {"document_orchestrator:old"}

    body = _all().json()

    assert "document_orchestrator:old" in body["data"]
    assert f"user_jobs:{OWNER}" not in fake.legacy_sets
    assert "document_orchestrator:old" in fake._zsets[f"user_jobs_z:{OWNER}"]


def test_a_legacy_set_never_exposes_another_users_job(current_user, redis):
    fake, set_values = redis
    set_values({})
    fake._values["document_orchestrator:theirs"] = json.dumps({"step": "complete", "branch_id": OTHER})
    fake.legacy_sets[f"user_jobs:{OWNER}"] = {"document_orchestrator:theirs"}

    assert "document_orchestrator:theirs" not in _all().json()["data"]
