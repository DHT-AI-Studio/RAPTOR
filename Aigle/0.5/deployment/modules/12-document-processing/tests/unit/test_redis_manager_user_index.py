"""VIE01 / BF05-23 (VIE01-448): RedisStateManager.set_state() also ZADDs the
job's key into a per-owner sorted set (user_jobs_z:{branch_id}, scored by
write time), so GET /processing/cache/all (module 13) can page just the
caller's own jobs, newest first, instead of scanning every user's keys.
Entries older than the job TTL are trimmed on each write. Indexing must
never be able to fail the primary write.

Run from the 12-document-processing/ directory:
    pytest tests/unit/test_redis_manager_user_index.py -v
"""
import os

import pytest

os.environ.setdefault("REDIS_PORT", "6379")


class _FakePipeline:
    def __init__(self, client):
        self._client = client
        self._calls = []

    def __getattr__(self, name):
        def _queue(*args, **kwargs):
            self._calls.append((name, args, kwargs))
            return self
        return _queue

    def execute(self):
        return [getattr(self._client, name)(*a, **kw) for name, a, kw in self._calls]


class _FakeClient:
    """Real string / sorted-set semantics, backed by plain dicts -- enough of
    redis.Redis for RedisStateManager, including the index's pipeline."""

    def __init__(self):
        self.strings: dict[str, str] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.ttls: dict[str, int] = {}

    def ping(self):
        return True

    def pipeline(self, transaction=True):
        return _FakePipeline(self)

    def setex(self, key, ttl, value):
        self.strings[key] = value
        self.ttls[key] = ttl

    def get(self, key):
        return self.strings.get(key)

    def delete(self, key):
        self.strings.pop(key, None)

    def zadd(self, key, mapping):
        self.zsets.setdefault(key, {}).update(mapping)

    def zremrangebyscore(self, key, lo, hi):
        lo = float("-inf") if lo == "-inf" else float(lo)
        z = self.zsets.get(key, {})
        for member in [m for m, s in z.items() if lo <= s <= float(hi)]:
            del z[member]

    def expire(self, key, ttl):
        self.ttls[key] = ttl
        return key in self.strings or key in self.zsets

    def close(self):
        pass


class _BoomingClient(_FakeClient):
    """The index pipeline raises -- the index write must never take the real job write down with it."""

    def pipeline(self, transaction=True):
        raise RuntimeError("Redis is briefly unavailable")


@pytest.fixture
def manager(monkeypatch):
    import redis_manager as rm

    fake = _FakeClient()
    monkeypatch.setattr(rm.redis, "Redis", lambda **kw: fake)
    return rm.RedisStateManager(), fake


def test_set_state_indexes_the_job_under_its_owner(manager):
    mgr, fake = manager

    assert mgr.set_state("corr-1", {"branch_id": "user-1", "step": "queued"})

    assert set(fake.zsets["user_jobs_z:user-1"]) == {"document_orchestrator:corr-1"}
    assert fake.ttls["user_jobs_z:user-1"] == mgr.key_ttl


def test_set_state_indexes_every_owners_jobs_separately(manager):
    mgr, fake = manager

    mgr.set_state("corr-1", {"branch_id": "user-1"})
    mgr.set_state("corr-2", {"branch_id": "user-1"})
    mgr.set_state("corr-3", {"branch_id": "user-2"})

    assert set(fake.zsets["user_jobs_z:user-1"]) == {"document_orchestrator:corr-1", "document_orchestrator:corr-2"}
    assert set(fake.zsets["user_jobs_z:user-2"]) == {"document_orchestrator:corr-3"}


def test_the_score_is_the_latest_write_time(manager, monkeypatch):
    import redis_manager as rm

    mgr, fake = manager
    monkeypatch.setattr(rm.time, "time", lambda: 1000.0)
    mgr.set_state("corr-1", {"branch_id": "user-1", "step": "queued"})
    monkeypatch.setattr(rm.time, "time", lambda: 1050.0)
    mgr.set_state("corr-1", {"branch_id": "user-1", "step": "complete"})

    assert fake.zsets["user_jobs_z:user-1"] == {"document_orchestrator:corr-1": 1050.0}


def test_entries_older_than_the_job_ttl_are_trimmed_on_write(manager, monkeypatch):
    import redis_manager as rm

    mgr, fake = manager
    monkeypatch.setattr(rm.time, "time", lambda: 1000.0)
    mgr.set_state("old", {"branch_id": "user-1"})
    monkeypatch.setattr(rm.time, "time", lambda: 1000.0 + mgr.key_ttl + 1)
    mgr.set_state("new", {"branch_id": "user-1"})

    assert set(fake.zsets["user_jobs_z:user-1"]) == {"document_orchestrator:new"}


def test_the_legacy_set_is_no_longer_written(manager):
    mgr, fake = manager

    mgr.set_state("corr-1", {"branch_id": "user-1"})

    assert "user_jobs:user-1" not in fake.zsets
    assert not hasattr(fake, "sets")


def test_set_state_with_no_branch_id_still_succeeds_unindexed(manager):
    mgr, fake = manager

    assert mgr.set_state("corr-1", {"step": "queued"})

    assert fake.zsets == {}


def test_a_broken_index_write_never_fails_the_real_job_write(monkeypatch):
    import redis_manager as rm

    fake = _BoomingClient()
    monkeypatch.setattr(rm.redis, "Redis", lambda **kw: fake)
    mgr = rm.RedisStateManager()

    assert mgr.set_state("corr-1", {"branch_id": "user-1", "step": "queued"})
    assert fake.get(mgr._make_key("corr-1")) is not None
