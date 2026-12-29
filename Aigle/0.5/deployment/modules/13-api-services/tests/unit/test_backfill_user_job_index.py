"""BF05-23 / VIE01-448: the one-off migration that builds user_jobs_z:{branch_id} from existing
job keys (SCAN, never KEYS) and folds the old user_jobs:{branch_id} SETs in.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_backfill_user_job_index.py -v
"""
import fnmatch
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.scripts.backfill_user_job_index import backfill


class _Pipe:
    def __init__(self, r):
        self._r = r
        self._calls = []

    def __getattr__(self, name):
        def _queue(*a, **kw):
            self._calls.append((name, a, kw))
            return self
        return _queue

    def execute(self):
        return [getattr(self._r, n)(*a, **kw) for n, a, kw in self._calls]


class _FakeRedis:
    def __init__(self):
        self.strings: dict[str, str] = {}
        self.pttls: dict[str, int] = {}
        self.sets: dict[str, set[str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.expires: dict[str, int] = {}

    def keys(self, *a, **kw):
        raise AssertionError("must use SCAN, not KEYS")

    def scan_iter(self, match, count):
        everything = list(self.strings) + list(self.sets) + list(self.zsets)
        return iter([k for k in everything if fnmatch.fnmatchcase(k, match)])

    def pipeline(self, transaction=True):
        return _Pipe(self)

    def get(self, k):
        return self.strings.get(k)

    def pttl(self, k):
        return self.pttls.get(k, -1)

    def type(self, k):
        return "set" if k in self.sets else "zset" if k in self.zsets else "string"

    def smembers(self, k):
        return set(self.sets.get(k, set()))

    def zscore(self, k, member):
        return self.zsets.get(k, {}).get(member)

    def zadd(self, k, mapping, nx=False):
        z = self.zsets.setdefault(k, {})
        for m, s in mapping.items():
            if not (nx and m in z):
                z[m] = s

    def expire(self, k, ttl):
        self.expires[k] = ttl

    def delete(self, k):
        self.sets.pop(k, None)


def _job(r, key, owner, pttl_ms=None):
    r.strings[key] = json.dumps({"step": "complete", "branch_id": owner} if owner else {"step": "x"})
    if pttl_ms is not None:
        r.pttls[key] = pttl_ms


def test_indexes_every_media_types_jobs_under_their_owner():
    r = _FakeRedis()
    for m in ("document", "video", "image", "audio"):
        _job(r, f"{m}_orchestrator:a", "u1")
    _job(r, "video_orchestrator:b", "u2")

    stats = backfill(r, now=1000.0)

    assert set(r.zsets["user_jobs_z:u1"]) == {f"{m}_orchestrator:a" for m in ("document", "video", "image", "audio")}
    assert set(r.zsets["user_jobs_z:u2"]) == {"video_orchestrator:b"}
    assert r.expires["user_jobs_z:u1"] == 86400
    assert stats["indexed"] == 5 and stats["owners"] == 2


def test_score_approximates_the_last_write_from_the_remaining_ttl():
    r = _FakeRedis()
    _job(r, "document_orchestrator:a", "u1", pttl_ms=86_000_000)  # written 400 s ago

    backfill(r, now=10_000.0)

    assert r.zsets["user_jobs_z:u1"]["document_orchestrator:a"] == 9_600.0


def test_existing_index_entries_are_not_moved():
    r = _FakeRedis()
    _job(r, "document_orchestrator:a", "u1")
    r.zsets["user_jobs_z:u1"] = {"document_orchestrator:a": 5.0}

    stats = backfill(r, now=1000.0)

    assert r.zsets["user_jobs_z:u1"]["document_orchestrator:a"] == 5.0
    assert stats["indexed"] == 0


def test_dry_run_does_not_overcount_already_indexed_keys():
    r = _FakeRedis()
    _job(r, "document_orchestrator:a", "u1")
    r.zsets["user_jobs_z:u1"] = {"document_orchestrator:a": 5.0}

    stats = backfill(r, dry_run=True, now=1000.0)

    assert stats["indexed"] == 0
    assert r.zsets["user_jobs_z:u1"] == {"document_orchestrator:a": 5.0}


def test_keys_without_an_owner_or_with_bad_json_are_skipped():
    r = _FakeRedis()
    _job(r, "document_orchestrator:noowner", None)
    r.strings["document_orchestrator:bad"] = "not-json"

    stats = backfill(r, now=1000.0)

    assert r.zsets == {}
    assert stats["skipped_no_owner"] == 2


def test_legacy_sets_are_folded_and_removed():
    r = _FakeRedis()
    r.sets["user_jobs:u1"] = {"audio_orchestrator:x"}

    stats = backfill(r, now=1000.0)

    assert r.zsets["user_jobs_z:u1"] == {"audio_orchestrator:x": 1000.0}
    assert "user_jobs:u1" not in r.sets
    assert stats["legacy_sets_folded"] == 1


def test_dry_run_writes_nothing():
    r = _FakeRedis()
    _job(r, "document_orchestrator:a", "u1")
    r.sets["user_jobs:u2"] = {"audio_orchestrator:x"}

    stats = backfill(r, dry_run=True, now=1000.0)

    assert r.zsets == {}
    assert "user_jobs:u2" in r.sets
    assert stats["indexed"] == 1 and stats["legacy_sets_folded"] == 1
