import asyncio
from types import SimpleNamespace

from app import legs
from app.mapping import Mapping
from app.subjects import Subjects


def test_the_04_requery_runs_before_the_lakefs_clients_close(monkeypatch):
    # regression: unresolved() stat'ed through a closed client, so every real 04 run failed its check
    closed = []
    missing: list[str] = []

    class _Conn:
        async def fetch(self, sql):
            return []

        async def close(self):
            pass

    async def connect(pg, db):
        return _Conn()

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def close(self):
            closed.append(1)

    class _Replay:
        def __init__(self, *a, **k):
            pass

        async def run(self):
            return SimpleNamespace(status="done", planned={}, refs={"status": "grafted"}, reason=None,
                                   missing_in_source=list(missing), as_dict=lambda: {"status": "done"})

        async def target_state(self):
            assert not closed
            return {}

        async def unresolved(self):
            assert not closed, "queried through a closed client"
            return []

    monkeypatch.setattr(legs.reverse_postgres, "connect", connect)
    monkeypatch.setattr(legs.replay_objects, "S3", _Client)
    monkeypatch.setattr(legs.replay_objects, "LakeFS", _Client)
    monkeypatch.setattr(legs.replay_objects, "TargetLakeFS", _Client)
    monkeypatch.setattr(legs.replay_objects, "ReplayObjects", _Replay)
    cfg = {"url": "u", "access_key": "a", "secret_key": "s", "s3_url": "http://s3", "s3_access_key": "a",
           "s3_secret_key": "s", "repository": "r"}
    settings = SimpleNamespace(src_lakefs=cfg, dst_lakefs=cfg, src_pg=object(), http_timeout=1.0,
                               lakefs_task_timeout=1.0, object_concurrency=4, object_mbps=0.0,
                               pressure_guard=False, guard_psi=10.0, guard_dirty_mb=512.0,
                               guard_max_pause=600.0)
    args = SimpleNamespace(dry_run=False, allow_restricted=False)
    _out, check = asyncio.run(legs.objects(args, settings, Mapping({}, "x"), Subjects()))
    assert "re-query failed" not in check.detail and closed
    # regression: a file v0.5's lakeFS could not stat was only listed, and the leg passed
    missing.append("a/p.wav@c1")
    closed.clear()
    _out, check = asyncio.run(legs.objects(args, settings, Mapping({}, "x"), Subjects()))
    assert not check.passed and "missing in v0.5" in check.detail
    # a dry run is the gate before the real run: it fails on the same file
    args.dry_run = True
    closed.clear()
    _out, check = asyncio.run(legs.objects(args, settings, Mapping({}, "x"), Subjects()))
    assert check.configured and not check.passed
    # accepted: the leg's own check stands, and the detail names what was left out
    args.dry_run, args.accept_missing_in_source = False, True
    closed.clear()
    _out, check = asyncio.run(legs.objects(args, settings, Mapping({}, "x"), Subjects()))
    assert "v0.5 cannot serve, accepted" in check.detail and "missing in v0.5" not in check.detail
