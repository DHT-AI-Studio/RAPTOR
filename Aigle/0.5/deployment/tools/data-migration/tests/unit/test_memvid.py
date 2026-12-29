"""MemVID files and the session index, against temporary directories and an in-memory Redis."""
import asyncio
import io
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from app import __main__ as cli
from app import memvid, rehearsal
from app.logs import Log
from app.mapping import Mapping
from app.subjects import Subjects

NOW = time.time()
U = rehearsal.Users("t1")


class FakeRedis:
    def __init__(self):
        self.kv: dict[str, str] = {}
        self.z: dict[str, dict[str, float]] = {}

    async def zadd(self, key, mapping):
        self.z.setdefault(key, {}).update(mapping)

    async def zrange(self, key, start, end, withscores=False):
        items = sorted(self.z.get(key, {}).items(), key=lambda kv: kv[1])
        return items if withscores else [k for k, _ in items]

    async def get(self, key):
        return self.kv.get(key)

    async def set(self, key, value, nx=False):
        if nx and key in self.kv:
            return None
        self.kv[key] = value
        return True

    async def zrem(self, key, member):
        self.z.get(key, {}).pop(member, None)

    async def delete(self, *keys):
        for k in keys:
            self.kv.pop(k, None)


@pytest.fixture
async def env(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    dst.mkdir()
    index = rehearsal.seed_memvid(src, U, NOW)
    src_redis, dst_redis = FakeRedis(), FakeRedis()
    await rehearsal.seed_memvid_index(src_redis, U, index)
    return src, dst, src_redis, dst_redis


def _m(env, dry_run=False, resync=False, retention=365, user="alice", overwrite=False, run_id="r"):
    src, dst, sr, dr = env
    return memvid.MemvidMigration(src, dst, sr, dr, U.src(user), U.dst(user), log=Log("r", stream=io.StringIO()),
                                  run_id=run_id, dry_run=dry_run, retention_days=retention, resync=resync,
                                  overwrite_existing=overwrite, owner_uid=os.geteuid(), now=NOW)


def _tree(root: Path) -> dict[str, tuple[str, float]]:
    return {p.relative_to(root).as_posix(): (memvid.sha256_file(p), p.stat().st_mtime)
            for p in root.rglob("*") if p.is_file() and p.name != memvid.LEDGER_FILE}


async def test_the_plan_leaves_out_expired_sessions_and_indexes_the_rest(env):
    r = await _m(env, dry_run=True).run()
    assert r.status == "dry_run" and len(r.files) == 10 and r.excluded == {"expired": 2, "lock_file": 2}
    assert not any(k.startswith("session_s2") for k in r.files)
    assert "long_term_0.mv2" in r.files                         # 500 days old, but long-term has no retention
    assert sorted(r.sessions) == ["s1", "s3"] and r.index_rebuilt == 1
    assert not any(env[1].iterdir()) and env[3].z == {}         # nothing written


async def test_files_keep_bytes_and_mtimes_and_the_sessions_stay_listed(env):
    src, dst, sr, dr = env
    r = await _m(env).run()
    assert r.status == "done" and r.migrated == 10
    s, d = src / f"user_{U.src('alice')}", dst / f"user_{U.dst('alice')}"
    expect = {k: v for k, v in _tree(s).items() if not k.startswith("session_s2") and not k.endswith(".lock")}
    assert _tree(d) == expect                                   # same sha256 and the same mtime
    assert oct(d.stat().st_mode & 0o777) == "0o700" and oct((d / "long_term_0.mv2").stat().st_mode & 0o777) == "0o600"
    listed = dr.z[f"memory:sessions:{U.dst('alice')}"]
    assert listed["s1"] == sr.z[f"memory:sessions:{U.src('alice')}"]["s1"]
    assert listed["s3"] == pytest.approx((s / "session_s3_0.mv2").stat().st_mtime)    # rebuilt from the file
    assert dr.kv[f"memory:session:{U.dst('alice')}:s1:turn_count"] == "4"
    assert f"memory:sessions:{U.dst('alice')}" in dr.z and not any("s2" in k for k in dr.kv)
    ledger = json.loads((d / memvid.LEDGER_FILE).read_text())
    assert ledger["completed_at"] and U.src("alice") not in json.dumps(ledger)
    assert (await memvid.reconcile(dst, dr, await _m(env, dry_run=True, resync=True).run()))["match"]


async def test_reruns_copy_nothing_twice(env):
    await _m(env).run()
    again = await _m(env).run()
    assert again.status == "already_completed"
    resync = await _m(env, resync=True).run()
    assert (resync.status, resync.migrated, resync.unchanged) == ("done", 0, 10)


async def test_a_file_changed_on_the_target_is_not_overwritten(env):
    src, dst, _sr, dr = env
    await _m(env).run()
    d = dst / f"user_{U.dst('alice')}"
    (d / "long_term_0.mv2").write_bytes(b"written by v0.5")
    s1 = src / f"user_{U.src('alice')}" / "session_s1_1.mv2"
    s1.write_bytes(b"newer on v0.4")
    os.utime(s1, (NOW, NOW))
    r = await _m(env, resync=True).run()
    assert r.conflicts == ["long_term_0.mv2: changed on the target since it was migrated; not overwritten"]
    assert (d / "long_term_0.mv2").read_bytes() == b"written by v0.5"
    assert (d / "session_s1_1.mv2").read_bytes() == b"newer on v0.4" and r.migrated == 1
    rec = await memvid.reconcile(dst, dr, await _m(env, dry_run=True, resync=True).run())
    assert not rec["match"] and rec["changed"] == 1


async def test_reconcile_notices_a_moved_mtime_and_a_lost_index_entry(env):
    _src, dst, _sr, dr = env
    await _m(env).run()
    os.utime(dst / f"user_{U.dst('alice')}" / "session_s3_0.mv2", (NOW, NOW))
    del dr.z[f"memory:sessions:{U.dst('alice')}"]["s1"]
    rec = await memvid.reconcile(dst, dr, await _m(env, dry_run=True, resync=True).run())
    assert (rec["mtime_moved"], rec["sessions_not_listed"], rec["match"]) == (1, 1, False)


async def test_a_target_holding_other_files_or_another_users_files_is_refused(env):
    _src, dst, _sr, _dr = env
    d = dst / f"user_{U.dst('alice')}"
    d.mkdir()
    (d / "session_x_0.mv2").write_bytes(b"v0.5")
    r = await _m(env).run()
    assert r.status == "stopped" and "did not write" in r.reason
    (d / "session_x_0.mv2").unlink()
    (d / memvid.LEDGER_FILE).write_text(json.dumps({"source_user_hash": "someone else", "files": {}}))
    r = await _m(env).run()
    assert r.status == "stopped" and "another source user" in r.reason


async def test_an_unclassified_file_stops_the_user(env):
    (env[0] / f"user_{U.src('alice')}" / "notes.txt").write_text("?")
    r = await _m(env).run()
    assert r.status == "stopped" and "nobody classified" in r.reason


async def test_files_are_not_written_under_a_uid_module_26_cannot_read(env, monkeypatch):
    m = _m(env)
    monkeypatch.setattr(os, "geteuid", lambda: 4242)
    r = await m.run()
    assert r.status == "stopped" and "uid 4242" in r.reason and not any(env[1].iterdir())


async def test_the_uid_is_module_26s_not_the_owner_of_the_root(env, monkeypatch):
    """v0.5's root is root-owned and 777 (#429); only the user directories are Module 26's."""
    src, dst, sr, dr = env
    real = Path.stat

    def stat(self, *a, **k):
        st = real(self, *a, **k)
        return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, 0, 0, *st[6:])) if self == dst else st
    monkeypatch.setattr(Path, "stat", stat)
    assert dst.stat().st_uid == 0
    r = await _m(env).run()
    assert (r.status, r.migrated) == ("done", 10)
    other = memvid.MemvidMigration(src, dst, sr, dr, U.src("alice"), U.dst("alice"),
                                   log=Log("r", stream=io.StringIO()), run_id="r2", dry_run=True,
                                   retention_days=365, resync=True, owner_uid=os.geteuid() + 1, now=NOW)
    r = await other.run()                           # a dry run already sees the directory is not Module 26's
    assert r.status == "stopped" and "target directory belongs to uid" in r.reason


async def test_without_an_auto_deleting_policy_old_sessions_move_too(env):
    r = await _m(env, dry_run=True, retention=None).run()
    assert r.excluded == {"lock_file": 2} and sorted(r.sessions) == ["s1", "s2", "s3"]


def test_session_ids_come_from_shards_and_sidecars():
    assert memvid.session_of("session_ab_c_12.mv2") == "ab_c"
    assert memvid.session_of("session_ab_0.meta.json") == "ab"
    assert memvid.session_of("long_term_0.mv2") is None and memvid.session_of("media/image_x.mv2") is None


async def test_lock_files_are_not_copied_and_a_target_lock_is_not_foreign(env):
    _src, dst, _sr, dr = env
    r = await _m(env).run()
    d = dst / f"user_{U.dst('alice')}"
    assert not list(d.rglob("*.lock")) and r.excluded["lock_file"] == 2
    (d / "session_s3_0.mv2.lock").write_bytes(b"")              # v0.5's Module 26 opened the file
    rec = await memvid.reconcile(dst, dr, await _m(env, dry_run=True, resync=True).run())
    assert rec["match"]


async def test_a_copy_left_halfway_by_a_crash_is_not_foreign(env):
    _src, dst, _sr, dr = env
    await _m(env).run()
    d = dst / f"user_{U.dst('alice')}"
    (d / ".session_s3_0.mv2.migrating").write_bytes(b"half a copy")    # the run died between copy and rename
    rec = await memvid.reconcile(dst, dr, await _m(env, dry_run=True, resync=True).run())
    assert rec["match"] and rec["unexpected_in_target"] == 0           # reconcile before re-running: no false alarm
    assert (await _m(env, resync=True).run()).status == "done"          # and a resume goes through


def test_kinds():
    assert [memvid.kind_of(x) for x in ("session_a_0.mv2", "long_term_0.meta.json", "media/image_ab.mv2",
                                        "long_term_0.mv2.lock", "media/image_ab.mv2.lock", "notes.txt")] == \
        ["session", "long_term", "media", "lock", "lock", "other"]


async def test_a_zero_day_policy_leaves_out_every_session_under_its_own_name(env):
    r = await _m(env, dry_run=True, retention=0).run()
    assert r.status == "dry_run" and r.sessions == {} and r.retention_zero_sessions > 0 and r.retention_zero_bytes > 0
    assert r.excluded["retention_zero"] > 0 and "expired" not in r.excluded
    assert "long_term_0.mv2" in r.files                         # long-term has no retention
    assert not any(memvid.kind_of(rel) == "session" for rel in r.files)
    assert (await _m(env, dry_run=True, retention=None).run()).retention_zero_sessions == 0
    assert _m(env, retention=None).cutoff is None
    assert _m(env, retention=30).cutoff == NOW - 30 * 86400


async def test_only_one_of_two_runs_claims_an_unclaimed_target(env):
    first, second = _m(env), _m(env)
    first.dst_dir.mkdir(parents=True)
    first._take_claim()
    with pytest.raises(memvid._Stop):
        second._take_claim()
    assert [p.name for p in first.dst_dir.iterdir()] == [memvid.LEDGER_FILE]   # no temp file left behind
    assert json.loads((first.dst_dir / memvid.LEDGER_FILE).read_text())["run_id"] == "r"


async def test_each_run_writes_the_ledger_through_a_temp_file_of_its_own(env, monkeypatch):
    seen = []
    replace = os.replace
    monkeypatch.setattr(memvid.os, "replace", lambda a, b: (seen.append(Path(a).name), replace(a, b))[1])
    await _m(env).run()
    assert seen and all(n == f".{memvid.LEDGER_FILE}.r.tmp" for n in seen if n.startswith(f".{memvid.LEDGER_FILE}"))


class _Conn:
    async def close(self):
        pass


def _zero_day_call(env, monkeypatch, *, dry_run, reconcile=False, confirmed=False):
    src, dst, sr, _dr = env
    async def connect(*_):
        return _Conn()
    async def days(_):
        return 0
    class R:
        async def aclose(self):
            pass
        def __getattr__(self, name):
            return getattr(sr, name)
    monkeypatch.setattr(cli.postgres, "connect", connect)
    monkeypatch.setattr(cli.memvid, "retention_days", days)
    monkeypatch.setattr(cli, "_redis", lambda _url: R())
    settings = SimpleNamespace(src_memvid_root=str(src), dst_memvid_root=str(dst), src_redis_url="r", dst_redis_url="r",
                               src_pg=None, dst_memvid_uid=os.geteuid())
    args = SimpleNamespace(allow_restricted=False, memvid_retention_zero_expires=confirmed, resync=False)
    mapping = Mapping({U.src("alice"): U.dst("alice")}, "x")
    subjects = Subjects(erased=frozenset(), restricted=frozenset())
    return cli._memvid(args, settings, mapping, subjects, Log("r", stream=io.StringIO()), "r", dry_run=dry_run,
                       reconcile=reconcile)


@pytest.mark.parametrize("kw", [{"dry_run": False}, {"dry_run": True, "reconcile": True}])
async def test_a_zero_day_policy_stops_a_run_and_a_reconcile_until_confirmed(env, monkeypatch, kw):
    with pytest.raises(SystemExit, match="--memvid-retention-zero-expires"):
        await _zero_day_call(env, monkeypatch, **kw)
    assert not any(env[1].iterdir())


async def test_a_dry_run_shows_what_a_zero_day_policy_leaves_out_and_stays_unconfirmed(env, monkeypatch):
    out = await _zero_day_call(env, monkeypatch, dry_run=True)
    z = out["retention_zero"]
    assert z["confirmed"] is False and z["users"] == 1 and z["sessions"] > 0 and z["bytes"] > 0


async def test_a_confirmed_zero_day_policy_moves_no_session(env, monkeypatch):
    out = await _zero_day_call(env, monkeypatch, dry_run=False, confirmed=True)
    assert out["retention_zero"]["confirmed"] is True and out["users"][0]["status"] == "done"
    dst_dir = env[1] / f"user_{U.dst('alice')}"
    assert not any(memvid.kind_of(p.relative_to(dst_dir).as_posix()) == "session" for p in dst_dir.rglob("*") if p.is_file())


class _Racer(memvid.MemvidMigration):
    """Passes the target's checks, then waits for the other run: the race for the claim is not left to timing."""
    barrier: threading.Barrier

    def _check_target(self):
        ledger = super()._check_target()
        self.barrier.wait(timeout=10)
        return ledger


def test_two_runs_racing_for_one_target_directory_only_one_fills_it(env):
    src, dst, sr, dr = env
    target = U.dst("alice")
    _Racer.barrier = threading.Barrier(2)
    racers = [_Racer(src, dst, sr, dr, U.src(u), target, log=Log("r", stream=io.StringIO()), run_id=f"r-{u}", dry_run=False, owner_uid=os.geteuid(),
                     retention_days=365, now=NOW) for u in ("alice", "bob")]
    results = []
    threads = [threading.Thread(target=lambda m=m: results.append(asyncio.run(m.run()))) for m in racers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert sorted(r.status for r in results) == ["done", "stopped"]
    winner = next(r for r in results if r.status == "done")
    loser = next(r for r in results if r.status == "stopped")
    assert "another run claimed" in loser.reason and loser.migrated == 0
    target_dir = dst / f"user_{target}"
    assert json.loads((target_dir / memvid.LEDGER_FILE).read_text())["source_user_hash"] == memvid.id_hash(winner.source_user)
    assert set(_tree(target_dir)) == set(winner.files)         # nothing of the other source's
    assert [p.name for p in target_dir.iterdir() if p.name.startswith(f".{memvid.LEDGER_FILE}.")] == []


async def test_reconcile_fails_on_a_session_a_zero_day_policy_left_out(env):
    plan = await _m(env, retention=0).run()
    assert (await memvid.reconcile(env[1], env[3], plan))["match"]
    (env[1] / f"user_{U.dst('alice')}" / "session_s1_0.mv2").write_bytes(b"x")
    assert not (await memvid.reconcile(env[1], env[3], plan))["match"]


async def test_an_unconfirmed_zero_day_dry_run_is_not_a_success(tmp_path, monkeypatch):
    async def prologue(_args):
        return None, Mapping({}, "x"), Subjects(erased=frozenset(), restricted=frozenset()), "r", Log("r", stream=io.StringIO())
    def memvid_report(confirmed):
        async def fake(*_a, **_k):
            return {"users": [], "unresolved_directories": [], "retention_zero": {"confirmed": confirmed}}
        return fake
    monkeypatch.setattr(cli, "_prologue", prologue)
    ns = cli.parser().parse_args(["run", "--mapping", "m", "--dry-run", "--stores", "memvid", "--report-dir", str(tmp_path)])
    monkeypatch.setattr(cli, "_memvid", memvid_report(False))
    assert await cli.cmd_run(ns) == 2
    monkeypatch.setattr(cli, "_memvid", memvid_report(True))
    assert await cli.cmd_run(ns) == 0


async def _used_on_v05(env):
    """alice's target directory as a test login on v0.5 left it: a session named like a source one (s1),
    one of its own (v5), a lock, and their index entries."""
    _src, dst, _sr, dr = env
    d, t = dst / f"user_{U.dst('alice')}", U.dst("alice")
    (d / "media").mkdir(parents=True)
    for rel in ("session_s1_0.mv2", "session_s1_0.meta.json", "session_v5_0.mv2", "media/image_ff00.mv2"):
        (d / rel).write_bytes(f"v0.5 {rel}".encode())
        os.utime(d / rel, (NOW - 50, NOW - 50))
    (d / "session_s1_0.mv2.lock").write_bytes(b"")
    for sid in ("s1", "v5"):
        await dr.zadd(f"memory:sessions:{t}", {sid: NOW - 50})
        await dr.set(f"memory:session:{t}:{sid}:created_at", "v05-created")
        await dr.set(f"memory:session:{t}:{sid}:turn_count", "1")
    return d, _tree(d)


async def test_overwrite_existing_moves_the_targets_own_files_and_index_aside(env):
    _src, dst, _sr, dr = env
    d, before = await _used_on_v05(env)
    t = U.dst("alice")
    r = await _m(env, overwrite=True).run()
    assert (r.status, r.migrated, r.replaced_files, r.replaced_sessions) == ("done", 10, 4, 2)
    aside = dst / r.replaced_to
    assert r.replaced_to == f".migration-replaced/user_{t}-r" and oct(aside.parent.stat().st_mode & 0o777) == "0o700"
    assert _tree(aside) == {k: v for k, v in before.items() if not k.endswith(".lock")} | {
        "redis-index-r.json": _tree(aside)["redis-index-r.json"]}            # same bytes, same mtimes
    saved = json.loads((aside / "redis-index-r.json").read_text())
    assert saved["sessions"]["v5"] == {"last_active_at": NOW - 50, "created_at": "v05-created", "turn_count": "1"}
    assert "v5" not in dr.z[f"memory:sessions:{t}"] and f"memory:session:{t}:v5:turn_count" not in dr.kv
    assert dr.kv[f"memory:session:{t}:s1:turn_count"] == "4"               # the source's, not v0.5's left over
    assert dr.kv[f"memory:session:{t}:s1:created_at"] != "v05-created"
    assert json.loads((d / memvid.LEDGER_FILE).read_text())["replaced"] == {"to": r.replaced_to, "files": 4}
    assert r.as_dict()["replaced_files"] == 4
    assert (await memvid.reconcile(dst, dr, await _m(env, dry_run=True, resync=True).run()))["match"]


async def test_overwrite_existing_in_a_dry_run_only_counts(env):
    _src, dst, _sr, dr = env
    d, before = await _used_on_v05(env)
    z = dict(dr.z[f"memory:sessions:{U.dst('alice')}"])
    r = await _m(env, dry_run=True, overwrite=True).run()
    assert (r.status, r.replaced_files, r.replaced_sessions) == ("dry_run", 4, 2)
    assert _tree(d) == before and not (dst / ".migration-replaced").exists()
    assert dr.z[f"memory:sessions:{U.dst('alice')}"] == z and not (d / memvid.LEDGER_FILE).exists()


async def test_overwrite_existing_leaves_a_target_without_foreign_files_alone(env):
    r = await _m(env, overwrite=True).run()
    assert (r.status, r.replaced_files, r.replaced_to) == ("done", 0, None)
    assert not (env[1] / ".migration-replaced").exists()


async def test_an_interrupted_replacement_is_finished_by_the_next_run_with_the_option(env, monkeypatch):
    _src, dst, _sr, dr = env
    _d, _ = await _used_on_v05(env)
    real = os.rename
    calls = []

    def rename_once(a, b):
        calls.append(a)
        if len(calls) == 2:
            raise OSError("disk went away")
        return real(a, b)
    monkeypatch.setattr(memvid.os, "rename", rename_once)
    first = await _m(env, overwrite=True).run()
    assert first.status == "failed"
    monkeypatch.setattr(memvid.os, "rename", real)
    stopped = await _m(env, run_id="r2").run()
    assert stopped.status == "stopped" and "did not finish" in stopped.reason
    again = await _m(env, overwrite=True, run_id="r2").run()
    assert (again.status, again.replaced_files, again.replaced_to) == ("done", 3, first.replaced_to)
    assert len(list((dst / first.replaced_to).rglob("*.mv2"))) == 3
    assert "v5" not in dr.z[f"memory:sessions:{U.dst('alice')}"]
    assert (await memvid.reconcile(dst, dr, await _m(env, dry_run=True, resync=True).run()))["match"]
