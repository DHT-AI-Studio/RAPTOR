import asyncio
from pathlib import Path

from app.replay_memvid import ReplayMemvid


def _setup(tmp_path, v04_bytes, v05_bytes):
    src, dst = tmp_path / "v05", tmp_path / "v04"
    (src / "user_u5").mkdir(parents=True)
    (dst / "user_u4").mkdir(parents=True)
    (src / "user_u5" / "session_s1_0.mv2").write_bytes(v05_bytes)
    (dst / "user_u4" / "session_s1_0.mv2").write_bytes(v04_bytes)
    m = ReplayMemvid(src, dst, None, None, "u5", "u4", dry_run=False)
    m._plan_files()
    return m, dst / "user_u4"


def test_a_session_grown_on_v05_replaces_its_v04_copy_which_is_set_aside(tmp_path):
    # regression: any .mv2 that took new turns on v0.5 was a conflict and the leg failed
    m, d = _setup(tmp_path, b"turns 1-3", b"turns 1-5")
    m._copy()
    assert (d / "session_s1_0.mv2").read_bytes() == b"turns 1-5"
    assert (d / ".session_s1_0.mv2.v04-before-rollback").read_bytes() == b"turns 1-3"
    assert m.result.overwritten == 1 and not m.result.conflicts
    assert len(m.result.set_aside) == 1 and m.result.set_aside[0].endswith(".v04-before-rollback")


def test_the_set_aside_copy_is_not_reported_as_v04_data(tmp_path):
    m, _ = _setup(tmp_path, b"old", b"new")
    m._copy()
    files, _sessions = asyncio.run(m.target_state())
    assert list(files) == ["session_s1_0.mv2"]


def test_the_index_takes_v05s_turn_count():
    class _Redis:
        def __init__(self):
            self.kv = {"memory:session:u4:s1:turn_count": "3"}

        async def zadd(self, key, mapping):
            pass

        async def delete(self, key):
            pass

        async def set(self, key, value, nx=False):
            if not (nx and key in self.kv):
                self.kv[key] = value

    r = _Redis()
    m = ReplayMemvid(Path("/nonexistent"), None, None, r, "u5", "u4", dry_run=False)
    m.result.sessions = {"s1": {"last_active_at": 1.0, "created_at": "t0", "turn_count": "5"}}
    asyncio.run(m._write_index())
    assert r.kv["memory:session:u4:s1:turn_count"] == "5"


def test_a_second_run_replaces_what_the_first_wrote(tmp_path):
    # regression: the set-aside from run 1 made every session grown since a conflict on run 2
    m, d = _setup(tmp_path, b"turns 1-3", b"turns 1-5")
    m._copy()
    (tmp_path / "v05" / "user_u5" / "session_s1_0.mv2").write_bytes(b"turns 1-7")
    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m2._plan_files()
    m2._copy()
    assert (d / "session_s1_0.mv2").read_bytes() == b"turns 1-7" and not m2.result.conflicts
    assert (d / ".session_s1_0.mv2.v04-before-rollback").read_bytes() == b"turns 1-3"


def test_a_file_v04_changed_after_a_run_is_a_conflict_and_keeps_its_index(tmp_path):
    m, d = _setup(tmp_path, b"turns 1-3", b"turns 1-5")
    m._copy()
    (d / "session_s1_0.mv2").write_bytes(b"written on v0.4")
    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m2._plan_files()
    m2._copy()
    assert m2.result.conflicts and (d / "session_s1_0.mv2").read_bytes() == b"written on v0.4"

    class _Redis:
        def __init__(self):
            self.writes = []

        async def zadd(self, key, mapping):
            self.writes.append(key)

        async def delete(self, key):
            pass

        async def set(self, key, value, nx=False):
            self.writes.append(key)

    m2.dst_redis = _Redis()
    m2.result.sessions = {"s1": {"last_active_at": 1.0, "created_at": "t", "turn_count": "5"}}
    asyncio.run(m2._write_index())
    assert m2.dst_redis.writes == []


def test_file_only_sessions_are_indexed(tmp_path):
    # a v0.5 session file its index lacks (Redis lost keys) is indexed from its mtime
    class _Src:
        async def zrange(self, key, a, b, withscores=False):
            return []

        async def get(self, key):
            return None

    class _Dst:
        async def zrange(self, key, a, b):
            return []

    src = tmp_path / "v05" / "user_u5"
    src.mkdir(parents=True)
    (src / "session_abc_0.mv2").write_bytes(b"x")
    dst = tmp_path / "v04" / "user_u4"
    dst.mkdir(parents=True)
    (dst / "long_term_0.mv2").write_bytes(b"y")
    m = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", _Src(), _Dst(), "u5", "u4", dry_run=True)
    r = asyncio.run(m.run())
    assert "abc" in r.sessions


def test_a_conflicted_file_leaves_the_plan_so_the_check_can_pass(tmp_path):
    # regression: a conflict stayed in files with v0.5's hash, failing the check on every re-run
    import os
    m, d = _setup(tmp_path, b"turns 1-3", b"turns 1-5")
    m._copy()
    (d / "session_s1_0.mv2").write_bytes(b"written on v0.4")

    class _Src:
        async def zrange(self, key, a, b, withscores=False):
            return [("s1", 1.0)]

        async def get(self, key):
            return None

    class _Dst:
        async def zrange(self, key, a, b):
            return ["s1"]

        async def zadd(self, key, mapping):
            pass

        async def delete(self, key):
            pass

        async def set(self, key, value, nx=False):
            pass

    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", _Src(), _Dst(), "u5", "u4", dry_run=False,
                      owner_uid=os.geteuid())
    r = asyncio.run(m2.run())
    assert r.conflicts and "session_s1_0.mv2" not in r.files and "s1" not in r.sessions


def test_one_conflicted_shard_keeps_the_whole_session_v04s(tmp_path):
    # regression: shard 1 kept v0.4's while shard 0 took v0.5's -- a half-and-half session
    src, dst = tmp_path / "v05" / "user_u5", tmp_path / "v04" / "user_u4"
    src.mkdir(parents=True)
    dst.mkdir(parents=True)
    for n in (0, 1):
        (src / f"session_s_{n}.mv2").write_bytes(b"v05 grown %d" % n)
        (dst / f"session_s_{n}.mv2").write_bytes(b"v04 %d" % n)
    (dst / ".session_s_1.mv2.v04-before-rollback").write_bytes(b"older")   # an earlier run set it aside
    m = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m._plan_files()
    m._copy()
    assert (dst / "session_s_0.mv2").read_bytes() == b"v04 0"
    assert len(m.result.conflicts) == 2


def test_a_missing_v05_turn_count_clears_v04s_stale_one(tmp_path):
    # regression: v0.4's pre-cutover turn_count stayed beside the replayed grown file
    m, _d = _setup(tmp_path, b"a", b"b")
    deleted, sets = [], []

    class _Redis:
        async def zadd(self, key, mapping):
            pass

        async def set(self, key, value, nx=False):
            sets.append(key)

        async def delete(self, key):
            deleted.append(key)

    m.dst_redis = _Redis()
    m.result.sessions = {"s1": {"last_active_at": 1.0, "created_at": "t", "turn_count": None}}
    asyncio.run(m._write_index())
    assert deleted == ["memory:session:u4:s1:turn_count"] and sets == ["memory:session:u4:s1:created_at"]


def test_a_conflicted_shard_keeps_its_sidecar_too(tmp_path):
    # regression: the sidecar is session_<sid>_<n>.meta.json, not .mv2.meta.json
    from app.replay_memvid import _group
    assert _group("session_s1_0.meta.json") == _group("session_s1_0.mv2") == "session:s1"
    assert _group("long_term_0.meta.json") == _group("long_term_0.mv2")


def test_tool_dotfiles_are_not_replayed(tmp_path):
    # regression: the forward ledger and rollback markers went into v0.4, then stopped a re-migration
    m, _d = _setup(tmp_path, b"a", b"b")
    src = tmp_path / "v05" / "user_u5"
    (src / ".migration-ledger.json").write_text("{}")
    (src / ".session_s1_0.mv2.rollback-sha256").write_text("x")
    m.result.files.clear()
    m._plan_files()
    assert set(m.result.files) == {"session_s1_0.mv2"} and m.result.excluded["tool_file"] == 2


def test_a_set_aside_left_by_a_crashed_run_is_listed(tmp_path):
    # regression: killed between the two renames, the next run never listed the leftover copy
    m, d = _setup(tmp_path, b"a", b"b")
    (d / "session_s1_0.mv2").unlink()
    (d / ".session_s1_0.mv2.v04-before-rollback").write_bytes(b"a")
    m._copy()
    assert m.result.set_aside == [str(d / ".session_s1_0.mv2.v04-before-rollback")]


def test_a_dry_run_checks_the_uid_as_the_real_run_will():
    # regression: the dry run skipped it; the real run stopped at 26, after the other legs wrote
    import os

    import pytest
    from app.replay_memvid import _Stop
    m = ReplayMemvid(Path("/x"), Path("/y"), None, None, "u5", "u4", dry_run=True, owner_uid=os.geteuid() + 1)
    with pytest.raises(_Stop, match="running as uid"):
        m._check_target()



def test_v04s_change_to_a_file_a_run_created_is_a_conflict(tmp_path):
    # regression: no set-aside (the first run created it), so v0.4's newer file was overwritten
    m, d = _setup(tmp_path, b"x", b"v05 turns 1-3")
    (d / "session_s1_0.mv2").unlink()
    m._copy()                                       # run 1 creates it
    (d / "session_s1_0.mv2").write_bytes(b"v04 added turns")
    (tmp_path / "v05" / "user_u5" / "session_s1_0.mv2").write_bytes(b"v05 turns 1-5")
    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m2._plan_files()
    m2._copy()
    assert m2.result.conflicts and (d / "session_s1_0.mv2").read_bytes() == b"v04 added turns"


def test_an_unchanged_file_gets_its_missing_marker(tmp_path):
    # regression: a run that died before its marker left a false conflict on every later run
    m, d = _setup(tmp_path, b"same", b"same")
    (d / ".session_s1_0.mv2.v04-before-rollback").write_bytes(b"orig")
    m._copy()
    assert (d / ".session_s1_0.mv2.rollback-sha256").exists()
    (tmp_path / "v05" / "user_u5" / "session_s1_0.mv2").write_bytes(b"grown on v05")
    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m2._plan_files()
    m2._copy()
    assert not m2.result.conflicts and (d / "session_s1_0.mv2").read_bytes() == b"grown on v05"


def test_a_crash_between_marker_and_replace_is_not_a_conflict(tmp_path, monkeypatch):
    # regression: the marker named the new content while the file still held the old one
    import os as _os

    import pytest
    m, d = _setup(tmp_path, b"x", b"H1")
    (d / "session_s1_0.mv2").unlink()
    m._copy()                                                   # run 1: H1, marker H1
    (tmp_path / "v05" / "user_u5" / "session_s1_0.mv2").write_bytes(b"H2")
    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m2._plan_files()
    real = _os.replace

    def die(a, b):
        if str(b).endswith("session_s1_0.mv2"):
            raise OSError("crash")
        return real(a, b)
    monkeypatch.setattr("app.replay_memvid.os.replace", die)
    with pytest.raises(OSError):
        m2._copy()
    monkeypatch.setattr("app.replay_memvid.os.replace", real)
    (tmp_path / "v05" / "user_u5" / "session_s1_0.mv2").write_bytes(b"H3")
    m3 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m3._plan_files()
    m3._copy()
    assert not m3.result.conflicts and (d / "session_s1_0.mv2").read_bytes() == b"H3"


def test_a_session_v04_deleted_after_a_run_is_not_brought_back(tmp_path):
    m, d = _setup(tmp_path, b"x", b"v05")
    (d / "session_s1_0.mv2").unlink()
    m._copy()                                       # run 1 writes it and its marker
    (d / "session_s1_0.mv2").unlink()               # the user deletes the session on v0.4
    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m2._plan_files()
    m2._copy()
    assert not m2.result.conflicts and m2.result.deleted_on_v04 == ["session:s1"]
    assert not (d / "session_s1_0.mv2").exists()


def test_a_session_v04_deleted_in_part_is_a_conflict(tmp_path):
    m, d = _setup(tmp_path, b"x", b"v05")
    (tmp_path / "v05" / "user_u5" / "session_s1_0.meta.json").write_text("{}")
    m._plan_files()
    (d / "session_s1_0.mv2").unlink()
    m._copy()
    (d / "session_s1_0.mv2").unlink()               # the sidecar stays: not v0.4's whole delete
    m2 = ReplayMemvid(tmp_path / "v05", tmp_path / "v04", None, None, "u5", "u4", dry_run=False)
    m2._plan_files()
    m2._copy()
    assert m2.result.conflicts and not m2.result.deleted_on_v04


def test_a_shard_only_v04_has_keeps_the_session_v04s(tmp_path):
    # regression: v0.4 rolled the session over to shard 1; the re-run lowered its turn_count
    m, d = _setup(tmp_path, b"same", b"same")
    (d / "session_s1_1.mv2").write_bytes(b"v04 shard 1")
    m._copy()
    assert m.result.conflicts and "session_s1_0.mv2" in m._conflicted


def test_the_dry_run_sees_a_shard_only_v04_has(tmp_path):
    # regression: the dry run checked file by file and passed; the real run conflicted the session
    m, d = _setup(tmp_path, b"same", b"same")
    (d / "session_s1_1.mv2").write_bytes(b"v04 shard 1")
    m.dry_run = True
    assert m._conflict_groups() == ({"session:s1"}, set())
