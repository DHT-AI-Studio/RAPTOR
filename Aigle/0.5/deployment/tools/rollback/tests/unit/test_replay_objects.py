from datetime import datetime, timedelta, timezone

from app.replay_objects import asset_gone, row_files


def test_row_files_includes_primary_and_associated():
    row = {"asset_path": "assets/x", "primary_filename": "p.jpg", "version_id": "v1",
           "associated_filenames": [["a.jpg", "v1"], "b.jpg"]}
    files = row_files(row)
    assert ("assets/x/p.jpg", "v1") in files
    assert ("assets/x/a.jpg", "v1") in files
    assert ("assets/x/b.jpg", "v1") in files


def test_row_files_without_a_primary_is_empty():
    assert row_files({"asset_path": "assets/x", "version_id": "v1"}) == []


def test_asset_gone_destroyed():
    assert asset_gone({"status": "destroyed"}, datetime.now(timezone.utc)) == "destroyed"


def test_asset_gone_expired():
    now = datetime.now(timezone.utc)
    assert asset_gone({"destroy_date": now - timedelta(days=1)}, now) == "expired"


def test_asset_gone_alive_is_none():
    assert asset_gone({"status": "active"}, datetime.now(timezone.utc)) is None

def test_row_files_skips_a_malformed_associated_filename_and_counts_it():
    from collections import Counter

    from app.replay_objects import row_files
    excluded: Counter = Counter()
    row = {"asset_path": "a", "version_id": "v1", "primary_filename": "p.wav",
           "associated_filenames": [["ok.jpg", "v1"], ["bad"], "bare.txt", [], None, "", 123, [123, "v"]]}
    files = row_files(row, excluded)
    assert ("a/p.wav", "v1") in files and ("a/ok.jpg", "v1") in files and ("a/bare.txt", "v1") in files
    # ["bad"], [], None, "", 123 and [123, "v"] are all malformed -- each counted, none guessed at
    assert excluded["malformed_filename"] == 6


def test_the_leg_lists_identity_photos_under_both_subs():
    # migrated photos keep identity/<v04sub>/; v0.5's module 04 writes new ones at identity/<v05sub>/
    from app.mapping import Mapping
    from app.rules import identity_subs
    from app.subjects import Subjects
    m = Mapping({"a": "a5", "b": "b5"}, "x")
    s = Subjects(erased=frozenset({"b5"}))
    assert identity_subs(m, s, False) == ["a", "a5"]      # b5 is erased: neither of its subs
    s = Subjects(unfinished={"a5": frozenset({"module_25"})})
    assert identity_subs(m, s, False) == ["b", "b5"]      # a5's face withdrawal is still running
    # finished too: v0.5's withdrawal leaves the photo files in its lakeFS
    s = Subjects(withdrawn={"a5": frozenset({"module_25"})})
    assert identity_subs(m, s, False) == ["b", "b5"]


def test_identity_photos_use_the_prefix_they_are_given():
    import asyncio

    from app.replay_objects import ReplayObjects

    class _Lf:
        branch = "main"

        def __init__(self):
            self.prefixes = []

        async def commit_of(self, branch):
            return "h1"

        async def ls(self, commit, prefix):
            self.prefixes.append(prefix)
            return []

    m = ReplayObjects([], ["a"], None, None, _Lf(), None, None, None, dry_run=True)
    asyncio.run(m._identity_photos(set()))
    assert set(m.src.prefixes) == {"identity/a/"}


def test_both_lakefs_classes_build_the_same_repo_url_from_one_env_value():
    # the source and target sides take the same env value -- both append /api/v1
    import asyncio

    from app.replay_objects import LakeFS, TargetLakeFS
    src = LakeFS("http://lakefs:8000", "k", "s")
    dst = TargetLakeFS("http://lakefs:8000", "k", "s")
    assert src.repo == dst.repo == "http://lakefs:8000/api/v1/repositories/asset-management"

    async def _close():
        await src.close()
        await dst.close()

    asyncio.run(_close())


def test_a_failed_precondition_stops_the_leg_with_its_reason():
    # regression: _Stop was raised but never defined, so every precondition crashed as NameError
    import asyncio

    from app.replay_objects import ReplayObjects

    class _Src:
        async def info(self):
            return {"storage_namespace": "s3://v05/repo"}

    class _Dst:
        async def info(self):
            return None

    m = ReplayObjects([], ["a"], None, None, _Src(), None, _Dst(), None, dry_run=True)
    r = asyncio.run(m.run())
    assert r.status == "stopped" and "DST_LAKEFS_NAMESPACE is not set" in r.reason


class _GraftSrc:
    branch = "main"

    def __init__(self, heads, logs):
        self.heads, self.logs = heads, logs

    async def branch_head(self, name):
        return self.heads.get(name)

    async def branch_uncommitted(self, name):
        return False

    async def log(self, ref):
        return [{"id": c, "generation": i, "committer": "x", "message": "m", "meta_range_id": "r",
                 "creation_date": 0, "parents": []} for i, c in enumerate(self.logs[ref])]


class _GraftDst:
    branch = "main"

    def __init__(self, heads, commits=()):
        self.heads, self.commits, self.calls = dict(heads), set(commits), []

    async def branch_head(self, name):
        return self.heads.get(name)

    async def commit(self, cid):
        return {"id": cid} if cid in self.commits else None

    async def create_commit_record(self, c):
        self.calls.append(("commit", c["id"]))
        self.commits.add(c["id"])
        return True

    async def create_branch(self, name, source):
        self.calls.append(("create", name))
        self.heads[name] = source

    async def fast_forward(self, name, cid):
        self.calls.append(("ff", name))
        self.heads[name] = cid

    async def branch_uncommitted(self, name):
        return name in getattr(self, "staged", ())


class _NoS3:
    async def keys(self, bucket, prefix):
        return []


def _graft(src_heads, logs, dst_heads, dst_commits=()):
    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects
    src, dst = _GraftSrc(src_heads, logs), _GraftDst(dst_heads, dst_commits)
    m = ReplayObjects([], [], Mapping({"u4": "u5"}, "x"), Subjects(), src, _NoS3(), dst, _NoS3(), dry_run=False)
    return m, src, dst


def test_a_users_post_cutover_commits_are_grafted_onto_live_v04():
    # regression: only main's heads were compared, so a user's new upload (a commit on their own
    # branch, main untouched) was never carried and the check still passed
    import asyncio
    m, _src, dst = _graft({"main": "m1", "u5": "c2"}, {"m1": ["m1"], "c2": ["c2", "c1"]},
                          {"main": "m1", "u4": "c1"}, dst_commits={"m1", "c1"})
    plan = asyncio.run(m._plan_graft())
    assert plan["branches"] == {"main": "unchanged", "u4": "fast_forward"}
    asyncio.run(m._graft(plan))
    assert dst.heads["u4"] == "c2" and ("commit", "c2") in dst.calls and m.result.refs["status"] == "grafted"


def test_a_branch_v04_lacks_is_created_from_the_v05_head():
    import asyncio
    m, _src, dst = _graft({"main": "m1", "u5": "c1"}, {"m1": ["m1"], "c1": ["c1"]}, {"main": "m1"}, {"m1"})
    plan = asyncio.run(m._plan_graft())
    assert plan["branches"]["u4"] == "create"
    asyncio.run(m._graft(plan))
    assert dst.heads["u4"] == "c1"


def test_a_diverged_v04_branch_stops_the_leg_before_anything_moves():
    import asyncio

    import pytest
    from app.replay_objects import _Stop
    m, _src, dst = _graft({"main": "m1", "u5": "c2"}, {"m1": ["m1"], "c2": ["c2", "c1"]},
                          {"main": "m1", "u4": "zz"})
    with pytest.raises(_Stop, match="diverged"):
        asyncio.run(m._plan_graft())
    assert dst.calls == []


def test_a_fresh_v04_repository_on_lakefs_first_commit_is_fast_forwarded():
    # regression: v0.4 Module 04 creates the repository at startup, so its "Repository created"
    # commit read as a divergence and the documented fresh path could not run
    import asyncio
    m, _src, dst = _graft({"main": "m1"}, {"m1": ["m1"]}, {"main": "init"})
    dst.commit = lambda cid: _const({"id": cid, "parents": [], "meta_range_id": ""} if cid == "init" else None)
    plan = asyncio.run(m._plan_graft())
    assert plan["branches"] == {"main": "fast_forward"}
    asyncio.run(m._graft(plan))
    assert dst.heads["main"] == "m1"


async def _const(v):
    return v


def test_check_lakefs_fails_when_a_planned_version_does_not_resolve():
    from app.verify import check_lakefs
    plan = {"a/x": {"md5": None, "size": 1, "paths": ["x@c2"]}}
    target = {"a/x": {"ContentLength": 1, "Metadata": {}}}
    assert check_lakefs(plan, target, "grafted").passed
    assert not check_lakefs(plan, target, "grafted", unresolved=["x@c2"]).passed


def test_a_planned_version_no_branch_reaches_is_grafted_too():
    import asyncio
    m, _src, dst = _graft({"main": "m1"}, {"m1": ["m1"], "c9": ["c9"]}, {"main": "m1"}, {"m1"})
    plan = asyncio.run(m._plan_graft())
    m.result.planned = {"a/x": {"md5": None, "size": 1, "paths": ["x@c9"]}}
    asyncio.run(m._graft(plan))
    assert ("commit", "c9") in dst.calls


def test_a_v04_branch_with_staged_changes_is_not_fast_forwarded():
    import asyncio

    import pytest
    from app.replay_objects import _Stop
    m, _src, dst = _graft({"main": "m1", "u5": "c2"}, {"m1": ["m1"], "c2": ["c2", "c1"]},
                          {"main": "m1", "u4": "c1"}, {"m1", "c1"})
    dst.staged = {"u4"}
    with pytest.raises(_Stop, match="uncommitted"):
        asyncio.run(m._plan_graft())


def test_a_seed_photo_committed_on_the_users_own_branch_is_replayed():
    # regression: only main was searched; module 04 commits seed photos to the user's branch
    import asyncio

    from app.replay_objects import ReplayObjects

    class _Lf:
        branch = "main"

        async def commit_of(self, branch):
            return {"main": "m1", "b5": "c7"}.get(branch)

        async def ls(self, commit, prefix):
            return [{"path": f"{prefix}p1.jpg"}] if commit == "c7" else []

    m = ReplayObjects([], ["b5"], None, None, _Lf(), None, None, None, dry_run=True)
    wanted = set()
    asyncio.run(m._identity_photos(wanted))
    assert wanted == {("identity/b5/p1.jpg", "c7")}


def test_a_seed_photo_deleted_before_the_head_is_not_replayed():
    # regression: every commit that ever touched identity/<sub>/ was listed, so a photo v0.5 later
    # deleted (a face withdrawal, a removed person) came back to v0.4
    import asyncio

    from app.replay_objects import ReplayObjects

    class _Lf:
        branch = "main"

        def __init__(self):
            self.listed = []

        async def commit_of(self, branch):
            return {"main": "m2", "b5": "c9"}.get(branch)

        async def ls(self, commit, prefix):
            self.listed.append(commit)
            # c7 held old.jpg; the heads no longer do
            return [{"path": f"{prefix}kept.jpg"}] if commit == "c9" else []

    m = ReplayObjects([], ["b5"], None, None, _Lf(), None, None, None, dry_run=True)
    wanted = set()
    asyncio.run(m._identity_photos(wanted))
    assert wanted == {("identity/b5/kept.jpg", "c9")}
    assert sorted(m.src.listed) == ["c9", "m2"]          # heads only, no history walk


def test_a_fresh_restore_renames_reversed_branches_and_drops_the_rest():
    # regression: the restored dump kept v0.5-sub branch names (commit_history says the v0.4 sub)
    # and brought back the branches of erased / unmapped users
    import asyncio

    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects

    class _Dst:
        branch = "main"

        def __init__(self):
            self.b = {"main": "m1", "u5": "c1", "gone5": "c2", "stray": "c3"}

        async def branches(self):
            return dict(self.b)

        async def create_branch(self, name, src):
            self.b[name] = src

        async def fast_forward(self, name, cid):
            self.b[name] = cid

        async def delete_branch(self, name):
            self.b.pop(name, None)

    class _Src:
        branch = "main"

    dst = _Dst()
    m = ReplayObjects([], [], Mapping({"u4": "u5", "g4": "gone5"}, "x"),
                      Subjects(erased=frozenset({"gone5"})), _Src(), None, dst, None, dry_run=False)
    counts = asyncio.run(m._settle_branches())
    assert dst.b == {"main": "m1", "u4": "c1"}
    assert counts == {"kept": 1, "renamed": 1, "removed": 3}


def test_a_migrated_seed_photo_on_the_renamed_branch_is_replayed():
    # regression: identity/<v0.4 sub>/ was searched on a branch named <v0.4 sub>, which v0.5 does not have
    import asyncio

    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects

    class _Lf:
        branch = "main"

        async def commit_of(self, branch):
            return {"main": "m1", "a5": "c1"}.get(branch)

        async def ls(self, commit, prefix):
            return [{"path": f"{prefix}p.jpg"}] if (commit, prefix) == ("c1", "identity/a4/") else []

    class _Dst:
        branch = "main"

    m = ReplayObjects([], ["a4", "a5"], Mapping({"a4": "a5"}, "x"), Subjects(), _Lf(), None, _Dst(), None,
                      dry_run=True)
    wanted = set()
    asyncio.run(m._identity_photos(wanted))
    assert wanted == {("identity/a4/p.jpg", "c1")}


def test_a_fresh_restore_stops_on_a_users_staged_upload():
    # regression: only main was checked; the dump would leave a user branch's staged upload behind
    import asyncio

    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects

    class _Src:
        branch = "main"

        async def info(self):
            return {"storage_namespace": "s3://b/p"}

        async def uncommitted(self):
            return False

        async def branch_uncommitted(self, name):
            return name == "u5"

    class _Dst:
        branch = "main"

        async def info(self):
            return None

    m = ReplayObjects([], [], Mapping({"u4": "u5"}, "x"), Subjects(), _Src(), None, _Dst(), None,
                      dry_run=True, dst_namespace="s3://b/v04")
    r = asyncio.run(m.run())
    assert r.status == "stopped" and "u5" in r.reason


def test_a_restore_that_died_before_settling_is_settled_on_the_rerun():
    # regression: the re-run saw the repository and only grafted; v0.5's branches stayed in v0.4
    import asyncio

    from app import replay_objects
    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects

    class _Src:
        branch = "main"

        async def info(self):
            return {"storage_namespace": "s3://v05/p"}

        async def uncommitted(self):
            return False

    class _Dst:
        branch = "main"

        def __init__(self):
            self.b = {"main": "m1", "u5": "c1", "gone5": "c2"}

        async def info(self):
            return {"storage_namespace": "s3://v04/p"}

        async def branches(self):
            return dict(self.b)

        async def create_branch(self, name, src):
            self.b[name] = src

        async def fast_forward(self, name, cid):
            self.b[name] = cid

        async def delete_branch(self, name):
            self.b.pop(name, None)

    class _S3:
        def __init__(self):
            self.objs = {("v04", "p/_rollback/restore-pending")}

        async def head(self, bucket, key):
            return {} if (bucket, key) in self.objs else None

        async def delete(self, bucket, key):
            self.objs.discard((bucket, key))

    dst, s3 = _Dst(), _S3()
    m = ReplayObjects([], [], Mapping({"u4": "u5", "g4": "gone5"}, "x"), Subjects(erased=frozenset({"gone5"})),
                      _Src(), None, dst, s3, dry_run=False)

    async def plan():
        raise replay_objects._Stop("planned")
    m._plan_graft = plan
    r = asyncio.run(m.run())
    assert r.reason == "planned" and dst.b == {"main": "m1", "u4": "c1"} and not s3.objs


def test_an_existing_v04_repository_on_v05s_namespace_and_endpoint_stops():
    # regression: only the fresh path was guarded; a graft would rewrite v0.5's own objects
    import asyncio
    from types import SimpleNamespace

    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects

    class _Repo:
        branch = "main"

        async def info(self):
            return {"storage_namespace": "s3://lakefs/repo"}

    s3 = SimpleNamespace(netloc="seaweed:8333")
    m = ReplayObjects([], [], Mapping({}, "x"), Subjects(), _Repo(), s3, _Repo(), SimpleNamespace(netloc="seaweed:8333"),
                      dry_run=True)
    r = asyncio.run(m.run())
    assert r.status == "stopped" and "rewrite v0.5" in r.reason
    m = ReplayObjects([], [], Mapping({}, "x"), Subjects(), _Repo(), s3, _Repo(), SimpleNamespace(netloc="other:8333"),
                      dry_run=True)
    assert "rewrite v0.5" not in (asyncio.run(m.run()).reason or "")


def test_a_copy_that_fails_its_checksum_is_deleted():
    # regression: it kept the expected md5 as metadata, so a re-run skipped it as unchanged
    import asyncio

    import pytest
    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects
    md5 = "0" * 32

    class _S3:
        def __init__(self):
            self.objs = {}

        async def bucket_exists(self, b):
            return True

        async def head(self, b, k):
            return self.objs.get(k)

        async def copy_to(self, other, src, dst, want_md5, pace=None):
            other.objs[dst[1]] = {"ContentLength": 3, "Metadata": {"md5": want_md5}}
            return "f" * 32, 3                       # bytes corrupted in transit

        async def delete(self, b, k):
            self.objs.pop(k, None)

    src, dst = _S3(), _S3()
    m = ReplayObjects([], [], Mapping({}, "x"), Subjects(), None, src, None, dst, dry_run=False)
    m.src_bucket, m.src_prefix, m.dst_bucket, m.dst_prefix = "s", "", "d", ""
    m.result.planned = {"data/a": {"size": 3, "md5": md5, "paths": []}}
    with pytest.raises(RuntimeError, match="checksum"):
        asyncio.run(m._copy())
    assert dst.objs == {}


def test_two_spellings_of_one_s3_endpoint_are_one_backend():
    # regression: localhost vs 127.0.0.1 read as different backends; the guard never fired
    from app.replay_objects import S3, S3Endpoint
    a = S3(S3Endpoint("http://localhost:8333", "k", "s"))
    b = S3(S3Endpoint("http://127.0.0.1:8333/", "k", "s"))
    assert a.netloc == b.netloc


def test_the_copy_waits_for_the_pace_and_stops_when_pressure_lasts():
    import asyncio

    import pytest
    from app.mapping import Mapping
    from app.pace import PaceStop
    from app.replay_objects import ReplayObjects, _Hashing
    from app.subjects import Subjects

    class _Pace:
        piece = 8 << 20

        stopped = False

        def __init__(self, stop_on):
            self.calls, self.taken, self.stop_on = 0, 0, stop_on

        def wait_clear(self):
            self.calls += 1
            if self.calls >= self.stop_on:
                raise PaceStop("memory pressure stayed high")

        def take(self, n):
            self.taken += n
            return 0.0

    class _S3:
        def __init__(self):
            self.objs, self.copied = {}, []

        async def bucket_exists(self, b):
            return True

        async def head(self, b, k):
            return self.objs.get(k)

        async def copy_to(self, other, src, dst, want_md5, pace=None):
            self.copied.append(dst[1])
            other.objs[dst[1]] = {"ContentLength": 3}
            return want_md5, 3

    planned = {f"data/{i}": {"size": 3, "md5": "0" * 32, "paths": []} for i in range(3)}
    src, dst, pace = _S3(), _S3(), _Pace(stop_on=3)
    m = ReplayObjects([], [], Mapping({}, "x"), Subjects(), None, src, None, dst, dry_run=False,
                      concurrency=1, pace=pace)
    m.src_bucket, m.src_prefix, m.dst_bucket, m.dst_prefix = "s", "", "d", ""
    m.result.planned = planned
    with pytest.raises(PaceStop):
        asyncio.run(m._copy())
    assert len(src.copied) == 2                 # the third file never started

    class _Body:
        def __init__(self, n):
            self.left = n

        def read(self, n=-1):
            k = min(self.left, 1 << 20)
            self.left -= k
            return b"x" * k

    p = _Pace(stop_on=10 ** 6)
    r = _Hashing(_Body(200 << 20), p)
    assert len(r.read(5 << 30)) == 200 << 20       # s3transfer asks for the whole part at once
    assert p.taken == 200 << 20 and p.calls == 3    # paced piece by piece, re-checked every 64 MB
    assert r.read(5 << 30) == b""


def test_a_paced_copy_uploads_in_parts_and_an_unpaced_one_in_one_put():
    import asyncio

    from app.pace import PART_SIZE, Pace
    from app.replay_objects import S3, SINGLE_PUT_LIMIT

    class _Body:
        def read(self, n=-1):
            return b""

    class _Client:
        def __init__(self):
            self.cfg = None

        def get_object(self, Bucket, Key, **kw):
            return {"Body": _Body()}

        def upload_fileobj(self, reader, b, k, ExtraArgs, Config):
            self.cfg = Config

    def run(pace):
        src, dst = S3.__new__(S3), S3.__new__(S3)
        src._s3, dst._s3 = _Client(), _Client()
        asyncio.run(src.copy_to(dst, ("s", "a"), ("d", "a"), None, pace=pace))
        return dst._s3.cfg

    paced = run(Pace(50, guard=False))
    assert paced.multipart_threshold == PART_SIZE and paced.max_concurrency == 1
    assert run(None).multipart_threshold == SINGLE_PUT_LIMIT
    assert run(Pace(0, guard=False)).multipart_threshold == SINGLE_PUT_LIMIT


def test_a_pause_mid_file_resumes_the_source_by_range():
    # regression: a guard pause held the GET open; the source dropped it and the copy failed
    import hashlib

    from app.replay_objects import _Hashing

    data = bytes(range(256)) * (1 << 20)            # 256 MB
    now = [0.0]

    class _Body:
        def __init__(self, at):
            self.at, self.closed = at, False

        def read(self, n=-1):
            k = min(n, len(data) - self.at)
            out = data[self.at:self.at + k]
            self.at += k
            return out

        def close(self):
            self.closed = True

    class _Pace:
        piece = 8 << 20

        def __init__(self):
            self.calls = 0

        def take(self, n):
            return 0.0

        def wait_clear(self):
            self.calls += 1
            if self.calls in (2, 4):                # paused 30 s at 128 MB, and at the very end
                now[0] += 30
            return self.calls in (2, 4)

    opened = []

    def reopen(offset):
        opened.append(offset)
        return _Body(offset)

    first = _Body(0)
    r = _Hashing(first, _Pace(), reopen=reopen, total=len(data), clock=lambda: now[0])
    got = r.read(5 << 30)
    assert got == data and r.md5.hexdigest() == hashlib.md5(data).hexdigest()
    assert opened == [128 << 20] and first.closed    # no range past the end after the last pause
    assert r.read(5 << 30) == b"" and opened == [128 << 20]


def test_pacing_off_reads_in_one_call_and_on_caps_the_part_queue():
    import asyncio

    from app.pace import Pace
    from app.replay_objects import S3

    class _Body:
        def __init__(self):
            self.reads = 0

        def read(self, n=-1):
            self.reads += 1
            return b""

    class _Client:
        def __init__(self):
            self.cfg, self.body = None, _Body()

        def get_object(self, Bucket, Key, **kw):
            return {"Body": self.body, "ContentLength": 0}

        def upload_fileobj(self, reader, b, k, ExtraArgs, Config):
            self.cfg, self.reader = Config, reader
            reader.read(5 << 30)

    def run(pace):
        src, dst = S3.__new__(S3), S3.__new__(S3)
        src._s3, dst._s3 = _Client(), _Client()
        asyncio.run(src.copy_to(dst, ("s", "a"), ("d", "a"), None, pace=pace))
        return dst._s3

    off = run(Pace(0, guard=False))
    assert off.reader.pace is None
    on = run(Pace(50, guard=False))
    assert on.cfg.max_in_memory_upload_chunks == 1 and on.reader.pace is not None


def test_any_idle_gap_reopens_the_source():
    # a rate-cap sleep, or s3transfer waiting on a slow part upload between reads
    from app.pace import STALE_AFTER
    from app.replay_objects import _Hashing

    now = [0.0]

    class _Body:
        def __init__(self, left):
            self.left = left

        def read(self, n=-1):
            k = min(n, self.left)
            self.left -= k
            return b"x" * k

    class _Pace:
        piece = 8 << 20

        def take(self, n):
            return 0.0

        def wait_clear(self):
            return False

    opened = []
    total = 32 << 20
    r = _Hashing(_Body(total), _Pace(), reopen=lambda at: opened.append(at) or _Body(total - at), total=total,
                 clock=lambda: now[0])
    assert len(r.read(16 << 20)) == 16 << 20 and opened == []
    now[0] += STALE_AFTER + 1                         # the part upload took this long
    assert len(r.read(16 << 20)) == 16 << 20 and opened == [16 << 20]


def test_a_reopen_whose_range_the_source_ignores_is_refused():
    import asyncio

    import pytest
    from app.pace import Pace
    from app.replay_objects import S3

    class _Body:
        def read(self, n=-1):
            return b""

        def close(self):
            pass

    class _Client:
        def get_object(self, Bucket, Key, Range=None):
            return {"Body": _Body(), "ContentLength": 10, "ResponseMetadata": {"HTTPStatusCode": 200}}

        def upload_fileobj(self, reader, b, k, ExtraArgs, Config):
            reader._reopen(5)

    src, dst = S3.__new__(S3), S3.__new__(S3)
    src._s3, dst._s3 = _Client(), _Client()
    with pytest.raises(RuntimeError, match="ignored the range"):
        asyncio.run(src.copy_to(dst, ("s", "a"), ("d", "a"), None, pace=Pace(50, guard=False)))


def test_a_short_metadata_copy_is_deleted_and_fails():
    import asyncio

    import pytest
    from app.mapping import Mapping
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects

    class _S3:
        def __init__(self):
            self.objs = {"_lakefs/r1": 1}

        async def copy_to(self, other, src, dst, want_md5, pace=None):
            other.objs[dst[1]] = 1
            return "", 5                             # short

        async def delete(self, b, k):
            self.objs.pop(k, None)

    src, dst = _S3(), _S3()
    dst.objs = {}
    m = ReplayObjects([], [], Mapping({}, "x"), Subjects(), None, src, None, dst, dry_run=False)
    m.src_bucket, m.src_prefix, m.dst_bucket, m.dst_prefix = "s", "", "d", ""
    with pytest.raises(RuntimeError, match="the source lists 9"):
        asyncio.run(m._copy_meta("_lakefs/r1", "_lakefs/r1", 9))
    assert dst.objs == {}


def test_paced_parts_and_pieces_are_sized_to_fit():
    import asyncio

    from app.pace import PART_SIZE, Pace
    from app.replay_objects import MAX_PARTS, S3

    class _Body:
        def read(self, n=-1):
            return b""

    class _Client:
        def __init__(self, size):
            self.size, self.cfg = size, None

        def get_object(self, Bucket, Key, **kw):
            return {"Body": _Body(), "ContentLength": self.size}

        def upload_fileobj(self, reader, b, k, ExtraArgs, Config):
            self.cfg = Config

    def part(size):
        src, dst = S3.__new__(S3), S3.__new__(S3)
        src._s3, dst._s3 = _Client(size), _Client(size)
        asyncio.run(src.copy_to(dst, ("s", "a"), ("d", "a"), None, pace=Pace(50, guard=False)))
        return dst._s3.cfg.multipart_chunksize

    assert part(1 << 30) == PART_SIZE
    big = 200 << 30
    assert part(big) * MAX_PARTS >= big
    assert Pace(50, guard=False).piece == 8 << 20
    assert Pace(1, guard=False).piece == 2 << 20       # ~2 s of the cap per piece
    assert Pace(4, guard=False, concurrency=4).piece == 2 << 20     # of one thread's share
    assert Pace(0.01, guard=False).piece == 64 << 10


def test_after_a_pressure_stop_no_file_touches_the_target_and_the_stop_is_the_reason():
    import asyncio

    import pytest
    from app.mapping import Mapping
    from app.pace import Pace, PaceStop
    from app.replay_objects import ReplayObjects
    from app.subjects import Subjects

    class _S3:
        def __init__(self):
            self.heads = 0

        async def bucket_exists(self, b):
            return True

        async def head(self, b, k):
            self.heads += 1

        async def copy_to(self, other, src, dst, want_md5, pace=None):
            if dst[1] == "a":
                raise RuntimeError("a: unrelated failure")
            raise PaceStop("memory pressure stayed high")

    pace = Pace(guard=False)
    pace._stopped = None
    src, dst = _S3(), _S3()
    m = ReplayObjects([], [], Mapping({}, "x"), Subjects(), None, src, None, dst, dry_run=False,
                      concurrency=1, pace=pace)
    m.src_bucket, m.src_prefix, m.dst_bucket, m.dst_prefix = "s", "", "d", ""
    m.result.planned = {k: {"size": 3, "md5": "0" * 32, "paths": []} for k in ("a", "b", "c", "d")}
    orig = src.copy_to

    async def copy_to(*a, **kw):
        try:
            return await orig(*a, **kw)
        except PaceStop as e:
            pace._stopped = str(e)
            raise
    src.copy_to = copy_to
    with pytest.raises(PaceStop):
        asyncio.run(m._copy())
    assert dst.heads == 2                       # c and d never sent a HEAD


def _resolver(physical, *, dry_run=False, accept=False):
    from app.replay_objects import ReplayObjects

    class _Src:
        async def stat(self, version, path):
            return {"physical_address": f"s3://b/r/data/{path}", "checksum": "c", "size_bytes": 1}

    class _S3:
        async def keys(self, bucket, prefix):
            return [(f"r/{k}", 1) for k in physical]

        async def head(self, bucket, key):
            return {"ContentLength": 1} if key[len("r/"):] in physical else None

    m = ReplayObjects([], [], None, None, _Src(), _S3(), None, None, dry_run=dry_run, accept_missing=accept)
    m.src_bucket, m.src_prefix = "b", "r/"
    return m


def test_an_entry_whose_object_v05_lost_is_left_out_and_stops_the_real_run():
    # regression: lakeFS listed three photos its storage no longer had (it served 410), and the real
    # run failed on NoSuchKey after 28 GB were copied, with the history not grafted
    import asyncio

    import pytest
    from app.replay_objects import _Stop
    m = _resolver({"data/ok"})
    asyncio.run(m._resolve({("ok", "c1abcdef0123456"), ("lost", "c1abcdef0123456")}))
    assert set(m.result.planned) == {"data/ok"}
    assert m.result.gone_in_source == ["lost@c1abcdef0123"]
    with pytest.raises(_Stop, match="--accept-missing-in-source"):
        m._gate_missing()


def test_a_dry_run_lists_a_lost_object_without_stopping():
    import asyncio
    m = _resolver(set(), dry_run=True)
    asyncio.run(m._resolve({("lost", "c1")}))
    m._gate_missing()
    d = m.result.as_dict()
    assert d["gone_in_source"] == ["lost@c1"] and d["_missing_in_source"] == ["no-object\tlost@c1"]


def test_accepting_lost_objects_rolls_back_the_rest():
    import asyncio
    m = _resolver({"data/ok"}, accept=True)
    asyncio.run(m._resolve({("ok", "c1"), ("lost", "c1")}))
    m._gate_missing()
    assert m.result.accepted_missing and set(m.result.planned) == {"data/ok"}


def test_a_missing_lakefs_entry_stops_the_real_run_before_any_copy():
    import asyncio

    import pytest
    from app.replay_objects import _Stop
    m = _resolver({"data/ok"})

    async def stat(version, path):
        return None
    m.src.stat = stat
    asyncio.run(m._resolve({("gone", "c1")}))
    assert m.result.missing_in_source == ["gone@c1"]
    with pytest.raises(_Stop):
        m._gate_missing()
