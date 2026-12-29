"""Module 04 object rules against an in-memory lakeFS and S3; tests/integration/test_objects.py runs them for real."""
import hashlib
import io
from datetime import datetime, timedelta, timezone

import pytest
from app import objects
from app.logs import Log
from app.mapping import Mapping
from app.postgres import TABLES, TableMigration
from app.subjects import Subjects

NOW = datetime(2026, 10, 29, tzinfo=timezone.utc)
M = Mapping({"a": "a5", "b": "b5", "c": "c5", "d": "d5"}, "x")
S = Subjects(erased=frozenset({"c"}), restricted=frozenset({"d"}))
SPEC = next(s for s in TABLES if s.table == "commit_history")


def md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


class FakeS3:
    def __init__(self):
        self.objects: dict[tuple[str, str], tuple[bytes, dict]] = {}
        self.buckets = {"lakefs"}

    async def head(self, bucket, key):
        if (bucket, key) not in self.objects:
            return None
        data, meta = self.objects[(bucket, key)]
        return {"ContentLength": len(data), "ETag": f'"{md5(data)}"', "Metadata": meta}

    async def keys(self, bucket, prefix):
        return [(k, len(d)) for (b, k), (d, _) in self.objects.items() if b == bucket and k.startswith(prefix)]

    async def bucket_exists(self, bucket):
        return bucket in self.buckets

    async def copy_to(self, other, src, dst, checksum):
        data = self.objects[src][0]
        other.objects[dst] = (data, {"md5": checksum} if checksum else {})
        return md5(data), len(data)


class FakeLakeFS:
    """A repository at s3://lakefs: path@version -> data/<name>."""

    def __init__(self, s3: FakeS3, exists=True):
        self.s3, self.exists = s3, exists
        self.entries: dict[tuple[str, str], str] = {}        # (version, path) -> key
        self.photo_commits: dict[str, list[str]] = {}
        self.dirty, self.head_id, self.restored = False, "c-head", None

    def add(self, path: str, version: str, data: bytes) -> None:
        key = f"data/{hashlib.sha256(data).hexdigest()[:12]}"
        self.s3.objects[("lakefs", key)] = (data, {})
        self.entries[(version, path)] = key

    async def info(self):
        return {"storage_namespace": "s3://lakefs"} if self.exists else None

    async def stat(self, ref, path):
        key = self.entries.get((ref, path))
        if key is None:
            return None
        data = self.s3.objects[("lakefs", key)][0]
        return {"physical_address": f"s3://lakefs/{key}", "checksum": md5(data), "size_bytes": len(data)}

    async def commits_touching(self, prefix):
        return self.photo_commits.get(prefix, [])

    async def ls(self, ref, prefix):
        return [{"path": p} for (v, p) in self.entries if v == ref and p.startswith(prefix)]

    async def uncommitted(self):
        return self.dirty

    async def head(self):
        return self.head_id if self.exists else None

    async def dump_refs(self):
        return {"commits_meta_range_id": "x"}

    async def create_bare(self, namespace):
        self.exists = True

    async def restore_refs(self, refs):
        self.restored = refs

    # --graft-refs: a commit DAG and branches
    commits: dict
    branches: dict

    def dag(self, *commits):
        self.commits = getattr(self, "commits", {})
        for cid, parents, gen in commits:
            self.commits[cid] = {"id": cid, "parents": list(parents), "committer": "admin", "message": cid,
                                 "meta_range_id": f"mr-{cid}", "creation_date": 1, "metadata": {}, "generation": gen}

    async def branch(self, name):
        return getattr(self, "branches", {}).get(name)

    async def branch_uncommitted(self, name):
        return self.dirty

    async def log(self, ref):
        out, todo = [], [ref]
        while todo:
            c = self.commits[todo.pop()]
            if c not in out:
                out.append(c)
                todo += c["parents"]
        return out

    async def commit(self, cid):
        return getattr(self, "commits", {}).get(cid)

    async def create_commit_record(self, c):
        assert all(p in self.commits for p in c["parents"]), "parents first"
        if c["id"] in self.commits:
            return False
        self.commits[c["id"]] = dict(c)
        self.written = getattr(self, "written", []) + [c["id"]]
        return True

    async def create_branch(self, name, source):
        assert source in self.commits
        self.branches = {**getattr(self, "branches", {}), name: source}


def _row(path, branch, status="active", version="v1", assoc=None, destroy=None):
    return {"asset_path": path, "primary_filename": "f.bin", "version_id": version, "branch": branch,
            "status": status, "associated_filenames": assoc or [], "destroy_date": destroy}


def _setup():
    src_s3, dst_s3 = FakeS3(), FakeS3()
    src = FakeLakeFS(src_s3)
    rows = [_row("a1", "a", assoc=[["face.jpg", "v2"]]), _row("a2", "a", status="destroyed"),
            _row("a3", "a", destroy=NOW - timedelta(days=1)), _row("b1", "b"), _row("d1", "d"), _row("z1", "z")]
    for r in rows:
        src.add(f"{r['asset_path']}/f.bin", "v1", r["asset_path"].encode())
    src.add("a1/face.jpg", "v2", b"face")
    src.add("identity/a/i1.jpg", "p1", b"photo-1")
    src.add("identity/a/i1.jpg", "p2", b"photo-2")
    src.photo_commits["identity/a/"] = ["p1", "p2"]
    src.add("c1/f.bin", "v1", b"erased user's file, no row")
    return rows, src, src_s3, FakeLakeFS(dst_s3, exists=False), dst_s3


async def _run(rows, src, src_s3, dst, dst_s3, dry_run=False, refs=False, users=("a", "b"), graft=False):
    planner = TableMigration(SPEC, None, None, M, S, log=Log("r", stream=io.StringIO()), run_id="r", dry_run=True)
    planner.now = NOW
    m = objects.ObjectsMigration(rows, list(users), planner.plan_row, src, src_s3, dst, dst_s3,
                                 log=Log("r", stream=io.StringIO()), dry_run=dry_run, restore_refs=refs,
                                 graft_refs=graft, branch_names={u: M.target(u) for u in users})
    return await m.run()


async def test_only_files_of_migrated_live_assets_and_photos_are_copied():
    rows, src, src_s3, dst, dst_s3 = _setup()
    r = await _run(rows, src, src_s3, dst, dst_s3)
    assert r.status == "done" and r.files == 5 and r.migrated == 5    # a1 + face, b1, two photo versions
    assert r.excluded == {"destroyed": 1, "expired": 1, "restricted": 1} and r.stopped_users == {"z": 1}
    copied = {d for (_, _), (d, _) in dst_s3.objects.items()}
    assert copied == {b"a1", b"face", b"b1", b"photo-1", b"photo-2"}
    assert r.unattributed == 5                                    # a2, a3, d1, z1, carol's
    assert all(meta["md5"] == md5(data) for data, meta in dst_s3.objects.values())


async def test_a_dry_run_copies_nothing_and_a_rerun_copies_nothing_twice():
    rows, src, src_s3, dst, dst_s3 = _setup()
    dry = await _run(rows, src, src_s3, dst, dst_s3, dry_run=True)
    assert dry.migrated == 5 and dst_s3.objects == {}
    await _run(rows, src, src_s3, dst, dst_s3)
    again = await _run(rows, src, src_s3, dst, dst_s3)
    assert (again.migrated, again.unchanged) == (0, 5)


async def test_a_copy_that_does_not_match_the_checksum_fails():
    rows, src, src_s3, dst, dst_s3 = _setup()

    async def corrupt(other, s, d, checksum):
        other.objects[d] = (b"garbage", {})
        return md5(b"garbage"), 7
    src_s3.copy_to = corrupt
    r = await _run(rows, src, src_s3, dst, dst_s3)
    assert r.status == "failed" and "checksum" in r.reason


async def test_a_file_missing_in_the_source_is_reported():
    rows, src, src_s3, dst, dst_s3 = _setup()
    del src.entries[("v2", "a1/face.jpg")]
    r = await _run(rows, src, src_s3, dst, dst_s3)
    assert r.missing_in_source == ["a1/face.jpg@v2"]


async def test_history_is_restored_once_and_only_from_a_clean_branch():
    rows, src, src_s3, dst, dst_s3 = _setup()
    src.dirty = True
    r = await _run(rows, src, src_s3, dst, dst_s3, refs=True)
    assert r.status == "stopped" and "uncommitted" in r.reason and dst.restored is None
    src.dirty = False
    r = await _run(rows, src, src_s3, dst, dst_s3, refs=True)
    assert r.refs["status"] == "restored" and dst.restored == {"commits_meta_range_id": "x"}
    dst.head_id = src.head_id
    assert (await _run(rows, src, src_s3, dst, dst_s3, refs=True)).refs["status"] == "unchanged"
    dst.head_id = "other"
    r = await _run(rows, src, src_s3, dst, dst_s3, refs=True)
    assert r.status == "stopped" and "another history" in r.reason


async def test_a_missing_target_bucket_stops_before_copying():
    rows, src, src_s3, dst, dst_s3 = _setup()
    dst_s3.buckets = set()
    r = await _run(rows, src, src_s3, dst, dst_s3)
    assert r.status == "stopped" and dst_s3.objects == {}


async def test_a_dry_run_against_a_missing_target_bucket_stops_too():
    rows, src, src_s3, dst, dst_s3 = _setup()
    dst_s3.buckets = set()
    r = await _run(rows, src, src_s3, dst, dst_s3, dry_run=True)
    assert r.status == "stopped" and "does not exist" in r.reason


async def test_a_lakefs_task_that_never_finishes_fails_after_its_deadline(monkeypatch):
    import httpx
    lf = objects.LakeFS(objects.LakeFSEndpoint("http://lakefs.invalid", "k", "s"), task_timeout=0.05)

    async def never_done(url, **params):
        return {"done": False}

    monkeypatch.setattr(lf, "_get", never_done)
    try:
        with pytest.raises(RuntimeError, match="not done after"):
            await lf._task("http://lakefs.invalid/x/dump", httpx.Response(201, json={"id": "t1"}))
    finally:
        await lf.close()


@pytest.mark.parametrize("row, files", [
    ({"asset_path": "x", "primary_filename": "p", "version_id": "v", "associated_filenames": '[["a", "w"], ["b", null]]'},
     [("x/p", "v"), ("x/a", "w"), ("x/b", "v")]),
    ({"asset_path": "x", "primary_filename": "p", "version_id": "v", "associated_filenames": None}, [("x/p", "v")]),
])
def test_row_files_follow_module_04(row, files):
    assert objects.row_files(row) == files


def test_namespace_and_retention_helpers():
    assert objects.split_namespace("s3://lakefs") == ("lakefs", "")
    assert objects.split_namespace("s3://b/some/prefix/") == ("b", "some/prefix/")
    assert objects.asset_gone({"status": "destroyed"}, NOW) == "destroyed"
    assert objects.asset_gone({"status": "archived", "destroy_date": NOW - timedelta(seconds=1)}, NOW) == "expired"
    assert objects.asset_gone({"status": "archived", "destroy_date": NOW + timedelta(days=1)}, NOW) is None


def test_content_matches_only_by_its_md5_or_an_md5_etag():
    want = {"size": 3, "md5": md5(b"abc")}
    assert objects._same_content({"ContentLength": 3, "Metadata": {"md5": md5(b"abc")}}, want)
    assert objects._same_content({"ContentLength": 3, "ETag": f'"{md5(b"abc")}"'}, want)
    assert not objects._same_content({"ContentLength": 3, "ETag": '"0123-2"'}, want)   # no MD5 to compare: unknown
    assert not objects._same_content({"ContentLength": 3, "Metadata": {"md5": md5(b"xyz")}}, want)
    assert not objects._same_content({"ContentLength": 4, "Metadata": {"md5": md5(b"abc")}}, want)
    assert not objects._same_content(None, want)
    no_checksum = {"size": 3, "md5": None}                 # lakeFS gave none: only the size can be compared
    assert objects._same_content({"ContentLength": 3}, no_checksum)
    assert not objects._same_content({"ContentLength": 4}, no_checksum)
    assert not objects._same_content({"ContentLength": 3, "Metadata": {"md5": md5(b"xyz")}}, no_checksum)


async def test_an_unknown_plan_action_moves_nothing():
    rows, src, src_s3, dst, dst_s3 = _setup()
    m = objects.ObjectsMigration(rows, ["a", "b"], lambda row: ("copy", None), src, src_s3, dst, dst_s3,
                                 log=Log("r", stream=io.StringIO()), dry_run=False, restore_refs=False)
    r = await m.run()
    assert r.status == "stopped" and "unknown plan action" in r.reason and dst_s3.objects == {}


def _graft_setup():
    """Source: root -> v1 (files) -> v2 (a's face) on a's branch, p1 -> p2 (photos) on main, b has no branch.
    Target: a repository in use, with its own root, branch and files."""
    rows, src, src_s3, dst, dst_s3 = _setup()
    src.dag(("root", [], 1), ("v1", ["root"], 2), ("v2", ["v1"], 3), ("p1", ["root"], 2), ("p2", ["p1"], 3))
    src.branches = {"a": "v2", "main": "p2"}
    src_s3.objects[("lakefs", "_lakefs/mr-v2")] = (b"metarange", {})
    src_s3.objects[("lakefs", "_lakefs/dummy")] = (b"source dummy", {})
    dst.exists = True
    dst.dag(("own-root", [], 1), ("own-1", ["own-root"], 2))
    dst.branches = {"main": "own-root", "someone": "own-1"}
    dst_s3.objects[("lakefs", "_lakefs/dummy")] = (b"target dummy", {})
    dst_s3.objects[("lakefs", "data/someone")] = (b"someone else's file", {})
    return rows, src, src_s3, dst, dst_s3


async def test_graft_writes_the_history_into_a_repository_in_use_and_keeps_its_own():
    rows, src, src_s3, dst, dst_s3 = _graft_setup()
    r = await _run(rows, src, src_s3, dst, dst_s3, graft=True)
    assert r.status == "done", r.reason
    assert r.refs["status"] == "grafted" and r.refs["branches"] == {"a5": "created"}
    assert set(dst.written) == {"root", "v1", "v2", "p1", "p2"} and dst.branches["a5"] == "v2"
    assert dst.branches["main"] == "own-root" and dst.branches["someone"] == "own-1"     # the target's own
    assert dst_s3.objects[("lakefs", "_lakefs/dummy")][0] == b"target dummy"            # never overwritten
    assert ("lakefs", "_lakefs/mr-v2") in dst_s3.objects
    assert dst_s3.objects[("lakefs", "data/someone")][0] == b"someone else's file"
    again = await _run(rows, src, src_s3, dst, dst_s3, graft=True)
    assert again.refs["status"] == "unchanged" and again.refs["branches"] == {"a5": "unchanged"}


async def test_a_graft_dry_run_plans_and_writes_nothing():
    rows, src, src_s3, dst, dst_s3 = _graft_setup()
    r = await _run(rows, src, src_s3, dst, dst_s3, graft=True, dry_run=True)
    assert r.refs["status"] == "planned" and r.refs["commits_new"] == 5 and r.refs["metadata_objects"] == 1
    assert not hasattr(dst, "written") and "a5" not in dst.branches and ("lakefs", "_lakefs/mr-v2") not in dst_s3.objects


async def test_a_graft_never_moves_an_existing_target_branch():
    rows, src, src_s3, dst, dst_s3 = _graft_setup()
    dst.branches["a5"] = "own-1"
    r = await _run(rows, src, src_s3, dst, dst_s3, graft=True)
    assert r.status == "stopped" and "a5 exists at another commit" in r.reason and not hasattr(dst, "written")


async def test_a_graft_needs_the_target_repository_and_a_clean_source_branch():
    rows, src, src_s3, dst, dst_s3 = _graft_setup()
    dst.exists = False
    r = await _run(rows, src, src_s3, dst, dst_s3, graft=True)
    assert r.status == "stopped" and "--restore-refs" in r.reason
    rows, src, src_s3, dst, dst_s3 = _graft_setup()
    src.dirty = True
    r = await _run(rows, src, src_s3, dst, dst_s3, graft=True)
    assert r.status == "stopped" and "uncommitted" in r.reason and not hasattr(dst, "written")


def test_restore_and_graft_are_alternatives():
    with pytest.raises(ValueError):
        objects.ObjectsMigration([], [], None, None, None, None, None, log=Log("r", stream=io.StringIO()),
                                 dry_run=True, restore_refs=True, graft_refs=True)


async def test_reconcile_counts_only_source_objects_as_unexpected():
    rows, src, src_s3, dst, dst_s3 = _graft_setup()
    plan = await _run(rows, src, src_s3, dst, dst_s3, graft=True)
    source_keys = {k[0][1] for k in src_s3.objects.items() if k[0][1].startswith("data/")}
    entry = await objects.reconcile(dst, dst_s3, plan, "s3://lakefs", source_keys)
    assert entry["unexpected_in_target"] == 0                     # data/someone is the target's own
    dst_s3.objects[("lakefs", next(k for k in source_keys if k not in plan.planned))] = (b"x", {})
    assert (await objects.reconcile(dst, dst_s3, plan, "s3://lakefs", source_keys))["unexpected_in_target"] == 1
