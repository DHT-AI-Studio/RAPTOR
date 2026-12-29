"""Module 04 files: the LakeFS repository (one, `asset-management`, branch `main`) and its objects.

Every asset's version_id is the LakeFS commit that wrote it, and Module 25, the face pipeline and the
asset tables all hold version_ids. Re-uploading the files into v0.5 would give them new commit ids and
break every one of those references. So the repository moves with its history:

1. objects (any time, repeatable): the data objects the migration may carry are copied, byte for byte,
   from v0.4's S3 (SeaweedFS) to v0.5's, at the same place in the storage namespace. Which ones:
   - each commit_history row whose owner is migrated and whose asset is not destroyed or past its
     destroy_date: its primary file and associated files (each at its own version);
   - each migrated user's identity photos (identity/<user>/...), every version ever committed.
   Nothing else: objects of erased users (GD-1 deletes their rows, so their files are unattributed),
   of destroyed or expired assets, of unmapped users, or nobody's at all, are not copied. Reading them
   on v0.5 answers 410 "No data" (checked on lakeFS 1.65).
2. history (once, in the freeze, --restore-refs): lakeFS refs dump on v0.4, the repository metadata
   (_lakefs/) copied, a bare repository created on v0.5 and the refs restored into it. Commit ids stay
   the same (checked: both commits of a test repository kept their ids; physical addresses resolve
   against the new namespace). The history keeps the paths and file names of objects that were not
   copied, including erased users' -- as on v0.4 (GDPR inventory lakefs_metadata, a known limitation).
   Or (--graft-refs) into a v0.5 repository that is already in use, which a restore refuses (lakeFS restores
   only into a bare repository): the commits behind the migrated files and the migrated users' branches are
   written into it one by one with lakeFS's CreateCommitRecord, under their own ids (lakeFS recomputes each id
   from the commit's content and parents and refuses a mismatch), after the range files they need. The target's
   own commits, branches and files are not touched. Same limitation: the ranges carry other users' paths.

Copies are checked against LakeFS's checksum (MD5 for single-part objects) and carry it as object
metadata (x-amz-meta-md5), so a re-run skips what is already there.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from app.checksum import digest, record_hash
from app.logs import Log, outcome_level

_MD5 = re.compile(r"^[0-9a-f]{32}$")
SINGLE_PUT_LIMIT = 5 * 1024 ** 3                  # below this one PUT, so the ETag is the MD5


def _same_content(have: dict[str, Any] | None, want: dict[str, Any]) -> bool:
    """A target object holds the planned bytes: same size, and the MD5 this tool stored with it, or an ETag
    that is that MD5 (a single-part upload). A source entry lakeFS gives no checksum is compared by size, and a
    target carrying an MD5 then was not written from it (this tool stores one only when the source has one)."""
    have_md5 = (have or {}).get("Metadata", {}).get("md5")
    if have is None or have.get("ContentLength") != want["size"]:
        return False
    if not want["md5"]:
        return not have_md5
    if have_md5 == want["md5"]:
        return True
    return bool(_MD5.match(want["md5"])) and have.get("ETag", "").strip('"') == want["md5"]


@dataclass(frozen=True)
class LakeFSEndpoint:
    url: str
    access_key: str
    secret_key: str
    repository: str = "asset-management"
    branch: str = "main"


@dataclass(frozen=True)
class S3Endpoint:
    url: str
    access_key: str
    secret_key: str


class LakeFS:
    def __init__(self, ep: LakeFSEndpoint, timeout: float = 120.0, task_timeout: float = 1800.0):
        self.ep = ep
        self.task_timeout = task_timeout          # a whole dump/restore task, not one request
        self.api = f"{ep.url.rstrip('/')}/api/v1"
        self.repo = f"{self.api}/repositories/{ep.repository}"
        self._http = httpx.AsyncClient(auth=(ep.access_key, ep.secret_key), timeout=timeout)

    async def close(self) -> None:
        await self._http.aclose()

    async def _get(self, url: str, **params: Any) -> Any:
        r = await self._http.get(url, params=params)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    async def info(self) -> dict[str, Any] | None:
        return await self._get(self.repo)

    async def stat(self, ref: str, path: str) -> dict[str, Any] | None:
        return await self._get(f"{self.repo}/refs/{ref}/objects/stat", path=path)

    async def _pages(self, url: str, **params: Any):
        after = ""
        while True:
            page = await self._get(url, after=after, amount=1000, **params)
            if page is None:
                return
            for item in page.get("results", []):
                yield item
            if not page.get("pagination", {}).get("has_more"):
                return
            after = page["pagination"]["next_offset"]

    async def commits_touching(self, prefix: str) -> list[str]:
        return [c["id"] async for c in self._pages(f"{self.repo}/refs/{self.ep.branch}/commits", prefixes=prefix)]

    async def ls(self, ref: str, prefix: str) -> list[dict[str, Any]]:
        return [o async for o in self._pages(f"{self.repo}/refs/{ref}/objects/ls", prefix=prefix)]

    async def head(self) -> str | None:
        b = await self._get(f"{self.repo}/branches/{self.ep.branch}")
        return b["commit_id"] if b else None

    async def uncommitted(self) -> bool:
        page = await self._get(f"{self.repo}/branches/{self.ep.branch}/diff", amount=1)
        return bool(page and page.get("results"))

    async def _task(self, url: str, submit: httpx.Response) -> dict[str, Any]:
        if submit.status_code >= 400:
            raise RuntimeError(f"lakeFS {url.rsplit('/', 1)[-1]} -> HTTP {submit.status_code}: {submit.text[:200]}")
        task = submit.json()["id"]
        deadline = asyncio.get_running_loop().time() + self.task_timeout
        while True:
            status = await self._get(url, task_id=task)
            if status.get("done"):
                if status.get("error"):
                    raise RuntimeError(f"lakeFS {url.rsplit('/', 1)[-1]} failed: {status['error']}")
                return status
            if asyncio.get_running_loop().time() >= deadline:   # a lost task would otherwise block this run
                raise RuntimeError(f"lakeFS {url.rsplit('/', 1)[-1]} task {task} not done after "
                                   f"{self.task_timeout:.0f}s")
            await asyncio.sleep(0.5)

    async def dump_refs(self) -> dict[str, str]:
        return (await self._task(f"{self.repo}/dump", await self._http.post(f"{self.repo}/dump")))["refs"]

    async def create_bare(self, namespace: str) -> None:
        r = await self._http.post(f"{self.api}/repositories", params={"bare": "true"},
                                  json={"name": self.ep.repository, "storage_namespace": namespace,
                                        "default_branch": self.ep.branch})
        if r.status_code >= 400:
            raise RuntimeError(f"lakeFS create repository -> HTTP {r.status_code}: {r.text[:200]}")

    async def restore_refs(self, refs: dict[str, str]) -> None:
        await self._task(f"{self.repo}/restore", await self._http.post(f"{self.repo}/restore", json=refs))

    async def branch(self, name: str) -> str | None:
        b = await self._get(f"{self.repo}/branches/{name}")
        return b["commit_id"] if b else None

    async def log(self, ref: str) -> list[dict[str, Any]]:
        """ref and every commit it descends from."""
        return [c async for c in self._pages(f"{self.repo}/refs/{ref}/commits")]

    async def commit(self, commit_id: str) -> dict[str, Any] | None:
        return await self._get(f"{self.repo}/commits/{commit_id}")

    async def branch_uncommitted(self, name: str) -> bool:
        page = await self._get(f"{self.repo}/branches/{name}/diff", amount=1)
        return bool(page and page.get("results"))

    async def create_commit_record(self, c: dict[str, Any]) -> bool:
        """Write a commit under its own id (lakeFS checks the id against the content). False: already there."""
        body = {"commit_id": c["id"], "version": c.get("version") or 0, "committer": c["committer"],
                "message": c["message"], "metarange_id": c["meta_range_id"], "creation_date": c["creation_date"],
                "parents": c["parents"], "metadata": c.get("metadata") or {}, "generation": c["generation"]}
        r = await self._http.post(f"{self.repo}/commits", json=body)
        if r.status_code == 409:
            return False
        if r.status_code >= 400:
            raise RuntimeError(f"lakeFS create commit record {c['id'][:12]} -> HTTP {r.status_code}: {r.text[:200]}")
        return True

    async def create_branch(self, name: str, source: str) -> None:
        r = await self._http.post(f"{self.repo}/branches", json={"name": name, "source": source})
        if r.status_code >= 400:
            raise RuntimeError(f"lakeFS create branch {name} -> HTTP {r.status_code}: {r.text[:200]}")


class S3:
    """boto3 in a worker thread: it is synchronous, and these are large sequential transfers."""

    def __init__(self, ep: S3Endpoint, timeout: float = 120.0):
        import boto3
        from botocore.config import Config
        self._s3 = boto3.client("s3", endpoint_url=ep.url, aws_access_key_id=ep.access_key,
                                aws_secret_access_key=ep.secret_key, region_name="us-east-1",
                                config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5},
                                              connect_timeout=timeout, read_timeout=timeout))

    async def head(self, bucket: str, key: str) -> dict[str, Any] | None:
        def go():
            try:
                return self._s3.head_object(Bucket=bucket, Key=key)
            except self._s3.exceptions.ClientError as e:
                if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                    return None
                raise
        return await asyncio.to_thread(go)

    async def keys(self, bucket: str, prefix: str) -> list[tuple[str, int]]:
        def go():
            out = []
            for page in self._s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
                out += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
            return out
        return await asyncio.to_thread(go)

    async def bucket_exists(self, bucket: str) -> bool:
        def go():
            try:
                self._s3.head_bucket(Bucket=bucket)
                return True
            except self._s3.exceptions.ClientError:
                return False
        return await asyncio.to_thread(go)

    async def copy_to(self, other: S3, src: tuple[str, str], dst: tuple[str, str], md5: str | None) -> tuple[str, int]:
        """Stream src -> dst; returns (md5 of the bytes, size). The MD5 goes along as metadata."""
        from boto3.s3.transfer import TransferConfig

        def go():
            body = self._s3.get_object(Bucket=src[0], Key=src[1])["Body"]
            reader = _Hashing(body)
            extra = {"Metadata": {"md5": md5}} if md5 else {}
            other._s3.upload_fileobj(reader, dst[0], dst[1], ExtraArgs=extra,
                                     Config=TransferConfig(multipart_threshold=SINGLE_PUT_LIMIT))
            return reader.md5.hexdigest(), reader.size
        return await asyncio.to_thread(go)

    async def put_meta(self, bucket: str, key: str, md5: str) -> None:
        await asyncio.to_thread(self._s3.copy_object, Bucket=bucket, Key=key, CopySource={"Bucket": bucket, "Key": key},
                                Metadata={"md5": md5}, MetadataDirective="REPLACE")


class _Hashing:
    def __init__(self, body):
        self.body, self.md5, self.size = body, hashlib.md5(usedforsecurity=False), 0

    def read(self, n: int = -1) -> bytes:
        chunk = self.body.read(n)
        self.md5.update(chunk)
        self.size += len(chunk)
        return chunk


def split_namespace(ns: str) -> tuple[str, str]:
    """s3://bucket/prefix -> (bucket, "prefix/") ; s3://bucket -> (bucket, "")."""
    u = urlparse(ns)
    prefix = u.path.strip("/")
    return u.netloc, f"{prefix}/" if prefix else ""


def asset_gone(row: dict[str, Any], now: datetime) -> str | None:
    """commit_history rows whose files must not move: destroyed, or past their destroy date."""
    if row.get("status") == "destroyed":
        return "destroyed"
    if row.get("destroy_date") is not None and row["destroy_date"] < now:
        return "expired"
    return None


def row_files(row: dict[str, Any]) -> list[tuple[str, str]]:
    """(LakeFS path, version) of an asset's primary and associated files (Module 04 client.py)."""
    files = [(f"{row['asset_path']}/{row['primary_filename']}", row["version_id"])] if row.get("primary_filename") else []
    assoc = row.get("associated_filenames") or []
    if isinstance(assoc, str):
        assoc = json.loads(assoc)
    for item in assoc:
        name, version = (item[0], item[1]) if isinstance(item, (list, tuple)) else (item, row["version_id"])
        if name:
            files.append((f"{row['asset_path']}/{name}", version or row["version_id"]))
    return files


@dataclass
class ObjectsResult:
    store: str = "lakefs_objects"
    status: str = "pending"
    reason: str | None = None
    planned: dict[str, dict[str, Any]] = field(default_factory=dict)   # relative key -> {md5, size, paths}
    files: int = 0
    migrated: int = 0
    unchanged: int = 0
    bytes_copied: int = 0
    excluded: Counter = field(default_factory=Counter)
    missing_in_source: list[str] = field(default_factory=list)
    stopped_users: Counter = field(default_factory=Counter)
    unattributed: int = 0
    refs: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"store": self.store, "status": self.status, "reason": self.reason, "objects": len(self.planned),
                "files": self.files, "bytes": sum(v["size"] for v in self.planned.values()), "migrated": self.migrated,
                "unchanged": self.unchanged, "bytes_copied": self.bytes_copied, "excluded": dict(self.excluded),
                "missing_in_source": self.missing_in_source[:20], "stopped_users": dict(self.stopped_users),
                "unattributed_objects": self.unattributed, "refs": self.refs,
                "digest": digest(record_hash({"key": k, "md5": v["md5"], "size": v["size"]})
                                 for k, v in self.planned.items())}


class ObjectsMigration:
    def __init__(self, rows: list[dict[str, Any]], users: list[str], plan_row, src_lakefs: LakeFS, src_s3: S3,
                 dst_lakefs: LakeFS | None, dst_s3: S3 | None, *, log: Log, dry_run: bool, restore_refs: bool,
                 dst_namespace: str | None = None, concurrency: int = 4, graft_refs: bool = False,
                 branch_names: dict[str, str] | None = None):
        """rows: every source commit_history row; users: source users whose identity photos move;
        plan_row: the commit_history TableMigration's plan_row (the same owner/GDPR decisions);
        branch_names: source user -> v0.5 user, the name of the branch --graft-refs gives a migrated user."""
        if restore_refs and graft_refs:
            raise ValueError("--restore-refs and --graft-refs are alternatives")
        self.rows, self.users, self.plan_row = rows, users, plan_row
        self.src, self.src_s3, self.dst, self.dst_s3 = src_lakefs, src_s3, dst_lakefs, dst_s3
        self.log, self.dry_run, self.restore_refs = log, dry_run, restore_refs
        self.graft_refs, self.branch_names = graft_refs, branch_names or {u: u for u in users}
        self.dst_namespace, self.concurrency = dst_namespace, concurrency
        self.result = ObjectsResult()

    async def run(self) -> ObjectsResult:
        r = self.result
        try:
            info = await self.src.info()
            if info is None:
                r.status, r.reason = "no_data", "repository not in the source"
                return r
            self.src_bucket, self.src_prefix = split_namespace(info["storage_namespace"])
            dst_ns = self.dst_namespace or info["storage_namespace"]
            if self.graft_refs:                        # the files go where the target repository reads them
                dst_info = await self.dst.info() if self.dst is not None else None
                if dst_info is None:
                    raise _Stop("--graft-refs needs the target repository to exist; use --restore-refs for a new one")
                if self.dst_namespace and self.dst_namespace.rstrip("/") != dst_info["storage_namespace"].rstrip("/"):
                    raise _Stop(f"DST_LAKEFS_NAMESPACE differs from the target repository's "
                                f"({dst_info['storage_namespace']})")
                dst_ns = dst_info["storage_namespace"]
            self.dst_bucket, self.dst_prefix = split_namespace(dst_ns)
            wanted = self._wanted()
            await self._identity_photos(wanted)
            await self._resolve(wanted)
            if self.dst_s3 is not None:
                await self._copy()
            if self.restore_refs:
                await self._refs()
            if self.graft_refs:
                await self._graft()
            r.status = "dry_run" if self.dry_run else "done"
        except _Stop as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                       # noqa: BLE001
            r.status, r.reason = "failed", f"{type(exc).__name__}: {str(exc)[:300]}"
        self.log.event("lakefs_objects", level=outcome_level(r.status),
                       status=r.status, why=r.reason, objects=len(r.planned), migrated=r.migrated,
                       unchanged=r.unchanged, bytes_copied=r.bytes_copied, excluded=dict(r.excluded),
                       missing_in_source=len(r.missing_in_source), held_back=sum(r.stopped_users.values()),
                       refs=r.refs.get("status"))
        return r

    # ── what may move ────────────────────────────────────────────────────────
    def _wanted(self) -> set[tuple[str, str]]:
        r = self.result
        wanted: set[tuple[str, str]] = set()
        for row in self.rows:
            action, _ = self.plan_row(row)
            files = row_files(row)
            if action == "stop":
                r.stopped_users[row.get("branch")] += len(files)
            elif action.startswith("drop:"):
                r.excluded[action[5:]] += len(files)
            elif action == "keep":
                wanted.update(files)
            else:                                       # fail closed: an action this does not know moves nothing
                raise _Stop(f"unknown plan action {action!r} for a Module 04 row")
        return wanted

    async def _identity_photos(self, wanted: set[tuple[str, str]]) -> None:
        for user in self.users:
            prefix = f"identity/{user}/"
            for commit in await self.src.commits_touching(prefix):
                for obj in await self.src.ls(commit, prefix):
                    wanted.add((obj["path"], commit))

    async def _resolve(self, wanted: set[tuple[str, str]]) -> None:
        """(path, version) -> the object behind it, deduplicated (unchanged files share an object)."""
        r = self.result
        r.files = len(wanted)
        sem = asyncio.Semaphore(self.concurrency * 4)

        async def one(path: str, version: str) -> None:
            async with sem:
                st = await self.src.stat(version, path)
            if st is None:
                r.missing_in_source.append(f"{path}@{version[:12]}")
                return
            bucket, key = _s3_location(st["physical_address"])
            if bucket != self.src_bucket or not key.startswith(self.src_prefix):
                raise _Stop(f"{path}: object outside the repository's storage namespace ({st['physical_address']})")
            rel = key[len(self.src_prefix):]
            entry = r.planned.setdefault(rel, {"md5": st.get("checksum"), "size": st.get("size_bytes"), "paths": []})
            entry["paths"].append(f"{path}@{version}")
        await asyncio.gather(*(one(p, v) for p, v in sorted(wanted)))
        everything = {k[len(self.src_prefix):] for k, _ in await self.src_s3.keys(self.src_bucket, f"{self.src_prefix}data/")}
        r.unattributed = len(everything - set(r.planned))

    # ── copy ─────────────────────────────────────────────────────────────────
    async def _copy(self) -> None:
        r = self.result
        if not await self.dst_s3.bucket_exists(self.dst_bucket):        # a dry run stops here too
            raise _Stop(f"the target bucket {self.dst_bucket} does not exist")
        sem = asyncio.Semaphore(self.concurrency)

        async def one(rel: str, want: dict[str, Any]) -> None:
            async with sem:
                dst_key = self.dst_prefix + rel
                have = await self.dst_s3.head(self.dst_bucket, dst_key)      # a dry run reads the target too
                if _same_content(have, want):
                    r.unchanged += 1
                    return
                r.migrated += 1
                if self.dry_run:
                    return
                md5, size = await self.src_s3.copy_to(self.dst_s3, (self.src_bucket, self.src_prefix + rel),
                                                      (self.dst_bucket, dst_key), want["md5"])
                if size != want["size"] or (_MD5.match(want["md5"] or "") and md5 != want["md5"]):
                    raise RuntimeError(f"{rel}: the copy does not match lakeFS's checksum")
                r.bytes_copied += size
        await asyncio.gather(*(one(k, v) for k, v in sorted(r.planned.items())))

    # ── history ──────────────────────────────────────────────────────────────
    async def _refs(self) -> None:
        r = self.result
        if await self.src.uncommitted():
            raise _Stop("the source branch has uncommitted changes; freeze uploads and let them commit first")
        src_head = await self.src.head()
        dst_info = await self.dst.info()
        if dst_info is not None:
            dst_head = await self.dst.head()
            if dst_head == src_head:
                r.refs = {"status": "unchanged", "head": src_head}
                return
            raise _Stop(f"the target repository exists with another history (head {str(dst_head)[:12]}); "
                        "delete it (its storage stays) to restore again")
        r.refs = {"status": "planned", "head": src_head}
        if self.dry_run:
            return
        refs = await self.src.dump_refs()
        meta = await self.src_s3.keys(self.src_bucket, f"{self.src_prefix}_lakefs/")
        for key, size in meta:                         # ranges and metaranges: immutable, written by lakeFS
            dst_key = self.dst_prefix + key[len(self.src_prefix):]
            have = await self.dst_s3.head(self.dst_bucket, dst_key)
            if have is None or have.get("ContentLength") != size:
                await self.src_s3.copy_to(self.dst_s3, (self.src_bucket, key), (self.dst_bucket, dst_key), None)
        await self.dst.create_bare(f"s3://{self.dst_bucket}/{self.dst_prefix}".rstrip("/"))
        await self.dst.restore_refs(refs)
        restored = await self.dst.head()
        if restored != src_head:
            raise RuntimeError(f"restored head {str(restored)[:12]} differs from the source's {src_head[:12]}")
        r.refs = {"status": "restored", "head": src_head, "metadata_objects": len(meta)}

    async def _graft(self) -> None:
        """The history of the migrated files and users, written into a target repository already in use."""
        r = self.result
        heads: dict[str, str] = {}                     # v0.5 branch name -> source head commit
        for user in self.users:
            head = await self.src.branch(user)
            if head is None:
                continue
            if await self.src.branch_uncommitted(user):
                raise _Stop(f"the source branch of {user} has uncommitted changes; let them commit first")
            heads[self.branch_names.get(user, user)] = head
        tips = set(heads.values()) | {p.rsplit("@", 1)[1] for v in r.planned.values() for p in v["paths"]}
        commits: dict[str, dict[str, Any]] = {}
        for tip in sorted(tips):
            if tip in commits:
                continue
            for c in await self.src.log(tip):
                commits.setdefault(c["id"], c)
        branches: dict[str, str] = {}
        for name, head in sorted(heads.items()):
            have = await self.dst.branch(name)
            if have is None:
                branches[name] = "planned"
            elif have == head:
                branches[name] = "unchanged"
            else:
                raise _Stop(f"the target branch {name} exists at another commit ({have[:12]}); it is not overwritten")
        if any(c.get("generation") is None for c in commits.values()):
            raise _Stop("the source lakeFS gives no commit generation; CreateCommitRecord needs it")
        new = [c for c in commits.values() if await self.dst.commit(c["id"]) is None]
        meta = [(k, s) for k, s in await self.src_s3.keys(self.src_bucket, f"{self.src_prefix}_lakefs/")
                if not await self.dst_s3.head(self.dst_bucket, self.dst_prefix + k[len(self.src_prefix):])]
        r.refs = {"status": "planned" if new or meta or "planned" in branches.values() else "unchanged",
                  "mode": "graft", "commits": len(commits), "commits_new": len(new), "metadata_objects": len(meta),
                  "branches": branches}
        if self.dry_run or r.refs["status"] == "unchanged":
            return
        for key, _ in meta:                            # ranges and metaranges: immutable; only missing ones, so
            await self.src_s3.copy_to(self.dst_s3, (self.src_bucket, key),        # nothing of the target changes
                                      (self.dst_bucket, self.dst_prefix + key[len(self.src_prefix):]), None)
        for c in sorted(new, key=lambda c: (c.get("generation") or 0, c["id"])):   # parents first
            await self.dst.create_commit_record(c)
        for name, state in branches.items():
            if state == "planned":
                await self.dst.create_branch(name, heads[name])
        for name, head in heads.items():
            if await self.dst.branch(name) != head:
                raise RuntimeError(f"target branch {name} is not at the source head {head[:12]}")
        r.refs = {**r.refs, "status": "grafted", "branches": {n: "created" if s == "planned" else s
                                                               for n, s in branches.items()}}


class _Stop(Exception):
    pass


def _s3_location(address: str) -> tuple[str, str]:
    u = urlparse(address)
    return u.netloc, u.path.lstrip("/")


async def reconcile(dst: LakeFS, dst_s3: S3, plan: ObjectsResult, dst_namespace: str,
                    source_keys: set[str] | None = None) -> dict[str, Any]:
    """Every planned file readable on v0.5 at its version with lakeFS's checksum; no excluded object there.
    source_keys (relative to the source namespace): only those count as excluded, so a target repository that
    holds files of its own (--graft-refs) is not reported for them."""
    bucket, prefix = split_namespace(dst_namespace)
    restored = await dst.info() is not None
    missing, changed, unreadable = [], [], []
    for rel, want in plan.planned.items():
        have = await dst_s3.head(bucket, prefix + rel)
        if have is None:
            missing.append(rel)
            continue
        if not _same_content(have, want):
            changed.append(rel)
        if restored:
            path, version = want["paths"][0].rsplit("@", 1)
            st = await dst.stat(version, path)
            if st is None or st.get("checksum") != want["md5"]:
                unreadable.append(want["paths"][0])
    present = {k[len(prefix):] for k, _ in await dst_s3.keys(bucket, f"{prefix}data/")}
    if source_keys is not None:
        present &= source_keys
    extra = sorted(present - set(plan.planned))
    return {"store": "lakefs_objects", "match": restored and not (missing or changed or unreadable or extra),
            "history_restored": restored, "objects": len(plan.planned), "missing_in_target": len(missing), "changed": len(changed),
            "not_readable_through_lakefs": len(unreadable), "unexpected_in_target": len(extra),
            "examples": (missing + changed + unreadable + extra)[:5]}
