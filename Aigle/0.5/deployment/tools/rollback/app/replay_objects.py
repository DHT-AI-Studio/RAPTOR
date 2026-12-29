"""Module 04 files, replayed: v0.5 -> v0.4.

The forward move carried the repository with its history so every version_id -- which Module 25,
the face pipeline and the asset tables all hold -- kept resolving. Replaying is the same move with
source and target swapped: the data objects copy byte for byte from v0.5's S3 (SeaweedFS) to v0.4's
at the same place in the storage namespace, and the lakeFS history is dumped on v0.5 and restored
into v0.4 so the commit ids stay the same.

Which objects: the ones v0.5's commit_history ties to a user this rollback maps back, minus those
destroyed or past their destroy_date, plus each mapped user's identity photos -- the same rule the
forward move used, read off v0.5 now. Copies are checked against lakeFS's checksum (MD5) and carry
it as object metadata, so a re-run skips what is already there.

History, by what v0.4 holds. No repository: a fresh bare one is created and the v0.5 dump restored
into it (same commit ids). A repository already there (the live v0.4 of a late rollback): module
04 commits to one branch per user, so main plus every reversed user's branch (v0.5 sub -> v0.4
sub) is grafted -- the missing commits written under their own ids with CreateCommitRecord, a
missing branch created, a branch v0.5 moved past fast-forwarded (hard reset to the v0.5 head, only
when v0.4's head is in its history). A v0.4 branch that diverged stops the leg: v0.4 is read-only
in the candidate phase, so divergence is a fact to look at, not to overwrite. The v0.5 backup is
never touched.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from app import config, rules
from app import subjects as subjects_mod
from app.pace import CHECK_EVERY, PART_SIZE, STALE_AFTER, Pace, PaceStop

_MD5 = re.compile(r"^[0-9a-f]{32}$")
SINGLE_PUT_LIMIT = 5 * 1024 ** 3
MAX_PARTS = 9000                 # S3 allows 10000 parts; room for a size that grew


class _Stop(Exception):
    """A precondition the operator must fix before the replay can run."""


def same_content(have: dict[str, Any] | None, want: dict[str, Any]) -> bool:
    have_md5 = (have or {}).get("Metadata", {}).get("md5")
    if have is None or have.get("ContentLength") != want["size"]:
        return False
    if not want["md5"]:
        return not have_md5
    if have_md5 == want["md5"]:
        return True
    return bool(_MD5.match(want["md5"])) and have.get("ETag", "").strip('"') == want["md5"]


@dataclass(frozen=True)
class S3Endpoint:
    url: str
    access_key: str
    secret_key: str


class LakeFS:
    """The v0.5 source repository through the Admin REST API."""

    def __init__(self, url: str, access_key: str, secret_key: str, *, repository: str = "asset-management",
                 branch: str = "main", timeout: float = 120.0, task_timeout: float = 1800.0):
        self.api = f"{url.rstrip('/')}/api/v1"
        self.repo = f"{self.api}/repositories/{repository}"
        self.repository, self.branch = repository, branch
        self.task_timeout = task_timeout
        self._http = httpx.AsyncClient(auth=(access_key, secret_key), timeout=timeout)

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

    async def commit_of(self, branch: str) -> str | None:
        """The branch's head commit; None for a branch that does not exist."""
        b = await self._get(f"{self.repo}/branches/{branch}")
        return b["commit_id"] if b else None

    async def ls(self, ref: str, prefix: str) -> list[dict[str, Any]]:
        return [o async for o in self._pages(f"{self.repo}/refs/{ref}/objects/ls", prefix=prefix)]

    async def head(self) -> str | None:
        b = await self._get(f"{self.repo}/branches/{self.branch}")
        return b["commit_id"] if b else None

    async def uncommitted(self) -> bool:
        page = await self._get(f"{self.repo}/branches/{self.branch}/diff", amount=1)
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
            if asyncio.get_running_loop().time() >= deadline:
                raise RuntimeError(f"lakeFS task {task} not done after {self.task_timeout:.0f}s")
            await asyncio.sleep(0.5)

    async def dump_refs(self) -> dict[str, str]:
        return (await self._task(f"{self.repo}/dump", await self._http.post(f"{self.repo}/dump")))["refs"]

    async def branch_head(self, name: str) -> str | None:
        b = await self._get(f"{self.repo}/branches/{name}")
        return b["commit_id"] if b else None

    async def branch_uncommitted(self, name: str) -> bool:
        page = await self._get(f"{self.repo}/branches/{name}/diff", amount=1)
        return bool(page and page.get("results"))

    async def log(self, ref: str) -> list[dict[str, Any]]:
        """ref and every commit it descends from."""
        return [c async for c in self._pages(f"{self.repo}/refs/{ref}/commits")]


class TargetLakeFS:
    """The v0.4 target repository -- a bare one this replay creates, then restores refs into."""

    def __init__(self, url: str, access_key: str, secret_key: str, *, repository: str = "asset-management",
                 branch: str = "main", timeout: float = 120.0, task_timeout: float = 1800.0):
        self.api = f"{url.rstrip('/')}/api/v1"   # the source-side LakeFS builds it the same way -- one env value fits both
        self.repository, self.branch = repository, branch
        self.repo = f"{self.api}/repositories/{repository}"
        self.task_timeout = task_timeout
        self._http = httpx.AsyncClient(auth=(access_key, secret_key), timeout=timeout)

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

    async def head(self) -> str | None:
        b = await self._get(f"{self.repo}/branches/{self.branch}")
        return b["commit_id"] if b else None

    async def _task(self, url: str, submit: httpx.Response) -> dict[str, Any]:
        if submit.status_code >= 400:
            raise RuntimeError(f"lakeFS {url.rsplit('/', 1)[-1]} -> HTTP {submit.status_code}: {submit.text[:200]}")
        task = submit.json()["id"]
        deadline = asyncio.get_running_loop().time() + self.task_timeout
        while True:
            status = await self._get(url, task_id=task)
            if status.get("done"):
                if status.get("error"):
                    raise RuntimeError(f"lakeFS failed: {status['error']}")
                return status
            if asyncio.get_running_loop().time() >= deadline:
                raise RuntimeError(f"lakeFS task not done after {self.task_timeout:.0f}s")
            await asyncio.sleep(0.5)

    async def create_bare(self, namespace: str) -> None:
        r = await self._http.post(f"{self.api}/repositories", params={"bare": "true"},
                                  json={"name": self.repository, "storage_namespace": namespace,
                                        "default_branch": self.branch})
        if r.status_code >= 400:
            raise RuntimeError(f"lakeFS create repository -> HTTP {r.status_code}: {r.text[:200]}")

    async def restore_refs(self, refs: dict[str, str]) -> None:
        await self._task(f"{self.repo}/restore", await self._http.post(f"{self.repo}/restore", json=refs))

    async def branch_head(self, name: str) -> str | None:
        b = await self._get(f"{self.repo}/branches/{name}")
        return b["commit_id"] if b else None

    async def commit(self, commit_id: str) -> dict[str, Any] | None:
        return await self._get(f"{self.repo}/commits/{commit_id}")

    async def stat(self, ref: str, path: str) -> dict[str, Any] | None:
        return await self._get(f"{self.repo}/refs/{ref}/objects/stat", path=path)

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

    async def branch_uncommitted(self, name: str) -> bool:
        page = await self._get(f"{self.repo}/branches/{name}/diff", amount=1)
        return bool(page and page.get("results"))

    async def branches(self) -> dict[str, str]:
        out: dict[str, str] = {}
        after = ""
        while True:
            page = await self._get(f"{self.repo}/branches", after=after, amount=1000)
            if page is None:
                return out
            out.update({b["id"]: b["commit_id"] for b in page.get("results", [])})
            if not page.get("pagination", {}).get("has_more"):
                return out
            after = page["pagination"]["next_offset"]

    async def delete_branch(self, name: str) -> None:
        r = await self._http.delete(f"{self.repo}/branches/{name}")
        if r.status_code >= 400 and r.status_code != 404:
            raise RuntimeError(f"lakeFS delete branch {name} -> HTTP {r.status_code}: {r.text[:200]}")

    async def fast_forward(self, name: str, commit_id: str) -> None:
        r = await self._http.put(f"{self.repo}/branches/{name}/hard_reset", params={"ref": commit_id})
        if r.status_code >= 400:
            raise RuntimeError(f"lakeFS reset {name} -> HTTP {r.status_code}: {r.text[:200]}")


class S3:
    """boto3 in a worker thread: it is synchronous, and these are large sequential transfers."""

    def __init__(self, ep: S3Endpoint, timeout: float = 120.0):
        import boto3
        from botocore.config import Config
        self.netloc = config._netloc(ep.url)     # loopback aliases and default ports folded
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

    async def put(self, bucket: str, key: str, body: bytes) -> None:
        await asyncio.to_thread(lambda: self._s3.put_object(Bucket=bucket, Key=key, Body=body))

    async def delete(self, bucket: str, key: str) -> None:
        await asyncio.to_thread(lambda: self._s3.delete_object(Bucket=bucket, Key=key))

    async def bucket_exists(self, bucket: str) -> bool:
        def go():
            try:
                self._s3.head_bucket(Bucket=bucket)
                return True
            except self._s3.exceptions.ClientError as exc:
                # 403 is wrong credentials, not a missing bucket -- sending the operator to
                # recreate a bucket that exists wastes the one thing a rollback cannot spare
                if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 403:
                    raise RuntimeError(f"head_bucket on {bucket!r} was denied (HTTP 403) -- "
                                       "check the S3 credentials") from exc
                return False
        return await asyncio.to_thread(go)

    async def copy_to(self, other: S3, src: tuple[str, str], dst: tuple[str, str],
                     md5: str | None, pace: Pace | None = None) -> tuple[str, int]:
        from boto3.s3.transfer import TransferConfig

        def go():
            def open_at(offset: int):
                # a long wait held the GET open; the source may have dropped it, so resume by range
                if not offset:
                    return self._s3.get_object(Bucket=src[0], Key=src[1])
                resp = self._s3.get_object(Bucket=src[0], Key=src[1], Range=f"bytes={offset}-")
                status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if status != 206 or not str(resp.get("ContentRange", "")).startswith(f"bytes {offset}-"):
                    resp["Body"].close()
                    raise RuntimeError(f"{src[1]}: the source ignored the range from byte {offset} "
                                       f"(HTTP {status}, Content-Range {resp.get('ContentRange')!r})")
                return resp
            first = open_at(0)
            paced = pace is not None and pace.active
            reader = _Hashing(first["Body"], pace if paced else None,
                              reopen=lambda at: open_at(at)["Body"], total=first.get("ContentLength"))
            extra = {"Metadata": {"md5": md5}} if md5 else {}
            # paced: parts go out as they are read, so the target sees the capped rate, not one
            # whole-file burst after a slow read (the md5 metadata, not the ETag, marks the copy)
            if paced:
                # a stream has no size s3transfer can see: size the parts from the GET, under 10000
                part = max(PART_SIZE, -(-(first.get("ContentLength") or 0) // MAX_PARTS))
                cfg = TransferConfig(multipart_threshold=PART_SIZE, multipart_chunksize=part, max_concurrency=1)
                cfg.max_in_memory_upload_chunks = 1        # no parts read ahead keep writing during a pause
            else:
                cfg = TransferConfig(multipart_threshold=SINGLE_PUT_LIMIT)
            other._s3.upload_fileobj(reader, dst[0], dst[1], ExtraArgs=extra, Config=cfg)
            return reader.md5.hexdigest(), reader.size
        return await asyncio.to_thread(go)


class _Hashing:
    def __init__(self, body, pace: Pace | None = None, reopen=None, total: int | None = None,
                 clock=time.monotonic):
        self.body, self.md5, self.size, self.pace = body, hashlib.md5(usedforsecurity=False), 0, pace
        self._checked, self._reopen, self._total, self._clock = 0, reopen, total, clock
        self._last = clock()

    def _next_piece(self, n: int) -> bytes:
        # any idle gap -- a guard pause, a rate-cap sleep, a slow part upload -- may have let the
        # source drop the GET: reopen by range, only when bytes are left (a range at the end is a 416)
        if self._reopen is not None and self._clock() - self._last >= STALE_AFTER:
            if self._total is not None and self.size >= self._total:
                return b""
            close = getattr(self.body, "close", None)
            if close is not None:
                close()
            self.body = self._reopen(self.size)
        piece = self.body.read(n)
        self._last = self._clock()
        return piece

    def read(self, n: int = -1) -> bytes:
        if self.pace is None:
            chunk = self.body.read(n)
            self.md5.update(chunk)
            self.size += len(chunk)
            return chunk
        # s3transfer asks for a whole part (or file) at once: take it in pieces, so the cap and
        # the guard act within it, not after the burst
        out, want = [], n if n is not None and n >= 0 else None
        while want is None or want > 0:
            step = self.pace.piece
            piece = self._next_piece(step if want is None else min(step, want))
            if not piece:
                break
            self.md5.update(piece)
            self.size += len(piece)
            out.append(piece)
            if want is not None:
                want -= len(piece)
            self.pace.take(len(piece))
            if self.size - self._checked >= CHECK_EVERY:
                self._checked = self.size
                self.pace.wait_clear()
        return b"".join(out)


def split_namespace(ns: str) -> tuple[str, str]:
    """s3://bucket/prefix -> (bucket, "prefix/") ; s3://bucket -> (bucket, "")."""
    u = urlparse(ns)
    prefix = u.path.strip("/")
    return u.netloc, f"{prefix}/" if prefix else ""


def _s3_location(address: str) -> tuple[str, str]:
    u = urlparse(address)
    return u.netloc, u.path.lstrip("/")


def row_files(row: dict[str, Any], excluded: Counter | None = None) -> list[tuple[str, str]]:
    """(LakeFS path, version) of an asset's primary and associated files. An associated-filename
    item that is not a [name, version] pair is malformed -- module 04's own readers drop it too;
    it is counted, never guessed at."""
    files = [(f"{row['asset_path']}/{row['primary_filename']}", row["version_id"])] if row.get("primary_filename") else []
    assoc = row.get("associated_filenames") or []
    if isinstance(assoc, str):
        assoc = json.loads(assoc)
    for item in assoc:
        if isinstance(item, (list, tuple)):
            if len(item) != 2 or not isinstance(item[0], str) or not item[0] or item[1] is None:
                if excluded is not None:
                    excluded["malformed_filename"] += 1
                continue
            name, version = item
        elif isinstance(item, str) and item:
            name, version = item, row["version_id"]
        else:
            # null, empty or a non-string: malformed -- counted, never a garbage lakeFS path
            if excluded is not None:
                excluded["malformed_filename"] += 1
            continue
        files.append((f"{row['asset_path']}/{name}", version or row["version_id"]))
    return files


def asset_gone(row: dict[str, Any], now: datetime) -> str | None:
    """commit_history rows whose files must not move: destroyed, or past their destroy date."""
    if row.get("status") == "destroyed":
        return "destroyed"
    if row.get("destroy_date") is not None and row["destroy_date"] < now:
        return "expired"
    return None


@dataclass
class ReplayResult:
    store: str = "lakefs_objects"
    status: str = "pending"              # done | dry_run | no_data | stopped | failed
    reason: str | None = None
    planned: dict[str, dict[str, Any]] = field(default_factory=dict)
    files: int = 0
    replayed: int = 0
    would_copy: int = 0         # dry run: objects whose target head did not match -- planned, not moved
    unchanged: int = 0
    bytes_copied: int = 0
    excluded: Counter = field(default_factory=Counter)
    missing_in_source: list[str] = field(default_factory=list)   # no lakeFS entry at that version
    gone_in_source: list[str] = field(default_factory=list)      # an entry whose object is not in v0.5's storage
    accepted_missing: bool = False
    unattributed: int = 0          # source-namespace objects no surviving row attributes
    namespace: str = ""            # the v0.4 storage namespace this run wrote to / restored at
    refs: dict[str, Any] = field(default_factory=dict)
    pace: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"store": self.store, "status": self.status, "reason": self.reason, "objects": len(self.planned),
                "files": self.files, "bytes": sum(v["size"] for v in self.planned.values()),
                "replayed": self.replayed, "would_copy": self.would_copy,
                "unchanged": self.unchanged, "bytes_copied": self.bytes_copied,
                "excluded": dict(self.excluded), "missing_in_source": self.missing_in_source[:20],
                "gone_in_source": self.gone_in_source[:20], "accepted_missing": self.accepted_missing,
                "_missing_in_source": [f"no-entry\t{x}" for x in self.missing_in_source]
                + [f"no-object\t{x}" for x in self.gone_in_source],
                "unattributed": self.unattributed, "namespace": self.namespace, "refs": self.refs,
                "pace": self.pace}


class ReplayObjects:
    """Replay v0.5's Module 04 objects and history into v0.4. `rows` are v0.5's commit_history
    rows (read by the caller); `users` are the v0.4 user ids whose identity photos move -- the
    forward move preserved the relative path, so v0.5's lakeFS holds them under the v0.4 sub;
    `mapping` maps each v0.5 owner back to the v0.4 user it came from."""

    def __init__(self, rows: list[dict[str, Any]], users: list[str], mapping, subjects: subjects_mod.Subjects,
                 src: LakeFS, src_s3: S3, dst: TargetLakeFS, dst_s3: S3, *, dry_run: bool,
                 allow_restricted: bool = False, concurrency: int = 4, dst_namespace: str | None = None,
                 pace: Pace | None = None, accept_missing: bool = False):
        self.accept_missing = accept_missing
        self.rows, self.users, self.mapping, self.subjects = rows, users, mapping, subjects
        self.src, self.src_s3, self.dst, self.dst_s3 = src, src_s3, dst, dst_s3
        self.dry_run, self.allow_restricted, self.concurrency = dry_run, allow_restricted, concurrency
        self.dst_namespace = dst_namespace
        self.pace = pace or Pace(guard=False)
        self.result = ReplayResult()
        # run() fills these in; defaulted so target_state() is safe even when run() stopped early.
        self.src_bucket: str | None = None
        self.src_prefix: str = ""
        self.dst_bucket: str | None = None
        self.dst_prefix: str = ""
        self._graft_plan: dict[str, Any] | None = None

    def _wanted(self) -> set[tuple[str, str]]:
        r, now = self.result, rules.run_now()
        wanted: set[tuple[str, str]] = set()
        for row in self.rows:
            if asset_gone(row, now):
                r.excluded["destroyed_or_expired"] += 1
                continue
            owner = row.get("branch")
            if owner is not None:
                d = rules.decide(owner, self.mapping, self.subjects, self.allow_restricted)
                if d.action != "reverse":
                    r.excluded[d.action] += 1        # erased / restricted / a v0.5-native owner
                    continue
            wanted.update(row_files(row, r.excluded))
        return wanted

    async def _identity_photos(self, wanted: set[tuple[str, str]]) -> None:
        # module 04 commits a seed photo to the uploader's own branch under identity/<branch>/. The
        # forward move renamed each v0.4 branch to the v0.5 sub, so a migrated photo sits under
        # identity/<v0.4 sub>/ on branch <v0.5 sub>, a post-cutover one under identity/<v0.5 sub>/
        # there; one merged earlier is on main too. Both prefixes at the head of main and of that
        # branch only. v0.5 deletes no photo file on a person delete or a face withdrawal; a
        # withdrawn user is left out by rules.identity_subs.
        users = set(self.users)
        branch_of = {sub: sub for sub in users}
        for v05, v04 in self._branch_pairs()[1:] if self.mapping is not None else []:
            branch_of[v04] = branch_of[v05] = v05
        for user in sorted(users):
            prefix = f"identity/{user}/"
            for ref in dict.fromkeys((self.src.branch, branch_of[user])):
                head = await self.src.commit_of(ref)
                if head is not None:               # None: the user has no branch on v0.5
                    for obj in await self.src.ls(head, prefix):
                        wanted.add((obj["path"], head))

    async def _resolve(self, wanted: set[tuple[str, str]]) -> None:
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
                raise _Stop(f"{path}: object outside the repository's storage namespace")
            rel = key[len(self.src_prefix):]
            entry = r.planned.setdefault(rel, {"md5": st.get("checksum"), "size": st.get("size_bytes"), "paths": []})
            entry["paths"].append(f"{path}@{version}")
        # return_exceptions: every sibling finishes before the error surfaces -- an orphaned
        # task would stat against a client the leg's finally has already closed
        for res in await asyncio.gather(*(one(p, v) for p, v in sorted(wanted)), return_exceptions=True):
            if isinstance(res, BaseException):
                raise res
        # _refs restores v0.5's whole history while only the objects the surviving rows attribute
        # are moved -- count the rest so the report names history whose objects stay in v0.5
        everything = {k[len(self.src_prefix):]
                      for k, _ in await self.src_s3.keys(self.src_bucket, f"{self.src_prefix}data/")}
        r.unattributed = len(everything - set(r.planned))
        # an entry lakeFS lists whose object its storage lost (lakeFS serves 410): nothing to copy
        for rel in sorted(set(r.planned) - everything):
            if await self.src_s3.head(self.src_bucket, self.src_prefix + rel) is None:
                entry = r.planned.pop(rel)
                r.gone_in_source.extend(f"{pv.rsplit('@', 1)[0]}@{pv.rsplit('@', 1)[1][:12]}"
                                        for pv in entry["paths"])
        r.missing_in_source.sort()
        r.gone_in_source.sort()

    def _gate_missing(self) -> None:
        r = self.result
        r.accepted_missing = self.accept_missing and bool(r.missing_in_source or r.gone_in_source)
        if self.dry_run or self.accept_missing or not (r.missing_in_source or r.gone_in_source):
            return
        raise _Stop(f"{len(r.missing_in_source)} file(s) have no lakeFS entry and {len(r.gone_in_source)} "
                    "no object in v0.5's storage -- v0.5 cannot serve them either; restore them on v0.5, "
                    "or re-run with --accept-missing-in-source to roll back without them")

    async def _copy(self) -> None:
        r = self.result
        if not await self.dst_s3.bucket_exists(self.dst_bucket):
            raise _Stop(f"the target bucket {self.dst_bucket} does not exist")
        sem = asyncio.Semaphore(self.concurrency)

        async def one(rel: str, want: dict[str, Any]) -> None:
            async with sem:
                if self.pace.stopped:                  # no more requests to a host under pressure
                    raise PaceStop(self.pace.as_dict()["stopped"])
                dst_key = self.dst_prefix + rel
                have = await self.dst_s3.head(self.dst_bucket, dst_key)
                if same_content(have, want):
                    r.unchanged += 1
                    return
                if self.dry_run:
                    r.would_copy += 1     # planned, not moved -- a dry-run report must not claim bytes
                    return
                await asyncio.to_thread(self.pace.wait_clear)
                r.replayed += 1
                md5, size = await self.src_s3.copy_to(self.dst_s3, (self.src_bucket, self.src_prefix + rel),
                                                      (self.dst_bucket, dst_key), want["md5"], pace=self.pace)
                if size != want["size"] or (_MD5.match(want["md5"] or "") and md5 != want["md5"]):
                    # it carries the expected md5 as metadata: left in place, a re-run would trust it
                    await self.dst_s3.delete(self.dst_bucket, dst_key)
                    raise RuntimeError(f"{rel}: the copy does not match lakeFS's checksum")
                r.bytes_copied += size
        # return_exceptions: a sibling must not keep copying after the first failure -- the
        # leg would return and the clients close while objects are still streaming
        results = await asyncio.gather(*(one(k, v) for k, v in sorted(r.planned.items())),
                                       return_exceptions=True)
        errors = [res for res in results if isinstance(res, BaseException)]
        if errors:                                     # the pressure stop is the reason, if there is one
            raise next((e for e in errors if isinstance(e, PaceStop)), errors[0])

    async def _refs(self) -> None:
        r = self.result
        src_head = await self.src.head()
        if self._graft_plan is not None:
            await self._graft(self._graft_plan)
            return
        if self.dry_run:
            r.refs = {"status": "planned", "head": src_head}
            return
        refs = await self.src.dump_refs()
        meta = await self.src_s3.keys(self.src_bucket, f"{self.src_prefix}_lakefs/")
        for key, size in meta:                         # ranges and metaranges: immutable, written by lakeFS
            dst_key = self.dst_prefix + key[len(self.src_prefix):]
            have = await self.dst_s3.head(self.dst_bucket, dst_key)
            if have is None or have.get("ContentLength") != size:
                # the writer is the destination -- src_s3 here would mutate v0.5's storage
                await self._copy_meta(key, dst_key, size)
        # until the branches are settled, the repository holds every v0.5 user's branch: a re-run
        # finds it existing and would only graft, so the marker sends it back to settling
        await self.dst_s3.put(self.dst_bucket, self._pending_key(), b"")
        await self.dst.create_bare(f"s3://{self.dst_bucket}/{self.dst_prefix}".rstrip("/"))
        await self.dst.restore_refs(refs)
        if await self.dst.head() != src_head:
            raise RuntimeError("the restored v0.4 head differs from the source's")
        r.refs = {"status": "restored", "head": src_head, "metadata_objects": len(meta),
                  "branches": await self._settle_branches()}
        await self.dst_s3.delete(self.dst_bucket, self._pending_key())

    async def _copy_meta(self, key: str, dst_key: str, size: int) -> None:
        await asyncio.to_thread(self.pace.wait_clear)
        _, got = await self.src_s3.copy_to(self.dst_s3, (self.src_bucket, key), (self.dst_bucket, dst_key), None,
                                           pace=self.pace)
        if got != size:
            await self.dst_s3.delete(self.dst_bucket, dst_key)
            raise RuntimeError(f"{key}: copied {got} bytes, the source lists {size}")

    def _pending_key(self) -> str:
        return f"{self.dst_prefix}_rollback/restore-pending"

    async def _settle_branches(self) -> dict[str, int]:
        """The dump carries v0.5's branches under v0.5 subs, every user's: rename each reversed
        user's to their v0.4 sub (commit_history.branch is reversed to it) and delete the rest
        (erased / restricted / unmapped users). Commits stay; only the refs change -- their file
        names stay readable by commit id, as on v0.5 itself (docs/FLOW.md §6)."""
        have = await self.dst.branches()
        desired = {self.dst.branch: have.get(self.dst.branch)}
        for src_name, dst_name in self._branch_pairs()[1:]:
            if src_name in have:
                desired[dst_name] = have[src_name]
        counts = {"kept": 0, "renamed": 0, "removed": 0}
        for name, commit in sorted(desired.items()):
            if commit is None or have.get(name) == commit:
                counts["kept"] += name in have
                continue
            if name in have:
                await self.dst.fast_forward(name, commit)   # a fresh repository: nothing staged
            else:
                await self.dst.create_branch(name, commit)
            counts["renamed"] += 1
        for name in sorted(set(have) - set(desired)):
            await self.dst.delete_branch(name)
            counts["removed"] += 1
        after = await self.dst.branches()
        wrong = sorted(n for n, c in desired.items() if c is not None and after.get(n) != c)
        extra = sorted(set(after) - set(desired))
        if wrong or extra:
            raise RuntimeError(f"v0.4 branches not settled: wrong={wrong[:5]} extra={extra[:5]}")
        return counts

    async def run(self) -> ReplayResult:
        r = self.result
        try:
            info = await self.src.info()
            if info is None:
                r.status, r.reason = "no_data", "repository not in the source"
                return r
            self.src_bucket, self.src_prefix = split_namespace(info["storage_namespace"])
            dst_info = await self.dst.info()
            if dst_info is None:
                # a fresh v0.4 repository is created where the operator says: inheriting the
                # v0.5 namespace would place both repositories on one storage when the hosts
                # share an S3 backend -- the dual-stack rehearsal's own shape
                if not self.dst_namespace:
                    raise _Stop("the v0.4 repository does not exist and DST_LAKEFS_NAMESPACE is not "
                                "set -- set the namespace the fresh repository is to be created at")
                if self.dst_namespace.rstrip("/") == info["storage_namespace"].rstrip("/"):
                    raise _Stop("DST_LAKEFS_NAMESPACE is the v0.5 repository's own -- on shared "
                                "storage that would place both repositories on one namespace; "
                                "give the fresh v0.4 repository its own")
                dst_ns = self.dst_namespace
            else:
                dst_ns = dst_info["storage_namespace"]
                if self.dst_namespace and self.dst_namespace.rstrip("/") != dst_ns.rstrip("/"):
                    raise _Stop(f"DST_LAKEFS_NAMESPACE differs from the v0.4 repository's ({dst_ns})")
                same_s3 = (getattr(self.src_s3, "netloc", None) is not None
                           and getattr(self.src_s3, "netloc", None) == getattr(self.dst_s3, "netloc", None))
                if same_s3 and dst_ns.rstrip("/") == info["storage_namespace"].rstrip("/"):
                    # one storage under both repositories: every copy would rewrite v0.5's own objects
                    raise _Stop("the v0.4 repository sits on the v0.5 repository's namespace on the same S3 "
                                "endpoint -- copying would rewrite v0.5's objects")
            self.dst_bucket, self.dst_prefix = split_namespace(dst_ns)
            r.namespace = dst_ns
            # both stop guards are preconditions for the WHOLE replay -- found after _copy
            # they would leave tens of GB of unsanctioned objects in v0.4
            if await self.src.uncommitted():
                raise _Stop("the source branch has uncommitted changes; let them commit first")
            if (dst_info is not None and not self.dry_run and self.dst_s3 is not None
                    and await self.dst_s3.head(self.dst_bucket, self._pending_key()) is not None):
                # this tool's fresh restore died before its branches were settled
                r.refs = {"status": "resettled", "branches": await self._settle_branches()}
                await self.dst_s3.delete(self.dst_bucket, self._pending_key())
            if dst_info is not None:
                # an existing repository is grafted: plan it before any object moves, so a
                # diverged branch stops the leg here, not after tens of GB were copied
                self._graft_plan = await self._plan_graft()
            elif self.mapping is not None:
                # a dump carries commits only: an upload staged on a user's branch would be lost
                # while its commit_history row is reversed
                for src_name, _ in self._branch_pairs()[1:]:
                    if await self.src.branch_uncommitted(src_name):
                        raise _Stop(f"the source branch {src_name} has uncommitted changes; let them commit first")
            wanted = self._wanted()
            await self._identity_photos(wanted)
            await self._resolve(wanted)
            self._gate_missing()               # before any object moves
            if self.dst_s3 is not None:
                await self._copy()
            await self._refs()
            r.status = "dry_run" if self.dry_run else "done"
        except _Stop as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                       # noqa: BLE001
            r.status, r.reason = "failed", f"{type(exc).__name__}: {str(exc)[:300]}"
        r.pace = self.pace.as_dict()
        return r

    def _branch_pairs(self) -> list[tuple[str, str]]:
        """(v0.5 branch, v0.4 branch): main, and each reversed user's branch under its v0.4 sub."""
        pairs = [(self.src.branch, self.dst.branch)]
        for u in sorted(set(self.mapping.pairs.values())) if self.mapping is not None else []:
            d = rules.decide(u, self.mapping, self.subjects, self.allow_restricted)
            if d.action == "reverse":
                pairs.append((u, d.target))
        return pairs

    async def _plan_graft(self) -> dict[str, Any]:
        heads: dict[str, str] = {}                     # v0.4 branch -> the v0.5 head it is to point at
        for src_name, dst_name in self._branch_pairs():
            head = await self.src.branch_head(src_name)
            if head is None:
                continue
            if await self.src.branch_uncommitted(src_name):
                raise _Stop(f"the source branch {src_name} has uncommitted changes; let them commit first")
            heads[dst_name] = head
        history: dict[str, set[str]] = {}
        commits: dict[str, dict[str, Any]] = {}
        for name, head in heads.items():
            log = await self.src.log(head)
            history[name] = {c["id"] for c in log}
            for c in log:
                commits.setdefault(c["id"], c)
        branches: dict[str, str] = {}
        for name, head in sorted(heads.items()):
            have = await self.dst.branch_head(name)
            if have is None:
                branches[name] = "create"
            elif have == head:
                branches[name] = "unchanged"
            elif have in history[name] or await self._is_initial(have):
                # a fresh v0.4's Module 04 creates the repository at startup: lakeFS's own first
                # commit is no divergence
                if await self.dst.branch_uncommitted(name):
                    # hard_reset drops staging: an upload v0.4 staged but never committed
                    raise _Stop(f"the v0.4 branch {name} has uncommitted changes; a fast-forward would "
                                "drop them -- commit or look at them first")
                branches[name] = "fast_forward"
            else:
                raise _Stop(f"the v0.4 branch {name} diverged from v0.5 (head {have[:12]} is not in v0.5's "
                            "history of it); v0.4 was to stay read-only -- look at what it took")
        if any(c.get("generation") is None for c in commits.values()):
            raise _Stop("the source lakeFS gives no commit generation; CreateCommitRecord needs it")
        return {"heads": heads, "commits": commits, "branches": branches}

    async def _is_initial(self, commit_id: str) -> bool:
        c = await self.dst.commit(commit_id)
        return bool(c) and not c.get("parents") and not c.get("meta_range_id")

    async def _graft(self, plan: dict[str, Any]) -> None:
        r, heads, branches, commits = self.result, plan["heads"], plan["branches"], plan["commits"]
        # a planned version no branch reaches any more (a deleted branch) is carried too
        for v in sorted({pv.rsplit("@", 1)[1] for e in r.planned.values() for pv in e["paths"]}):
            if v not in commits:
                for c in await self.src.log(v):
                    commits.setdefault(c["id"], c)
        if any(c.get("generation") is None for c in commits.values()):
            raise _Stop("the source lakeFS gives no commit generation; CreateCommitRecord needs it")
        new = [c for c in commits.values() if await self.dst.commit(c["id"]) is None]
        meta = [(k, sz) for k, sz in await self.src_s3.keys(self.src_bucket, f"{self.src_prefix}_lakefs/")
                if await self.dst_s3.head(self.dst_bucket, self.dst_prefix + k[len(self.src_prefix):]) is None]
        moving = new or meta or any(v != "unchanged" for v in branches.values())
        r.refs = {"status": "planned" if moving else "unchanged", "mode": "graft",
                  "commits_new": len(new), "metadata_objects": len(meta), "branches": dict(branches)}
        if self.dry_run or not moving:
            return
        for key, size in meta:                         # ranges and metaranges: immutable; only the missing
            await self._copy_meta(key, self.dst_prefix + key[len(self.src_prefix):], size)
        for c in sorted(new, key=lambda c: (c.get("generation") or 0, c["id"])):   # parents first
            await self.dst.create_commit_record(c)
        for name, state in branches.items():
            if state == "create":
                await self.dst.create_branch(name, heads[name])
            elif state == "fast_forward":
                await self.dst.fast_forward(name, heads[name])
        for name, head in heads.items():
            if await self.dst.branch_head(name) != head:
                raise RuntimeError(f"v0.4 branch {name} is not at the v0.5 head {head[:12]}")
        r.refs = {**r.refs, "status": "grafted"}

    async def unresolved(self) -> list[str]:
        """Planned path@version pairs v0.4's lakeFS cannot stat -- copied bytes with no commit
        behind them would read as present while the asset cannot be downloaded."""
        out: list[str] = []
        if self.dry_run or self.dst_bucket is None:
            return out
        for entry in self.result.planned.values():
            for pv in entry["paths"]:
                path, version = pv.rsplit("@", 1)
                if await self.dst.stat(version, path) is None:
                    out.append(f"{path}@{version[:12]}")
        return out

    async def target_state(self) -> dict[str, dict[str, Any]]:
        """What v0.4 holds now, rel -> the target storage's raw head response: a re-query for
        verify.check_lakefs, not the write's own claim. Raw so the check compares with the
        write path's own same_content() -- an ETag alone is not an MD5 for a multipart
        upload, and collapsing the two made a checksum-less plan entry unmatchable."""
        out: dict[str, dict[str, Any]] = {}
        if self.dst_s3 is None or self.dst_bucket is None:
            return out
        for rel in self.result.planned:
            have = await self.dst_s3.head(self.dst_bucket, self.dst_prefix + rel)
            if have is not None:
                out[rel] = have
        return out
