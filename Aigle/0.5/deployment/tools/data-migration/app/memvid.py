"""Module 26 memory: MemVID files and the Redis session index that lists them.

Files live in <root>/user_<user_id>/ (Module 26's app/core/paths.py, the raw id, no sanitising):
  session_<session_id>_<n>.mv2   conversation shards        (+ .meta.json sidecar)
  long_term_<n>.mv2              long-term memory           (+ .meta.json)
  media/<type>_<hash>.mv2        multimedia memory          (+ .meta.json)
The .mv2 files are copied byte for byte: their frames (embeddings, text) are not parsed or changed.
Compaction frames inside them carry a user_id that Module 26 writes but never reads; under a mapping
that changes the id, those stay the v0.4 id.

Lock files (<store>.mv2.lock, empty, flocked around writes) are not copied (excluded as lock_file), and
locks Module 26 creates on the target are ignored.

Module 26 lists a user's sessions from Redis, not from the directory: memory:sessions:<user> (a sorted
set, score = last activity) with memory:session:<user>:<session>:{created_at,turn_count}. Copying the
files alone would leave every migrated session invisible. So the index entries of each migrated
session are copied too, under the target user; a session file the source index lacks gets an entry
scored by its newest shard's mtime (counted as index_rebuilt).

Retention: GD-3's memvid_sessions policy expires a session whose newest shard's mtime is older than
retention_days (Module 26 management.expire_sessions). Expired sessions are not copied, and every copy
keeps its mtime -- a fresh mtime would restart the retention clock. Long-term and media stores have no
retention and are copied as they are.

Both roots must be reachable as local paths from where the tool runs (the v0.4 volume read-only, the
v0.5 volume mounted, e.g. over NFS). Files must end up owned by Module 26's user (uid 10026 in its
Dockerfile, DST_MEMVID_UID to override): the tool refuses to write when it does not run as that uid, or when
the target user directory belongs to another one. The root itself is not checked: since #429 Module 26 does
not chown it (init-nfs.sh makes it 777) and creates each user directory itself, so the root's owner says
nothing about Module 26's uid.

Idempotency: a .migration-ledger.json in each target user directory (Module 26 only globs *.mv2 and
reads *.meta.json, so it ignores it) records the claim and every file written with its sha256. A file
already identical is not copied again; a file changed on v0.5 since it was written is a conflict and
is never overwritten.

A target directory holding files this tool did not write (e.g. a test account used on v0.5 before the
migration) stops the user. --memvid-overwrite-existing replaces them instead, without deleting anything:
after claiming the directory it moves those files to <root>/.migration-replaced/user_<target>-<run_id>/
(same filesystem, bytes and mtimes kept; Module 26 only opens user_<id>/), saves the target user's session
index there as redis-index-<run_id>.json, and removes those index entries -- the copied index is written
with SET NX, so a same-named session would otherwise keep v0.5's created_at and turn_count. The ledger
records where they went; a run interrupted while moving them finishes the move when run again.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app import TOOL_VERSION
from app.checksum import digest, record_hash
from app.logs import Log, id_hash, outcome_level, user_ref

LEDGER_FILE = ".migration-ledger.json"
MODULE_26_UID = 10026                 # memsvc in Module 26's Dockerfile
_SESSION = re.compile(r"^session_(?P<sid>.+)_(?P<n>\d+)\.mv2$")
_KNOWN = (re.compile(r"^session_.+_\d+\.(mv2|meta\.json)$"), re.compile(r"^long_term_\d+\.(mv2|meta\.json)$"),
          re.compile(r"^media/[A-Za-z0-9]+_[A-Za-z0-9]+\.(mv2|meta\.json)$"))
# Module 26 opens <store>.mv2.lock (O_CREAT) and flocks it around every write (memvid_store._lock_for):
# empty, the lock itself held by the kernel, recreated on demand. Not copied; ignored on the target.
_LOCK = re.compile(r"^(.+/)?[^/]+\.mv2\.lock$")


def own_file(p: Path) -> bool:
    """This tool's own files on the target, never Module 26 data: the ledger, its temps, and a copy an
    interrupted run left halfway (.<name>.migrating; the next run writes over it)."""
    return p.name == LEDGER_FILE or p.name.startswith(f".{LEDGER_FILE}.") \
        or (p.name.startswith(".") and p.name.endswith(".migrating"))


def kind_of(rel: str) -> str:
    """session | long_term | media | lock | other -- the classification the migration uses."""
    if _LOCK.match(rel):
        return "lock"
    for kind, pattern in zip(("session", "long_term", "media"), _KNOWN):
        if pattern.match(rel):
            return kind
    return "other"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def session_of(rel: str) -> str | None:
    """The session id of a session shard or its sidecar, else None."""
    name = rel[:-len(".meta.json")] + ".mv2" if rel.endswith(".meta.json") else rel
    m = _SESSION.match(name)
    return m.group("sid") if m else None


@dataclass
class MemvidResult:
    source_user: str
    target_user: str | None
    status: str = "pending"
    reason: str | None = None
    files: dict[str, dict[str, Any]] = field(default_factory=dict)   # rel -> {sha256, size, mtime}
    sessions: dict[str, dict[str, Any]] = field(default_factory=dict)  # session id -> index entry
    migrated: int = 0
    unchanged: int = 0
    excluded: Counter = field(default_factory=Counter)
    index_rebuilt: int = 0
    retention_zero_sessions: int = 0      # left out by a 0-day policy, kept apart from ordinary expiry
    retention_zero_bytes: int = 0
    conflicts: list[str] = field(default_factory=list)
    replaced_files: int = 0               # target files this migration did not write, moved aside
    replaced_sessions: int = 0            # their session index entries, saved and removed
    replaced_to: str | None = None        # where they went, relative to the target root

    def as_dict(self) -> dict[str, Any]:
        return {"store": "memvid", "source_user": self.source_user, "target_user": self.target_user,
                "status": self.status, "reason": self.reason, "files": len(self.files),
                "bytes": sum(f["size"] for f in self.files.values()), "sessions": len(self.sessions),
                "migrated": self.migrated, "unchanged": self.unchanged, "excluded": dict(self.excluded),
                "index_rebuilt": self.index_rebuilt, "retention_zero_sessions": self.retention_zero_sessions,
                "retention_zero_bytes": self.retention_zero_bytes, "conflicts": self.conflicts[:20],
                "replaced_files": self.replaced_files, "replaced_sessions": self.replaced_sessions,
                "replaced_to": self.replaced_to,
                "digest": digest(record_hash({"rel": k, **v}) for k, v in self.files.items())}


class _Stop(Exception):
    pass


class _Done(Exception):
    pass


class MemvidMigration:
    def __init__(self, src_root: Path, dst_root: Path | None, src_redis, dst_redis, source_user: str,
                 target_user: str, *, log: Log, run_id: str, dry_run: bool, retention_days: int | None,
                 resync: bool = False, overwrite_existing: bool = False, owner_uid: int = MODULE_26_UID,
                 now: float | None = None):
        self.src_root, self.dst_root = src_root, dst_root
        self.owner_uid = owner_uid
        self.overwrite_existing = overwrite_existing
        self.replacing = False                # overwrite_existing found something to move aside
        self.foreign: list[str] = []          # the target files it moves
        self.src_redis, self.dst_redis = src_redis, dst_redis
        self.log, self.run_id, self.dry_run, self.resync = log, run_id, dry_run, resync
        # 0 days: every session counts as expired. Reached only once the operator confirmed it (__main__._memvid):
        # v0.4 itself never purged on it, because Module 26's expiry endpoint takes older_than_days >= 1.
        self.expire_all = retention_days == 0
        self.cutoff = (now or time.time()) - retention_days * 86400 if (retention_days or 0) > 0 else None
        self.result = MemvidResult(source_user, target_user)
        self.src_dir = src_root / f"user_{source_user}"
        self.dst_dir = dst_root / f"user_{target_user}" if dst_root else None

    async def run(self) -> MemvidResult:
        r = self.result
        try:
            if not self.src_dir.is_dir():
                r.status = "no_data"
                raise _Done
            files = self._plan_files()
            ledger = self._check_target()
            await self._plan_index()
            if self.replacing:
                await self._plan_replace(ledger)
            if not self.dry_run:
                if self.replacing:
                    await self._replace(ledger)
                self._copy(files, ledger)
                await self._write_index()
                self._write_ledger(ledger, completed=True)
            r.status = "dry_run" if self.dry_run else "done"
        except _Done:
            pass
        except _Stop as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                       # noqa: BLE001 -- one user's failure must not stop the others
            r.status, r.reason = "failed", f"{type(exc).__name__}: {str(exc)[:200]}"
        self.log.event("memvid_user", level=outcome_level(r.status),
                       source=user_ref(r.source_user), target=user_ref(r.target_user), status=r.status, why=r.reason,
                       files=len(r.files), migrated=r.migrated, unchanged=r.unchanged, excluded=dict(r.excluded),
                       index_rebuilt=r.index_rebuilt, conflicts=len(r.conflicts),
                       replaced_files=r.replaced_files, replaced_sessions=r.replaced_sessions)
        return r

    # ── source ────────────────────────────────────────────────────────────────
    def _plan_files(self) -> list[str]:
        r = self.result
        rels = sorted(p.relative_to(self.src_dir).as_posix() for p in self.src_dir.rglob("*") if p.is_file())
        locks = [x for x in rels if kind_of(x) == "lock"]
        if locks:
            r.excluded["lock_file"] += len(locks)
            rels = [x for x in rels if x not in set(locks)]
        unknown = [x for x in rels if kind_of(x) == "other"]
        if unknown:
            raise _Stop(f"{len(unknown)} files of a kind nobody classified, e.g. {unknown[:3]}")
        newest: dict[str, float] = {}
        for rel in rels:
            sid = session_of(rel)
            if sid is not None and rel.endswith(".mv2"):
                newest[sid] = max(newest.get(sid, 0.0), (self.src_dir / rel).stat().st_mtime)
        self.expired = set(newest) if self.expire_all else {sid for sid, m in newest.items()
                                                            if self.cutoff is not None and m < self.cutoff}
        r.retention_zero_sessions = len(self.expired) if self.expire_all else 0
        self.newest = newest
        keep = []
        for rel in rels:
            sid = session_of(rel)
            if sid is not None and sid in self.expired:
                r.excluded["retention_zero" if self.expire_all else "expired"] += 1
                if self.expire_all:
                    r.retention_zero_bytes += (self.src_dir / rel).stat().st_size
                continue
            st = (self.src_dir / rel).stat()
            r.files[rel] = {"sha256": sha256_file(self.src_dir / rel), "size": st.st_size, "mtime": st.st_mtime}
            keep.append(rel)
        return keep

    async def _plan_index(self) -> None:
        """Index entries of every migrated session, from the source index or (missing there) the files."""
        r, src = self.result, self.source_user
        scores = dict(await self.src_redis.zrange(f"memory:sessions:{src}", 0, -1, withscores=True))
        for sid in sorted(self.newest):
            if sid in self.expired:
                continue
            created = await self.src_redis.get(f"memory:session:{src}:{sid}:created_at")
            turns = await self.src_redis.get(f"memory:session:{src}:{sid}:turn_count")
            if sid not in scores:
                r.index_rebuilt += 1
            r.sessions[sid] = {"last_active_at": scores.get(sid, self.newest[sid]), "created_at": created,
                               "turn_count": turns}

    @property
    def source_user(self) -> str:
        return self.result.source_user

    # ── target ────────────────────────────────────────────────────────────────
    def _check_target(self) -> dict[str, Any]:
        if self.dst_dir is None:
            return {}
        if not self.dry_run and os.geteuid() != self.owner_uid:
            raise _Stop(f"running as uid {os.geteuid()}, not as Module 26's uid {self.owner_uid}; "
                        "files would be unreadable to it")
        if not self.dst_dir.exists():
            return {}
        if self.dst_dir.stat().st_uid != self.owner_uid:     # a dry run says so too: the run would stop here
            raise _Stop(f"the target directory belongs to uid {self.dst_dir.stat().st_uid}, "
                        f"not to Module 26's uid {self.owner_uid}")
        ledger_path = self.dst_dir / LEDGER_FILE
        ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
        foreign = [p for p in self.dst_dir.rglob("*") if p.is_file() and not own_file(p)
                   and kind_of(p.relative_to(self.dst_dir).as_posix()) != "lock"
                   and p.relative_to(self.dst_dir).as_posix() not in ledger.get("files", {})]
        unfinished = bool(ledger.get("replaced")) and not ledger.get("completed_at")   # a move left halfway
        if unfinished and not self.overwrite_existing:
            raise _Stop("an earlier --memvid-overwrite-existing run did not finish; run it again with that option")
        if self.overwrite_existing and (unfinished or (foreign and not ledger)):
            self.replacing = True
            self.foreign = sorted(p.relative_to(self.dst_dir).as_posix() for p in foreign)
        elif not ledger and foreign:
            raise _Stop("the target directory already holds files this migration did not write "
                        "(--memvid-overwrite-existing moves them aside)")
        if ledger and ledger.get("source_user_hash") != id_hash(self.source_user):
            raise _Stop("the target directory was filled from another source user")
        if ledger.get("completed_at") and not self.resync:
            self.result.status = "already_completed"
            self.result.reason = f"already completed at {ledger['completed_at']} (--resync applies the source again)"
            raise _Done
        return ledger

    def _copy(self, files: list[str], ledger: dict[str, Any]) -> None:
        r = self.result
        self.dst_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.dst_dir, 0o700)
        ledger.setdefault("files", {})
        if not ledger.get("source_user_hash"):                # nobody holds this directory yet: claim it
            self._take_claim()
        self._write_ledger(ledger, completed=False)           # the claim goes first
        for rel in files:
            want = r.files[rel]
            dst = self.dst_dir / rel
            if dst.exists():
                have = sha256_file(dst)
                if have == want["sha256"]:
                    os.utime(dst, (want["mtime"], want["mtime"]))
                    r.unchanged += 1
                    ledger["files"][rel] = want["sha256"]
                    continue
                if ledger["files"].get(rel) != have:
                    r.conflicts.append(f"{rel}: changed on the target since it was migrated; not overwritten")
                    continue
            dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.migrating")
            shutil.copyfile(self.src_dir / rel, tmp)
            os.chmod(tmp, 0o600)
            os.utime(tmp, (want["mtime"], want["mtime"]))          # keep the retention clock
            if sha256_file(tmp) != want["sha256"]:
                tmp.unlink()
                raise RuntimeError(f"{rel}: checksum changed while copying")
            os.replace(tmp, dst)
            r.migrated += 1
            ledger["files"][rel] = want["sha256"]
            self._write_ledger(ledger, completed=False)

    async def _plan_replace(self, ledger: dict[str, Any]) -> None:
        """What --memvid-overwrite-existing moves aside: the foreign files and every session index entry of the
        target user (none of them is this tool's: the index is written only after the files)."""
        r, dst = self.result, self.result.target_user
        self.replace_sids = sorted(set(await self.dst_redis.zrange(f"memory:sessions:{dst}", 0, -1))
                                   | {sid for rel in self.foreign if (sid := session_of(rel)) is not None})
        r.replaced_files, r.replaced_sessions = len(self.foreign), len(self.replace_sids)
        r.replaced_to = (ledger.get("replaced") or {}).get("to") or f".migration-replaced/user_{dst}-{self.run_id}"

    async def _replace(self, ledger: dict[str, Any]) -> None:
        r, dst = self.result, self.result.target_user
        if not ledger.get("source_user_hash"):            # claim first: a second run stops before anything moves
            self._take_claim()
            ledger.update({"source_user_hash": id_hash(self.source_user), "run_id": self.run_id, "files": {}})
        ledger["replaced"] = {"to": r.replaced_to, "files": (ledger.get("replaced") or {}).get("files", 0)}
        self._write_ledger(ledger, completed=False)       # where they go is on record before the first one moves
        aside = self.dst_root / r.replaced_to
        aside.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(aside.parent, 0o700)
        scores = dict(await self.dst_redis.zrange(f"memory:sessions:{dst}", 0, -1, withscores=True))
        saved = {sid: {"last_active_at": scores.get(sid),
                       "created_at": await self.dst_redis.get(f"memory:session:{dst}:{sid}:created_at"),
                       "turn_count": await self.dst_redis.get(f"memory:session:{dst}:{sid}:turn_count")}
                 for sid in self.replace_sids}
        index_file = aside / f"redis-index-{self.run_id}.json"
        index_file.write_text(json.dumps({"user": dst, "sessions": saved}, indent=1), encoding="utf-8")
        os.chmod(index_file, 0o600)
        for rel in self.foreign:
            to = aside / rel
            to.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if to.exists():
                raise _Stop(f"{rel}: already in {r.replaced_to}; not moved over it")
            os.rename(self.dst_dir / rel, to)             # same filesystem: bytes and mtime stay
            ledger["replaced"]["files"] += 1
        self._write_ledger(ledger, completed=False)
        for sid in self.replace_sids:
            await self.dst_redis.zrem(f"memory:sessions:{dst}", sid)
            await self.dst_redis.delete(f"memory:session:{dst}:{sid}:created_at",
                                        f"memory:session:{dst}:{sid}:turn_count")

    async def _write_index(self) -> None:
        dst = self.result.target_user
        for sid, e in self.result.sessions.items():
            await self.dst_redis.zadd(f"memory:sessions:{dst}", {sid: float(e["last_active_at"])})
            for key in ("created_at", "turn_count"):
                if e[key] is not None:
                    await self.dst_redis.set(f"memory:session:{dst}:{sid}:{key}", e[key], nx=True)

    def _take_claim(self) -> None:
        """Write the claim to a file of this run's own, then hard-link it as the ledger: the link fails if a ledger
        exists, so of two runs that both found the directory unclaimed only one gets it, and the ledger is never
        seen half written. The other run stops here, before copying anything."""
        tmp = self.dst_dir / f".{LEDGER_FILE}.{self.run_id}.claim"
        tmp.write_text(json.dumps({"source_user_hash": id_hash(self.source_user), "run_id": self.run_id,
                                   "files": {}}), encoding="utf-8")
        os.chmod(tmp, 0o600)
        try:
            os.link(tmp, self.dst_dir / LEDGER_FILE)
        except FileExistsError:
            raise _Stop("another run claimed the target directory first") from None
        finally:
            tmp.unlink(missing_ok=True)

    def _write_ledger(self, ledger: dict[str, Any], completed: bool) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ledger.update({"source_user_hash": id_hash(self.source_user), "tool_version": TOOL_VERSION,
                       "run_id": self.run_id, "first_started_at": ledger.get("first_started_at") or now,
                       "completed_at": now if completed else None})
        tmp = self.dst_dir / f".{LEDGER_FILE}.{self.run_id}.tmp"
        tmp.write_text(json.dumps(ledger, indent=1), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.dst_dir / LEDGER_FILE)


async def reconcile(dst_root: Path, dst_redis, plan: MemvidResult) -> dict[str, Any]:
    """The planned files (sha256 and mtime) and session index entries, against the target."""
    dst_dir = dst_root / f"user_{plan.target_user}"
    missing, changed, mtime_moved = [], [], []
    for rel, want in plan.files.items():
        p = dst_dir / rel
        if not p.exists():
            missing.append(rel)
        elif sha256_file(p) != want["sha256"]:
            changed.append(rel)
        elif abs(p.stat().st_mtime - want["mtime"]) > 1:
            mtime_moved.append(rel)
    have = dict(await dst_redis.zrange(f"memory:sessions:{plan.target_user}", 0, -1, withscores=True))
    unlisted = sorted(sid for sid in plan.sessions if sid not in have)
    extra = sorted(p.relative_to(dst_dir).as_posix() for p in dst_dir.rglob("*")
                   if p.is_file() and not own_file(p)
                   and kind_of(p.relative_to(dst_dir).as_posix()) != "lock"
                   and p.relative_to(dst_dir).as_posix() not in plan.files) if dst_dir.exists() else []
    return {"source_user": plan.source_user, "target_user": plan.target_user,
            "match": not (missing or changed or mtime_moved or unlisted or extra),
            "files": len(plan.files), "missing_in_target": len(missing), "changed": len(changed),
            "mtime_moved": len(mtime_moved), "sessions_not_listed": len(unlisted),
            "unexpected_in_target": len(extra), "examples": (missing + changed + mtime_moved + extra)[:5]}


async def retention_days(conn) -> int | None:
    """GD-3's memvid_sessions window, when it auto-deletes (none without the policy table)."""
    if await conn.fetchval("SELECT to_regclass('public.gdpr_retention_policies')") is None:
        return None
    row = await conn.fetchrow("SELECT retention_days, auto_delete FROM gdpr_retention_policies "
                              "WHERE data_category = 'memvid_sessions'")
    return row["retention_days"] if row and row["auto_delete"] else None
