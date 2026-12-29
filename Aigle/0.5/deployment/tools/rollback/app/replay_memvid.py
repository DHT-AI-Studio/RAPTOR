"""Module 26 memory, replayed: v0.5 -> v0.4.

The .mv2 files were copied byte for byte in the forward move (their frames are never parsed), and
Module 26 lists a user's sessions from Redis -- not from the directory -- so replay copies both:
the files, and the session index that makes them visible. Files keep their mtime (a fresh one would
restart the retention clock); lock files are not copied.

Source and target roots must be reachable as local paths from where the tool runs (the v0.5 volume
mounted, the v0.4 volume writable). Files must end up owned by Module 26's user (uid 10026): the
tool refuses to write when it does not run as that uid, or when the target user directory belongs
to another.

What v0.4 holds and v0.5 does not is kept: v0.5 records no memory deletion. v0.4 is read-only
while v0.5 is live, so a v0.4 file that differs from v0.5's is the same session grown on v0.5: it is replaced, the v0.4 copy moved aside beside it (`.<name>.v04-before-
rollback`, never deleted), and the index takes v0.5's values (created_at, turn_count). Every file
the replay writes gets a `.<name>.rollback-sha256` marker, so a later run replaces a file it wrote
itself (the session grew again on v0.5) but never one v0.4 changed since; a session whose file
ends in conflict keeps its v0.4 index entry.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODULE_26_UID = 10026                 # memsvc in Module 26's Dockerfile


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_lock(rel: str) -> bool:
    """Module 26's <store>.mv2.lock (empty, flocked around writes) -- never copied."""
    return rel.endswith(".mv2.lock")


_SESSION_FILE = re.compile(r"session_(.+)_\d+\.mv2")
# a shard or its sidecar: Module 26 names the sidecar Path(mv2).with_suffix(".meta.json")
_SESSION_ANY = re.compile(r"session_(.+)_\d+\.(?:mv2|meta\.json)")


def _group(rel: str) -> str:
    """What must stay consistent with a file: its session, else the shard plus its sidecar."""
    if m := _SESSION_ANY.fullmatch(rel):
        return f"session:{m.group(1)}"
    return re.sub(r"\.(?:mv2|meta\.json)$", "", rel)


def _ours(marker: Path) -> set[str]:
    """The contents a rollback run wrote (two while a replace was in flight)."""
    return set(marker.read_text().split())


@dataclass
class ReplayResult:
    source_user: str                      # the v0.5 user being replayed
    target_user: str                      # the v0.4 user it maps to
    status: str = "pending"               # done | dry_run | no_data | stopped | failed
    reason: str | None = None
    files: dict[str, dict[str, Any]] = field(default_factory=dict)   # rel -> {sha256, size, mtime}
    sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    replayed: int = 0
    overwritten: int = 0                  # grown on v0.5: replaced, the v0.4 copy set aside
    set_aside: list[str] = field(default_factory=list)        # v0.4 copies moved aside: delete once verified
    unchanged: int = 0
    excluded: Counter = field(default_factory=Counter)
    conflicts: list[str] = field(default_factory=list)
    deleted_on_v04: list[str] = field(default_factory=list)   # sessions v0.4 removed after a run wrote them

    def as_dict(self) -> dict[str, Any]:
        return {"store": "memvid", "source_user": self.source_user, "target_user": self.target_user,
                "status": self.status, "reason": self.reason, "files": len(self.files),
                "bytes": sum(f["size"] for f in self.files.values()), "sessions": len(self.sessions),
                "replayed": self.replayed, "overwritten": self.overwritten, "unchanged": self.unchanged,
                "excluded": dict(self.excluded), "conflicts": self.conflicts[:20],
                "deleted_on_v04": self.deleted_on_v04[:20]}


class ReplayMemvid:
    """Replay one v0.5 user's MemVID files and session index into v0.4."""

    def __init__(self, src_root: Path, dst_root: Path | None, src_redis, dst_redis, source_user: str,
                 target_user: str, *, dry_run: bool, owner_uid: int = MODULE_26_UID):
        self.src_root, self.dst_root = src_root, dst_root
        self.src_redis, self.dst_redis = src_redis, dst_redis
        self.owner_uid, self.dry_run = owner_uid, dry_run
        self.source_user, self.target_user = source_user, target_user
        self.src_dir = src_root / f"user_{source_user}"
        self.dst_dir = dst_root / f"user_{target_user}" if dst_root else None
        self.result = ReplayResult(source_user, target_user)
        self._conflicted: set[str] = set()

    async def run(self) -> ReplayResult:
        r = self.result
        try:
            if not self.src_dir.is_dir():
                r.status = "no_data"
                return r
            self._plan_files()
            await self._plan_index()
            if self.dst_root is not None:
                self._check_target()
                if self.dry_run:
                    bad, gone = self._conflict_groups() if self.dst_dir.exists() else (set(), set())
                    r.deleted_on_v04 += sorted(gone)
                    r.conflicts += [f"{rel}: its session changed in v0.4 since an earlier rollback run"
                                    for rel in r.files if _group(rel) in bad]
                else:
                    self._copy()
                    await self._write_index()
                    # a conflicted file stayed v0.4's: out of the plan, so the check does not fail it
                    # on every re-run; it is reported in conflicts for the operator
                    for rel in self._conflicted:
                        r.files.pop(rel, None)
                        if m := _SESSION_ANY.fullmatch(rel):
                            r.sessions.pop(m.group(1), None)
            r.status = "dry_run" if self.dry_run else "done"
        except _Stop as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                        # noqa: BLE001 -- one user's failure must not stop the others
            r.status, r.reason = "failed", f"{type(exc).__name__}: {str(exc)[:200]}"
        return r

    def _plan_files(self) -> None:
        r = self.result
        for p in sorted(self.src_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.src_dir).as_posix()
            if is_lock(rel):
                r.excluded["lock_file"] += 1
                continue
            if p.name.startswith("."):
                # the forward tool's ledger / temps / partials, a rollback's markers and set-asides:
                # tool bookkeeping, never Module 26 data -- copied over, a re-migration would stop on it
                r.excluded["tool_file"] += 1
                continue
            st = p.stat()
            r.files[rel] = {"sha256": sha256_file(p), "size": st.st_size, "mtime": st.st_mtime}

    async def _plan_index(self) -> None:
        """Every session's index entry: from the v0.5 index or, for a session file the index lacks
        (Redis lost keys), scored by its newest shard's mtime -- as the forward tool does."""
        r, src = self.result, self.source_user
        scores = dict(await self.src_redis.zrange(f"memory:sessions:{src}", 0, -1, withscores=True))
        file_only: dict[str, float] = {}
        for rel, f in r.files.items():
            if (m := _SESSION_FILE.fullmatch(rel)) and m.group(1) not in scores:
                file_only[m.group(1)] = max(f["mtime"], file_only.get(m.group(1), 0.0))
        scores.update(file_only)
        for sid in sorted(scores):
            created = await self.src_redis.get(f"memory:session:{src}:{sid}:created_at")
            turns = await self.src_redis.get(f"memory:session:{src}:{sid}:turn_count")
            r.sessions[sid] = {"last_active_at": scores[sid], "created_at": created, "turn_count": turns}

    def _check_target(self) -> None:
        # on a dry run too, read-only: 26 runs last, so the real run would stop only after the
        # other legs had written
        if os.geteuid() != self.owner_uid:
            raise _Stop(f"running as uid {os.geteuid()}, not as Module 26's uid {self.owner_uid}; "
                        "files would be unreadable to it")
        if self.dst_dir.exists() and self.dst_dir.stat().st_uid != self.owner_uid:
            raise _Stop(f"the target directory belongs to uid {self.dst_dir.stat().st_uid}, "
                        f"not to Module 26's uid {self.owner_uid}")

    def _is_conflict(self, rel: str, want: dict[str, Any]) -> bool:
        """v0.4 changed the file after an earlier run set its original aside: not ours to replace."""
        dst = self.dst_dir / rel
        marker = dst.with_name(f".{dst.name}.rollback-sha256")
        if not dst.exists():
            return False                    # deleted on v0.4: _deleted() decides per session
        have = sha256_file(dst)
        if have == want["sha256"]:
            return False
        if marker.exists():                 # a run wrote it: any other content is v0.4's change
            return have not in _ours(marker)
        return dst.with_name(f".{dst.name}.v04-before-rollback").exists()

    def _deleted(self, rel: str) -> bool:
        """A run wrote it and no replace is in flight (no temp copy), and it is gone: v0.4 deleted it."""
        dst = self.dst_dir / rel
        return (not dst.exists() and dst.with_name(f".{dst.name}.rollback-sha256").exists()
                and not dst.with_name(f".{dst.name}.rollback").exists())

    def _conflict_groups(self) -> tuple[set[str], set[str]]:
        """(conflicted, deleted on v0.4) sessions. Read-only, for the real run and the dry run alike.
        Decided per session: one conflicted shard keeps every shard of that session v0.4's, or it
        would be half v0.5, half v0.4. A session v0.4 removed whole (its retention sweep, a user's
        delete) is v0.4's decision: not brought back, and not a conflict."""
        r = self.result
        bad = {_group(rel) for rel, want in r.files.items() if self._is_conflict(rel, want)}
        groups: dict[str, list[bool]] = {}
        for rel in r.files:
            groups.setdefault(_group(rel), []).append(self._deleted(rel))
        gone = {g for g, d in groups.items() if all(d)}
        bad |= {g for g, d in groups.items() if any(d) and not all(d)}     # partly deleted
        # a shard or sidecar only v0.4 has (it grew the session): v0.4's index entry must stand
        bad |= {_group(p.name) for p in self.dst_dir.iterdir()
                if _SESSION_ANY.fullmatch(p.name) and p.name not in r.files}
        return bad, gone - bad

    def _copy(self) -> None:
        r = self.result
        self.dst_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.dst_dir, 0o700)
        bad, gone = self._conflict_groups()
        r.deleted_on_v04 += sorted(gone)
        # a set-aside an earlier run left (it may have died between the two renames): listed too
        for rel in r.files:
            left = (self.dst_dir / rel).with_name(f".{Path(rel).name}.v04-before-rollback")
            if left.exists() and str(left) not in r.set_aside:
                r.set_aside.append(str(left))
        for rel, want in r.files.items():
            if _group(rel) in gone:
                self._conflicted.add(rel)       # left out like a conflict, but not one
                continue
            if _group(rel) in bad:
                self._conflicted.add(rel)
                r.conflicts.append(f"{rel}: its session changed in v0.4 since an earlier rollback run; "
                                   "not overwritten")
                continue
            dst = self.dst_dir / rel
            aside = None
            marker = dst.with_name(f".{dst.name}.rollback-sha256")
            if dst.exists():
                have = sha256_file(dst)
                if have == want["sha256"]:
                    os.utime(dst, (want["mtime"], want["mtime"]))
                    if not marker.exists() or marker.read_text().split() != [have]:
                        marker.write_text(have)        # a run that died before its marker
                        os.chmod(marker, 0o600)
                    r.unchanged += 1
                    continue
                written_by_us = marker.exists() and have in _ours(marker)
                if not written_by_us:
                    aside = dst.with_name(f".{dst.name}.v04-before-rollback")
            dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.rollback")
            shutil.copyfile(self.src_dir / rel, tmp)
            os.chmod(tmp, 0o600)
            os.utime(tmp, (want["mtime"], want["mtime"]))          # keep the retention clock
            if sha256_file(tmp) != want["sha256"]:
                tmp.unlink()
                raise RuntimeError(f"{rel}: checksum changed while copying")
            if dst.exists():
                r.overwritten += 1
            if aside is not None:
                os.replace(dst, aside)
                if str(aside) not in self.result.set_aside:
                    self.result.set_aside.append(str(aside))
            # two-phase: while the replace is pending both contents are ours, so a crash on
            # either side of it leaves no false conflict
            old = [have] if dst.exists() and aside is None else []
            marker.write_text("\n".join([*old, want["sha256"]]))
            os.chmod(marker, 0o600)
            os.replace(tmp, dst)
            marker.write_text(want["sha256"])
            r.replayed += 1

    def _conflicted_sessions(self) -> set[str]:
        # by exact session id: a prefix match would take session "a" for a conflict of "a_b"
        return {m.group(1) for rel in self._conflicted if (m := _SESSION_ANY.fullmatch(rel))}

    async def _write_index(self) -> None:
        dst = self.target_user
        for sid, e in self.result.sessions.items():
            if sid in self._conflicted_sessions():
                continue                    # its file stayed v0.4's: keep v0.4's index entry
            await self.dst_redis.zadd(f"memory:sessions:{dst}", {sid: float(e["last_active_at"])})
            for key in ("created_at", "turn_count"):
                k = f"memory:session:{dst}:{sid}:{key}"
                if e[key] is not None:
                    await self.dst_redis.set(k, e[key])
                else:
                    # v0.5 lost it: v0.4's pre-cutover value would number new turns over the
                    # replayed ones; without the key Module 26 re-syncs it from the shards
                    await self.dst_redis.delete(k)

    async def target_state(self) -> tuple[dict[str, str], set[str]]:
        """What v0.4 holds now: rel -> sha256 of the file, and the session ids the v0.4 index lists
        -- a re-query for verify.check_memvid, not the write's own claim."""
        files: dict[str, str] = {}
        if self.dst_dir is not None and self.dst_dir.is_dir():
            for p in sorted(self.dst_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(self.dst_dir).as_posix()
                if is_lock(rel) or rel.endswith((".v04-before-rollback", ".rollback-sha256")):
                    continue
                files[rel] = sha256_file(p)
        sessions: set[str] = set()
        if self.dst_redis is not None:
            sessions = {str(s) for s in await self.dst_redis.zrange(f"memory:sessions:{self.target_user}", 0, -1)}
        return files, sessions


class _Stop(Exception):
    pass
