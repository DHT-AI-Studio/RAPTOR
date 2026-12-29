"""Module 25's per-user ArcadeDB databases (user_<sub>): the personal index and the face/identity layer.

Migrated record by record, not as a database file, because a user's records move to another tenant
name, expired sources are left out, and both sides must be compared afterwards.

Per user:
1. Every type in the source database must be in KEYS or EDGES. An unknown type stops the user: it
   was never classified, so nobody decided whether it may move.
2. The target database is created by the v0.5 Module 25 (POST /internal/db/init), so its schema is
   v0.5's own. The tool only adds types v0.5 does not create, plus its two bookkeeping types:
   - MigrationLedger: the claim (which source user this database was filled from -- as a SHA-256, never
     the raw id --, when, by which tool version): the provenance of everything in it;
   - MigrationEdge: one row per edge the tool created, written in the same transaction as the edge.
   A target that already holds data, or is claimed by another source user, stops the user.
3. Vertices and documents are copied by their unique key with UPSERT, in pages; a page whose records
   are already identical in the target is not written again. Re-running therefore duplicates nothing
   and resumes where a failed run stopped.
4. Edges are matched by their endpoints' keys. An edge is created only if no MigrationEdge row has its
   migration_id (type, endpoint keys and properties hashed), so a re-run never adds a second copy.
5. Left out, and counted by reason:
   - expired: everything of a source whose SourceExpiry has passed (state expired/deleted or
     expires_at in the past) -- Source, Chunks, faces, temporal facts and jobs, and entities that only
     expired sources mention;
   - foreign_owner: a record whose branch_id names someone other than this user;
   - endpoint_not_migrated: an edge whose endpoint was left out;
   - no_key: a record without its unique key (cannot be matched, so cannot be copied idempotently);
   - duplicate: a second identical edge between the same two records.
6. branch_id fields (TemporalJob, SourceExpiry) are rewritten to the target user. Everything else is
   copied as it is: timestamps, statuses (archived stays archived), identity states (merged/deleted),
   undo history, extractor/model versions -- the provenance of the index.

Vector and full-text indexes are maintained by ArcadeDB as records are inserted; there is no separate
reindex step.
"""
from __future__ import annotations

import hashlib
import random
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from app import TOOL_VERSION
from app.arcade import Arcade, ArcadeError, ident
from app.checksum import canonical, digest, record_hash
from app.logs import Log, id_hash, outcome_level, user_ref
from app.mapping import db_name_for

# Every type Module 25 creates, with the property that identifies a record across hosts. Order matters
# only for TemporalJob (read before TemporalJobSegment, whose source version comes from its job).
KEYS: dict[str, str] = {
    "Source": "version_id",
    "Chunk": "chunk_id",
    "Entity": "entity_id",
    "TemporalFact": "fact_id",
    "FaceTrace": "trace_id",
    "Face": "face_id",
    "FaceGroup": "group_id",
    "Identity": "identity_id",
    "IdentityHistory": "history_id",
    "SourceExpiry": "version_id",
    "TemporalJob": "job_key",
    "TemporalJobSegment": "segment_key",
    "TemporalReasoning": "source_version_id",
    "TemporalCandidate": "candidate_id",
}
EDGES = ("HAS_CHUNK", "MENTIONS", "RELATION", "CO_OCCURS_WITH", "HAS_TEMPORAL_FACT", "OBSERVED_IN",
         "MENTIONED_IN", "TRACE_IN_SOURCE", "HAS_KEY_FACE", "TRACE_IN_GROUP", "GROUP_OF_IDENTITY",
         "HAS_PROFILE_FACE")
# The source version a record belongs to (it goes when that source has expired).
VERSION_FIELD = {"Source": "version_id", "Chunk": "version_id", "FaceTrace": "version_id", "Face": "version_id",
                 "FaceGroup": "version_id", "TemporalFact": "source_version_id", "SourceExpiry": "version_id",
                 "TemporalJob": "source_version_id", "TemporalReasoning": "source_version_id",
                 "TemporalCandidate": "source_version_id"}
EDGE_VERSION_FIELDS = ("source_version_id", "version_id")
OWNER_FIELDS = {"TemporalJob": "branch_id", "SourceExpiry": "branch_id"}
# TMP-3's temporal_backfill (Module 25), which runs on v0.5 after the migration, rewrites exactly these
# TemporalFact properties (its _DATE_PROPS; a unit test keeps the two lists in step). It keeps the
# original strings in time_start_raw / time_end_raw and stamps migration_version.
BACKFILL_PROPS = ("time_start", "time_end", "time_start_raw", "time_end_raw", "s_state", "e_state",
                  "s_lo", "s_hi", "e_lo", "e_hi", "precision", "timezone", "timeline_id", "axis", "time_unit",
                  "normalizer_version", "migration_version", "quarantine_reason", "requires_reextraction",
                  "reextraction_reason")
LEDGER = "MigrationLedger"
EDGE_LEDGER = "MigrationEdge"
BOOKKEEPING = (LEDGER, EDGE_LEDGER)


class StopUser(Exception):
    """This user cannot be migrated; the reason goes to the report and nothing more is written."""


class AlreadyCompleted(StopUser):
    """A finished user is not migrated again unless --resync: after cutover the target is the system of
    record, and re-applying the source would undo what users changed since."""


@dataclass
class TypeStats:
    source: int = 0                      # records read from the source
    migrated: int = 0                    # written (dry run: would be written)
    unchanged: int = 0                   # already identical in the target
    excluded: Counter = field(default_factory=Counter)
    hashes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "migrated": self.migrated, "unchanged": self.unchanged,
                "excluded": dict(self.excluded), "count": len(self.hashes), "digest": digest(self.hashes)}


@dataclass
class UserResult:
    source_user: str
    target_user: str
    source_database: str
    target_database: str
    status: str = "pending"              # done | dry_run | no_data | stopped | failed | already_completed
    reason: str | None = None
    types: dict[str, TypeStats] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"store": "arcadedb_personal", "source_user": self.source_user, "target_user": self.target_user,
                "source_database": self.source_database, "target_database": self.target_database,
                "status": self.status, "reason": self.reason,
                "types": {t: s.as_dict() for t, s in self.types.items() if s.source}}


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("@")}


def comparable(t: str, rec: dict[str, Any]) -> dict[str, Any]:
    """The form a record is compared and hashed in. A TemporalFact is compared by its original dates,
    not the normalised ones: on a backfilled fact (migration_version set) they are time_start_raw /
    time_end_raw, otherwise time_start / time_end themselves. The properties the backfill derives are
    left out. So a fact the v0.5 backfill has normalised still equals its v0.4 source: a re-run does not
    write the legacy strings back over it, and reconcile does not report it as changed."""
    if t != "TemporalFact":
        return rec
    backfilled = rec.get("migration_version")
    out = {k: v for k, v in rec.items() if k not in BACKFILL_PROPS}
    out["time_start"] = rec.get("time_start_raw") if backfilled else rec.get("time_start")
    out["time_end"] = rec.get("time_end_raw") if backfilled else rec.get("time_end")
    return out


def _hash(t: str, rec: dict[str, Any]) -> str:
    return record_hash(comparable(t, rec))


def edge_id(edge_type: str, out_ref: tuple[str, str], in_ref: tuple[str, str], props: dict[str, Any]) -> str:
    return hashlib.sha256(canonical({"type": edge_type, "out": list(out_ref), "in": list(in_ref),
                                     "props": props}).encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


Provision = Callable[[str], Awaitable[None]]


def m25_provisioner(personal_db_url: str, timeout: float = 120.0) -> Provision:
    """Have the v0.5 Module 25 create the user's database with its own schema (idempotent)."""
    async def provision(target_user: str) -> None:
        async with httpx.AsyncClient(timeout=timeout) as http:
            r = await http.post(f"{personal_db_url}/internal/db/init", headers={"X-User-ID": target_user})
            if r.status_code >= 400:
                raise StopUser(f"target Module 25 /internal/db/init answered HTTP {r.status_code}")
    return provision


class UserMigration:
    def __init__(self, src: Arcade, dst: Arcade | None, source_user: str, target_user: str, *, log: Log,
                 run_id: str, dry_run: bool, batch: int = 200, provision: Provision | None = None,
                 resync: bool = False, now_ms: int | None = None):
        self.src, self.dst = src, dst
        self.log, self.run_id, self.dry_run, self.batch = log, run_id, dry_run, batch
        self.provision, self.resync = provision, resync
        self.now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        self.result = UserResult(source_user, target_user, db_name_for(source_user), db_name_for(target_user))
        self.sdb, self.ddb = self.result.source_database, self.result.target_database
        self.target_exists = False
        self.dst_types: dict[str, str] = {}
        self.expired: set[str] = set()
        self.excluded_jobs: dict[str, str] = {}          # TemporalJob key -> why it was left out
        self.rid_keys: dict[str, tuple[str, str]] = {}   # source vertex @rid -> (type, key value), kept only

    # ── entry point ───────────────────────────────────────────────────────────
    async def run(self) -> UserResult:
        r = self.result
        try:
            if not await self.src.database_exists(self.sdb):
                r.status = "no_data"
                return r
            src_types = await self.src.types(self.sdb)
            unknown = sorted(t for t in src_types if t not in KEYS and t not in EDGES and t not in BOOKKEEPING)
            if unknown:
                raise StopUser(f"unclassified types in the source database: {unknown}")
            await self._prepare_target(src_types)
            self.expired = await self._expired_versions(src_types)
            for t in KEYS:
                if t in src_types:
                    await self._copy_records(t, src_types[t])
            for e in EDGES:
                if e in src_types:
                    await self._copy_edges(e)
            if not self.dry_run:
                await self._write_claim(completed=True)
            r.status = "dry_run" if self.dry_run else "done"
        except AlreadyCompleted as exc:
            r.status, r.reason = "already_completed", str(exc)
        except StopUser as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                    # noqa: BLE001 -- one user's failure must not stop the others
            r.status, r.reason = "failed", f"{type(exc).__name__}: {exc}"
        self.log.event("arcadedb_user", level=outcome_level(r.status),
                       source=user_ref(r.source_user), target=user_ref(r.target_user), status=r.status,
                       why=r.reason, counts={t: {"source": s.source, "migrated": s.migrated,
                                                 "unchanged": s.unchanged, "excluded": dict(s.excluded)}
                                             for t, s in r.types.items()})
        return r

    # ── target ────────────────────────────────────────────────────────────────
    async def _claim(self, types: dict[str, str] | None = None) -> dict[str, Any] | None:
        types = types if types is not None else await self.dst.types(self.ddb)
        if LEDGER not in types:
            return None
        rows = await self.dst.query(self.ddb, "SELECT FROM MigrationLedger WHERE ledger_key = 'claim'")
        return _strip(rows[0]) if rows else None

    async def _prepare_target(self, src_types: dict[str, str]) -> None:
        if self.dst is None:
            return                                              # dry run without a target: source only
        self.target_exists = await self.dst.database_exists(self.ddb)
        if not self.target_exists and self.dry_run:
            return
        if not self.target_exists:
            if self.provision is None:
                raise StopUser("no DST_PERSONAL_DB_URL to create the target database with")
            await self.provision(self.result.target_user)
            self.target_exists = True
        dst_types = await self.dst.types(self.ddb)
        claim = await self._claim(dst_types)
        if claim is not None and claim.get("source_user_hash") != id_hash(self.result.source_user):
            raise StopUser("the target database was filled from another source user")
        if claim is not None and claim.get("completed_at") and not self.resync:
            raise AlreadyCompleted(f"already completed at {claim['completed_at']} (--resync applies the source again)")
        if claim is None:
            for t in dst_types:
                if t not in BOOKKEEPING and await self.dst.count(self.ddb, t) > 0:
                    raise StopUser("the target database already holds data this migration did not write")
        mismatched = sorted(t for t, kind in src_types.items() if t in dst_types and dst_types[t] != kind)
        if mismatched:
            raise StopUser(f"types with a different kind in the target: {mismatched}")
        self.dst_types = dst_types
        if self.dry_run:
            return
        ddl: list[str] = []
        for t, kind in src_types.items():
            if t in dst_types or t in BOOKKEEPING:
                continue
            if kind not in ("vertex", "edge", "document"):
                raise StopUser(f"{t}: unknown kind {kind!r}")
            ddl.append(f"CREATE {kind.upper()} TYPE {ident(t)} IF NOT EXISTS")
            if t in KEYS:
                ddl += [f"CREATE PROPERTY {ident(t)}.{ident(KEYS[t])} IF NOT EXISTS STRING",
                        f"CREATE INDEX IF NOT EXISTS ON {ident(t)} ({ident(KEYS[t])}) UNIQUE"]
        ddl += ["CREATE DOCUMENT TYPE MigrationLedger IF NOT EXISTS",
                "CREATE PROPERTY MigrationLedger.ledger_key IF NOT EXISTS STRING",
                "CREATE INDEX IF NOT EXISTS ON MigrationLedger (ledger_key) UNIQUE",
                "CREATE DOCUMENT TYPE MigrationEdge IF NOT EXISTS",
                "CREATE PROPERTY MigrationEdge.migration_id IF NOT EXISTS STRING",
                "CREATE PROPERTY MigrationEdge.edge IF NOT EXISTS LINK (mandatory true, notnull true)",
                "CREATE INDEX IF NOT EXISTS ON MigrationEdge (migration_id) UNIQUE"]
        for stmt in ddl:
            await self.dst.command(self.ddb, stmt)
        self.dst_types = await self.dst.types(self.ddb)
        if claim is None:
            await self._take_claim()
        else:
            await self._write_claim(completed=False, previous=claim)

    async def _take_claim(self) -> None:
        """First claim of an empty target: an INSERT, so of two runs that both found it empty only one gets it --
        ledger_key is UNIQUE. The other stops here, before copying anything."""
        doc = {"ledger_key": "claim", "source_user_hash": id_hash(self.result.source_user),
               "target_user_hash": id_hash(self.result.target_user), "tool_version": TOOL_VERSION, "run_id": self.run_id,
               "first_started_at": _now_iso(), "started_at": _now_iso(), "completed_at": None}
        try:
            await self.dst.command(self.ddb, "INSERT INTO MigrationLedger CONTENT :c", {"c": doc})
        except ArcadeError:
            held = await self._claim()
            if held is not None and held.get("run_id") == self.run_id:
                return                                  # the insert went through; only its reply was lost
            if held is not None:
                raise StopUser("another run claimed this target database first") from None
            raise

    async def _write_claim(self, completed: bool, previous: dict[str, Any] | None = None) -> None:
        doc = {"ledger_key": "claim", "source_user_hash": id_hash(self.result.source_user),
               "target_user_hash": id_hash(self.result.target_user), "tool_version": TOOL_VERSION, "run_id": self.run_id,
               "first_started_at": (previous or {}).get("first_started_at") or _now_iso(),
               "started_at": _now_iso(), "completed_at": _now_iso() if completed else None}
        if completed:
            rows = await self.dst.query(self.ddb, "SELECT FROM MigrationLedger WHERE ledger_key = 'claim'")
            if rows:
                doc["first_started_at"] = rows[0].get("first_started_at") or doc["first_started_at"]
                doc["started_at"] = rows[0].get("started_at") or doc["started_at"]
        await self.dst.command(self.ddb, "UPDATE MigrationLedger CONTENT :c UPSERT WHERE ledger_key = 'claim'",
                               {"c": doc})

    # ── source policy ─────────────────────────────────────────────────────────
    async def _expired_versions(self, src_types: dict[str, str]) -> set[str]:
        if "SourceExpiry" not in src_types:
            return set()
        rows = await self.src.query(self.sdb, "SELECT version_id, state, expires_at FROM SourceExpiry")
        return {r["version_id"] for r in rows
                if r.get("state") != "pending" or (r.get("expires_at") or 0) <= self.now_ms}

    async def _entity_versions(self, keys: list[str]) -> dict[str, set[str]]:
        rows = await self.src.query(
            self.sdb, "SELECT entity_id, in('MENTIONS').version_id AS c, out('MENTIONED_IN').version_id AS s "
                      "FROM Entity WHERE entity_id IN :ks", {"ks": keys})
        return {r["entity_id"]: {v for v in (r.get("c") or []) + (r.get("s") or []) if v} for r in rows}

    def _exclusion(self, t: str, row: dict[str, Any], entity_versions: dict[str, set[str]]) -> str | None:
        if self.expired:
            vf = VERSION_FIELD.get(t)
            if vf and row.get(vf) in self.expired:
                return "expired"
            if t == "Entity":
                versions = entity_versions.get(row.get("entity_id"), set())
                if versions and versions <= self.expired:
                    return "expired"
        owner = OWNER_FIELDS.get(t)
        if owner and row.get(owner) not in (None, self.result.source_user):
            return "foreign_owner"
        if t == "TemporalJobSegment" and row.get("job_key") in self.excluded_jobs:
            return self.excluded_jobs[row["job_key"]]          # a segment goes with its job
        return None

    def _transform(self, t: str, row: dict[str, Any]) -> dict[str, Any]:
        rec = _strip(row)
        owner = OWNER_FIELDS.get(t)
        if owner and rec.get(owner) is not None:
            rec[owner] = self.result.target_user
        return rec

    # ── records ───────────────────────────────────────────────────────────────
    async def _copy_records(self, t: str, kind: str) -> None:
        key = KEYS[t]
        qt, qk = ident(t), ident(key)
        stats = self.result.types.setdefault(t, TypeStats())
        total = await self.src.count(self.sdb, t)
        last: Any = None
        while True:
            where = f"{qk} IS NOT NULL" + ("" if last is None else f" AND {qk} > :last")
            rows = await self.src.query(self.sdb, f"SELECT FROM {qt} WHERE {where} ORDER BY {qk} LIMIT {int(self.batch)}",  # nosec B608 -- names pass ident()
                                        {"last": last})
            if not rows:
                break
            last = rows[-1][key]
            entity_versions = await self._entity_versions([r[key] for r in rows]) if t == "Entity" and self.expired else {}
            keep: list[dict[str, Any]] = []
            for row in rows:
                stats.source += 1
                reason = self._exclusion(t, row, entity_versions)
                if reason:
                    stats.excluded[reason] += 1
                    if t == "TemporalJob":
                        self.excluded_jobs[row[key]] = reason
                    continue
                rec = self._transform(t, row)
                if kind == "vertex":
                    self.rid_keys[row["@rid"]] = (t, row[key])
                stats.hashes.append(_hash(t, rec))
                keep.append(rec)
            await self._write_records(t, key, keep, stats)
            if len(rows) < self.batch:
                break
        no_key = total - stats.source
        if no_key:
            nulls = (await self.src.query(self.sdb, f"SELECT count(*) AS n FROM {qt} WHERE {qk} IS NULL"))[0]["n"]  # nosec B608 -- names pass ident()
            if nulls != no_key:
                raise StopUser(f"{t}: {no_key - nulls} records share a key value; they cannot be matched one to one")
            stats.excluded["no_key"] += nulls
            stats.source += nulls

    async def _existing_hashes(self, t: str, key: str, keys: list[Any]) -> dict[Any, str]:
        if self.dst is None or not self.target_exists or not keys:
            return {}
        if t not in self.dst_types:
            return {}
        rows = await self.dst.query(self.ddb, f"SELECT FROM {ident(t)} WHERE {ident(key)} IN :ks", {"ks": keys})  # nosec B608 -- names pass ident()
        return {r[key]: _hash(t, _strip(r)) for r in rows}

    async def _write_records(self, t: str, key: str, keep: list[dict[str, Any]], stats: TypeStats) -> None:
        existing = await self._existing_hashes(t, key, [r[key] for r in keep])
        todo = [r for r in keep if existing.get(r[key]) != _hash(t, r)]
        stats.unchanged += len(keep) - len(todo)
        stats.migrated += len(todo)
        if self.dry_run or not todo:
            return
        statements, params = [], {}
        for i, rec in enumerate(todo):
            statements.append(f"UPDATE {ident(t)} CONTENT :c{i} UPSERT WHERE {ident(key)} = :k{i}")
            params[f"c{i}"], params[f"k{i}"] = rec, rec[key]
        await self.dst.script(self.ddb, statements, params)

    # ── edges ─────────────────────────────────────────────────────────────────
    async def _copy_edges(self, e: str) -> None:
        stats = self.result.types.setdefault(e, TypeStats())
        seen: set[str] = set()
        last: str | None = None
        while True:
            where = "" if last is None else "WHERE @rid > :last"
            rows = await self.src.query(self.sdb, f"SELECT FROM {ident(e)} {where} ORDER BY @rid LIMIT {int(self.batch)}",  # nosec B608 -- names pass ident()
                                        {"last": last})
            if not rows:
                break
            last = rows[-1]["@rid"]
            items: list[tuple[tuple[str, str], tuple[str, str], dict[str, Any], str]] = []
            for row in rows:
                stats.source += 1
                out_ref, in_ref = self.rid_keys.get(row.get("@out")), self.rid_keys.get(row.get("@in"))
                props = _strip(row)
                if self.expired and any(props.get(f) in self.expired for f in EDGE_VERSION_FIELDS):
                    stats.excluded["expired"] += 1
                    continue
                if out_ref is None or in_ref is None:
                    stats.excluded["endpoint_not_migrated"] += 1
                    continue
                mid = edge_id(e, out_ref, in_ref, props)
                if mid in seen:
                    stats.excluded["duplicate"] += 1
                    continue
                seen.add(mid)
                stats.hashes.append(mid)
                items.append((out_ref, in_ref, props, mid))
            await self._write_edges(e, items, stats)
            if len(rows) < self.batch:
                break

    async def _write_edges(self, e: str, items: list, stats: TypeStats) -> None:
        done: set[str] = set()
        if self.dst is not None and self.target_exists and items and EDGE_LEDGER in self.dst_types:
            rows = await self.dst.query(self.ddb, "SELECT migration_id FROM MigrationEdge WHERE migration_id IN :ids",
                                        {"ids": [m for *_, m in items]})
            done = {r["migration_id"] for r in rows}
        todo = [it for it in items if it[3] not in done]
        stats.unchanged += len(items) - len(todo)
        stats.migrated += len(todo)
        if self.dry_run or not todo:
            return
        statements, params = [], {}
        for i, ((ot, ok), (it, ik), props, mid) in enumerate(todo):
            statements += [
                (f"LET e{i} = CREATE EDGE {ident(e)} FROM (SELECT FROM {ident(ot)} WHERE {ident(KEYS[ot])} = :o{i}) "  # nosec B608 -- names pass ident()
                 f"TO (SELECT FROM {ident(it)} WHERE {ident(KEYS[it])} = :i{i}) CONTENT :p{i}"),
                f"INSERT INTO MigrationEdge SET migration_id = :m{i}, edge_type = :t{i}, edge = $e{i}[0].@rid"]
            params.update({f"o{i}": ok, f"i{i}": ik, f"p{i}": props, f"m{i}": mid, f"t{i}": e})
        await self.dst.script(self.ddb, statements, params)


# ── reconciliation ────────────────────────────────────────────────────────────
async def target_hashes(dst: Arcade, db: str) -> dict[str, dict[str, Any]]:
    """Every record of the target database (bookkeeping types aside), hashed the way the source side
    is: per type, hash -> key (records) or hash -> 'out->in' (edges)."""
    types = await dst.types(db)
    out: dict[str, dict[str, Any]] = {}
    rid_keys: dict[str, tuple[str, str]] = {}
    for t, kind in types.items():
        if t in BOOKKEEPING or kind == "edge":
            continue
        key = KEYS.get(t)
        rows = await _scan(dst, db, t)
        out[t] = {}
        for row in rows:
            out[t][_hash(t, _strip(row))] = row.get(key) if key else row.get("@rid")
            if kind == "vertex" and key:
                rid_keys[row["@rid"]] = (t, row.get(key))
    for t, kind in types.items():
        if kind != "edge":
            continue
        out[t] = {}
        for row in await _scan(dst, db, t):
            o, i = rid_keys.get(row.get("@out")), rid_keys.get(row.get("@in"))
            if o is None or i is None:
                out[t][f"dangling:{row['@rid']}"] = row["@rid"]
                continue
            out[t][edge_id(t, o, i, _strip(row))] = f"{o[1]}->{i[1]}"
    return out


async def _scan(client: Arcade, db: str, t: str, batch: int = 1000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    last = None
    while True:
        where = "" if last is None else "WHERE @rid > :last"
        page = await client.query(db, f"SELECT FROM {ident(t)} {where} ORDER BY @rid LIMIT {int(batch)}",  # nosec B608 -- names pass ident()
                                  {"last": last})
        rows += page
        if len(page) < batch:
            return rows
        last = page[-1]["@rid"]


def compare(plan: UserResult, target: dict[str, dict[str, Any]], examples: int = 5) -> dict[str, Any]:
    """Source plan vs target content, per type: counts, digests, and a few keys on each side that differ."""
    types: dict[str, Any] = {}
    ok = True
    for t in sorted(set(plan.types) | {t for t, v in target.items() if v}):
        src = set(plan.types[t].hashes) if t in plan.types else set()
        tgt = target.get(t, {})
        missing = src - set(tgt)
        unexpected = set(tgt) - src
        types[t] = {"source": len(src), "target": len(tgt), "source_digest": digest(src),
                    "target_digest": digest(tgt), "missing_in_target": len(missing),
                    "unexpected_in_target": len(unexpected),
                    "unexpected_examples": sorted(str(tgt[h]) for h in unexpected)[:examples]}
        ok = ok and not missing and not unexpected
    return {"match": ok, "types": types}


async def sample_access(dst: Arcade, plan: UserResult, other_target_dbs: list[str], per_type: int = 3,
                        seed: int = 0) -> dict[str, Any]:
    """Spot-check tenant isolation: sampled records are in this user's target database, and not in other
    users' target databases; the claim names this source user.

    A record counts as found elsewhere only when another database holds the same key *and* the same
    content. Some keys are natural, not unique across tenants -- an Entity's key is its name, so two users
    who both mention "藍天" each have one -- and the same key alone is not a copy."""
    rng = random.Random(seed)
    checks, failures = 0, []
    rows = await dst.query(plan.target_database, "SELECT source_user_hash FROM MigrationLedger WHERE ledger_key = 'claim'")
    if not rows or rows[0].get("source_user_hash") != id_hash(plan.source_user):
        failures.append("the claim does not name this source user")
    for t, key in KEYS.items():
        if t not in plan.types or plan.types[t].migrated + plan.types[t].unchanged == 0:
            continue
        keys = [r[key] for r in await dst.query(plan.target_database, f"SELECT {ident(key)} FROM {ident(t)} LIMIT 200")]  # nosec B608 -- names pass ident()
        for k in rng.sample(keys, min(per_type, len(keys))):
            mine = {_hash(t, _strip(r)) for r in await dst.query(
                plan.target_database, f"SELECT FROM {ident(t)} WHERE {ident(key)} = :k", {"k": k})}  # nosec B608 -- names pass ident()
            for other in other_target_dbs:
                checks += 1
                if t not in await dst.types(other):
                    continue
                there = await dst.query(other, f"SELECT FROM {ident(t)} WHERE {ident(key)} = :k", {"k": k})  # nosec B608 -- names pass ident()
                if any(_hash(t, _strip(r)) in mine for r in there):
                    failures.append(f"{t} {k} is also in {other}")
    return {"checks": checks, "failures": failures}
