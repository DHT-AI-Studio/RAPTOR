"""PostgreSQL tables, reversed: v0.5 -> v0.4.

Only the tables v0.4 has are reversed here (scope.PG_V04); the v0.5-only tables (scope.PG_V05_ONLY
-- the GDPR/CCPA legal records, CM-5 moderation flags, realtime audio) have no v0.4 target and are
left in v0.5, counted as orphaned and never written here. The v0.5 backup is never touched.

Each row's owner column is mapped back through the identity mapping (the v0.5 owner -> the v0.4
user it came from), and the forward tool's rewrites are undone:
- personal_db_audit.database  -> db_name_for() of the v0.4 owner again;
- personal_index_events.event_id -> recomputed for the v0.4 owner (the same dedup id the forward
  tool wrote, so it still recognises an asset version as indexed);
- actor columns (audit_log.username) -> mapped back when the actor is in the mapping, kept
  otherwise -- a kept one is a v0.5 id with no v0.4 account, i.e. a dangling reference, which is
  the known limit the reversibility matrix records;
- a serial id (copy_key False) is not copied -- v0.4 assigns its own.

Idempotency: rows are UPSERTed on their natural key, so a re-run rewrites rather than duplicates.
A serial-keyed table (audit_log) has no natural key to UPSERT on: each row's content is matched
against what v0.4 already holds, one copy at a time, and only the rest is inserted -- so neither
the forward-migrated rows nor a re-run duplicate.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import asyncpg

from app import rules
from app import subjects as subjects_mod
from app.config import PgEndpoint
from app.mapping import Mapping, db_name_for
from app.replay_objects import asset_gone  # one rule for the asset rows and their files
from app.scope import PG_V04, PG_V05_ONLY

# v0.4's module 33 enums (0.4-163.3 models/job.py): v0.4 parses every job row with them, so a row
# carrying a v0.5-only value (deferred, pending_confirmation, expired, consent_withdrawal, a
# skipped store) would 500 its job API -- such rows stay in v0.5
V04_JOB_STATUS = frozenset({"pending", "in_progress", "completed", "partial_failure", "already_erased"})
V04_JOB_TYPE = frozenset({"erasure", "export", "dsar"})
V04_STORE_STATUS = frozenset({"pending", "in_progress", "deleted", "failed"})


def v04_job_shape(row: dict[str, Any], _now: datetime) -> str | None:
    if row.get("status") not in V04_JOB_STATUS or row.get("type", "erasure") not in V04_JOB_TYPE:
        return "v05_only_job_state"
    stores = row.get("store_statuses") or {}
    if isinstance(stores, str):
        stores = json.loads(stores)
    if any(v not in V04_STORE_STATUS for v in stores.values()):
        return "v05_only_job_state"
    # v0.4's POST /erasure reads only the user's newest job of any type: a pending / in_progress
    # job (its task lived in v0.5's process, never runs on v0.4) would block it for good, and a
    # completed export / DSAR would answer already_erased. Those records stay in v0.5.
    if row.get("status") in ("pending", "in_progress"):
        return "unfinished_on_v05"
    if row.get("type", "erasure") != "erasure":
        return "request_record_stays_in_v05"
    return None


def _event_id(row: dict[str, Any], owner: str) -> str:
    """Module 25's dedup id (index_events.compute_event_id) -- the same function the forward tool
    wrote with; recomputing it for the v0.4 owner restores the value v0.4 expects."""
    raw = "\x1f".join([row.get("asset_path") or "", row.get("version_id") or "", owner])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _rewrite_database(row: dict[str, Any], owner: str | None) -> None:
    if owner is not None and row.get("database"):
        row["database"] = db_name_for(owner)


def _drop_presigned_urls(row: dict[str, Any], _owner: str | None) -> None:
    # an export's download links are bearer access to the user's files -- the forward tool nulls them too
    if "download_urls" in row:
        row["download_urls"] = None


def _rewrite_event_id(row: dict[str, Any], owner: str | None) -> None:
    if owner is not None:
        row["event_id"] = _event_id(row, owner)


@dataclass(frozen=True)
class ReverseTableSpec:
    database: str
    table: str
    key: str | tuple[str, ...]           # the row's natural key to UPSERT on (a column, or composite)
    owner: str | None                    # column tying the row to one user
    copy_key: bool                       # False: serial id, v0.4 assigns its own (no UPSERT key)
    actors: tuple[str, ...] = ()
    rewrite: Callable[[dict[str, Any], str | None], None] | None = None   # (row, v0.4 owner) -> in place
    row_filter: Callable[[dict[str, Any], datetime], str | None] | None = None   # -> reason to leave the row out
    parent: tuple[str, str] | None = None            # (column, table): a foreign key v0.4 enforces
    legal_record: bool = False           # kept whatever its owner's GDPR state, as the forward tool does
    erasure_jobs: bool = False           # an erased user's jobs stay in v0.5; the erasure is re-run on v0.4

    @property
    def store(self) -> str:
        return f"{self.database}.{self.table}"

    @property
    def key_cols(self) -> tuple[str, ...]:
        return (self.key,) if isinstance(self.key, str) else self.key


# The v0.4 tables to reverse (scope.PG_V04). The v0.5-only tables are not here -- they are orphaned.
TABLES: tuple[ReverseTableSpec, ...] = (
    ReverseTableSpec("personal_db", "personal_db_audit", "id", "user_id", copy_key=True,
                     rewrite=_rewrite_database, legal_record=True),
    ReverseTableSpec("personal_db", "personal_index_events", "event_id", "user_id", copy_key=True,
                     rewrite=_rewrite_event_id),
    # the same per-row decisions the forward tool made: rows whose files objects.py leaves out
    # (destroyed, expired) stay out, and a run is reversed only when the schema it points at is
    # updated_by mapped back too: v0.4's GET /users/commits lists a user's assets by it
    ReverseTableSpec("asset_management", "commit_history", ("asset_path", "version_id", "branch"), "branch",
                     copy_key=True, row_filter=asset_gone, actors=("updated_by",)),
    ReverseTableSpec("asset_management", "audit_log", "id", "branch", copy_key=False, actors=("username",),
                     legal_record=True),
    ReverseTableSpec("benchmark", "benchmark_schemas", "id", "owner_id", copy_key=True),
    ReverseTableSpec("benchmark", "benchmark_runs", "id", "branch_id", copy_key=True,
                     parent=("schema_id", "benchmark_schemas")),
    # a legal record. A v0.5-erased user's own job is left out: v0.4's POST /erasure returns
    # already_erased for a completed job without deleting anything, so copying it would block the
    # re-run that removes their pre-cutover v0.4 data (rollback.py lists them)
    ReverseTableSpec("privacy_compliance", "gdpr_erasure_jobs", "job_id", "user_id", copy_key=True,
                     actors=("requested_by",), legal_record=True, erasure_jobs=True, row_filter=v04_job_shape,
                     rewrite=_drop_presigned_urls),
)

# The v0.4 tables this module reverses are exactly the boundary scope declares -- a drift here
# would reverse a table v0.4 does not have, or miss one it does. An explicit guard, not an
# assert: asserts are stripped under python -O.
if {(s.database, s.table) for s in TABLES} != PG_V04:
    raise RuntimeError("reverse_postgres.TABLES and scope.PG_V04 disagree")


def _row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _row_key(spec: ReverseTableSpec, row: dict[str, Any]) -> tuple[str, str]:
    """(key, content hash) for one row. A natural-keyed table keys on its natural key (so a hash
    that moved is caught); a serial-keyed table has no stable key, so it keys on the content hash
    itself (presence is what can be checked)."""
    content = dict(row)
    if not spec.copy_key:
        content.pop(spec.key if isinstance(spec.key, str) else spec.key_cols[0], None)
    digest = _row_hash(content)
    key = digest if not spec.copy_key else json.dumps([row[c] for c in spec.key_cols], default=str)
    return key, digest


@dataclass
class TableResult:
    store: str
    status: str = "pending"              # done | dry_run | no_data | stopped | failed
    reason: str | None = None
    source: int = 0
    reversed: int = 0
    orphaned_tables: list[str] = field(default_factory=list)
    unmapped_actors: int = 0
    already_in_v04: int = 0              # serial-keyed rows v0.4 already held: matched, not re-inserted
    conflicts: list[str] = field(default_factory=list)
    columns_skipped: list[str] = field(default_factory=list)   # v0.5-only columns, left in v0.5
    excluded: Counter = field(default_factory=Counter)        # reason -> rows left out (GDPR, asset_gone, parent)
    detached: int = 0          # benchmark schemas reversed without their owner, for others' runs
    plan_pairs: dict[str, str] = field(default_factory=dict)     # key -> row hash the run wrote
    target_rows: dict[str, str] = field(default_factory=dict)    # key -> row hash v0.4 holds now
    # commit_history rows v0.5 destroyed / expired: (v0.4 owner, asset_path, version_id). A live
    # v0.4 still holds its pre-cutover copy active; the runbook retires it through v0.4's own API
    retire: list[tuple[str, str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"store": self.store, "status": self.status, "reason": self.reason, "source": self.source,
                "reversed": self.reversed, "already_in_v04": self.already_in_v04,
                "unmapped_actors": self.unmapped_actors, "retire_on_v04": len(self.retire), "detached": self.detached,
                "columns_skipped": self.columns_skipped, "excluded": dict(self.excluded),
                "conflicts": self.conflicts[:20]}


async def connect(pg: PgEndpoint, database: str) -> asyncpg.Connection:
    return await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database=database)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


async def _columns(conn: asyncpg.Connection, table: str) -> list[str]:
    rows = await conn.fetch("SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' "
                            "AND table_name = $1 ORDER BY ordinal_position", table)
    return [r["column_name"] for r in rows]


def _common_cols(src_cols: list[str], dst_cols: list[str]) -> list[str]:
    """src's column order, restricted to what v0.4 also has -- a v0.5-only column has no v0.4
    target and would break the INSERT and the round-trip hash alike."""
    have = set(dst_cols)
    return [c for c in src_cols if c in have]


# a held-back owner whose schema may still be carried, owner cleared, for others' runs on it
_DETACHABLE = frozenset({"drop:unmapped_owner", "drop:restricted"})


class TableReverse:
    """Reverse one v0.4 table: read its v0.5 rows, map the owner back, undo the rewrites, UPSERT."""

    def __init__(self, spec: ReverseTableSpec, src_pg: PgEndpoint, dst_pg: PgEndpoint | None, mapping: Mapping,
                 subjects: subjects_mod.Subjects, *, dry_run: bool, allow_restricted: bool = False, batch: int = 500,
                 kept: dict[str, set[str]] | None = None):
        self.spec, self.src_pg, self.dst_pg = spec, src_pg, dst_pg
        self.mapping, self.subjects = mapping, subjects
        self.dry_run, self.allow_restricted, self.batch = dry_run, allow_restricted, batch
        self.now = rules.run_now()
        self.kept = kept if kept is not None else {}      # store -> keys this run reverses (parents)
        self._src_assets: set[tuple[str, str, str]] = set()   # commit_history: (path, version, v0.4 owner) v0.5 holds
        self.result = TableResult(spec.store)
        self.dst_cols: set[str] | None = None   # v0.4's columns; the write strips what it lacks

    def _owner_source(self, owner: str | None, row: dict[str, Any] | None = None) -> tuple[str, str | None]:
        """(action, owner value in v0.4). action: keep | drop:<reason> | stop. The GDPR state of the
        v0.5 owner decides: an erased user's data is prohibited content (not rolled back), a
        restricted user's is held back unless --allow-restricted -- the same two states the forward
        tool honours, read off v0.5 now."""
        if owner is None:
            return "keep", None
        if self.spec.legal_record:
            target = self.mapping.source_for_target(owner)
            if target is not None:
                # none of an erased user's jobs go back: v0.4's POST /erasure looks only at the
                # user's newest job of ANY type, so a copied completed export would answer
                # already_erased and block the re-run. The records stay in v0.5.
                # the same for a deferred / unconfirmed erasure, submitted on v0.4 once it proceeds
                if self.spec.erasure_jobs and (owner in self.subjects.erased or owner in self.subjects.awaiting):
                    return "drop:erasure_rerun_on_v04", None
                return "keep", target
            if owner in self.subjects.erased:
                # the forward move kept an erased subject's legal records under the v0.4 id
                return "keep", owner
            return "drop:unmapped_owner", None
        d = rules.decide(owner, self.mapping, self.subjects, self.allow_restricted)
        if d.action == "prohibited":
            return "drop:erased", None
        if d.action == "blocked":
            return "drop:restricted", None
        if d.action == "unresolved":
            # A v0.5 owner with no v0.4 user to map back to -- either v0.5-native (not this
            # migration's) or a v0.5 account with no v0.4 counterpart. Either way, not reversed.
            return "drop:unmapped_owner", None
        if self.spec.database == "benchmark" and "module_22" in self.subjects.unfinished.get(owner, ()):
            # benchmark consent withdrawn but not yet deleted on v0.5: not carried back
            return "drop:withdrawal_unfinished", None
        return "keep", d.target

    async def _retire_deleted_on_v05(self, src: asyncpg.Connection, dst: asyncpg.Connection) -> None:
        """v0.5's Module 04 DELETEs a destroyed asset's row (it never persists 'destroyed') and logs a
        successful 'Destroy' in audit_log -- every path (user, scheduler) goes through destroy_v2.
        That log, not a missing row, is the proof: a v0.4 row the forward move never carried (a
        held-back user, one already expired on v0.4) has no v0.5 destroy and is never listed."""
        targets: dict[str, str] = {}
        for u in set(self.mapping.pairs.values()):
            d = rules.decide(u, self.mapping, self.subjects, self.allow_restricted)
            if d.action == "reverse":
                targets[u] = d.target
        if not targets:
            return
        destroyed = await src.fetch("SELECT DISTINCT asset_path, version_id, branch FROM audit_log "
                                    "WHERE operation = 'Destroy' AND success AND branch = ANY($1::text[])",
                                    sorted(targets))
        want = {(r["asset_path"], r["version_id"], targets[r["branch"]]) for r in destroyed}
        if not want:
            return
        held = await dst.fetch("SELECT asset_path, version_id, branch FROM commit_history WHERE branch = ANY($1::text[])",
                               sorted({o for _p, _v, o in want}))
        for row in held:
            key = (row["asset_path"], row["version_id"], row["branch"])
            if key in want and key not in self._src_assets:
                self.result.retire.append((row["branch"], row["asset_path"], row["version_id"]))

    def reverse_row(self, row: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        s = self.spec
        if s.table == "commit_history":
            v04 = self.mapping.source_for_target(row.get(s.owner)) if row.get(s.owner) else None
            if v04 is not None:
                self._src_assets.add((row["asset_path"], row["version_id"], v04))
        if s.row_filter is not None and (reason := s.row_filter(row, self.now)):
            if s.table == "commit_history":
                action, owner = self._owner_source(row.get(s.owner), row)
                if action == "keep" and owner is not None:
                    self.result.retire.append((owner, row["asset_path"], row["version_id"]))
            return f"drop:{reason}", None
        owner = row.get(s.owner) if s.owner else None
        action, new_owner = self._owner_source(owner, row)
        if action != "keep":
            return action, None
        out = dict(row)
        if s.owner and s.owner in row:
            out[s.owner] = new_owner
        for actor in s.actors:
            if out.get(actor) is not None:
                back = self.mapping.source_for_target(out[actor])
                if back is None:
                    self.result.unmapped_actors += 1   # kept as a v0.5 id -- a dangling ref in v0.4
                else:
                    out[actor] = back
        if s.rewrite:
            s.rewrite(out, new_owner)
        if not s.copy_key:
            out.pop(s.key if isinstance(s.key, str) else s.key_cols[0], None)
        return "keep", out

    async def run(self) -> TableResult:
        r, s = self.result, self.spec
        try:
            src = await connect(self.src_pg, s.database)
        except asyncpg.InvalidCatalogNameError:
            r.status, r.reason = "no_data", "database not in the source"
            return r
        except Exception as exc:                       # noqa: BLE001
            r.status, r.reason = "failed", f"source {s.database}: {type(exc).__name__}"
            return r
        dst = None
        try:
            if self.dst_pg is not None:
                dst = await connect(self.dst_pg, s.database)
            src_cols = await _columns(src, s.table)
            if not src_cols:
                r.status, r.reason = "no_data", "table not in the source"
                return r
            if dst is not None:
                dst_cols = await _columns(dst, s.table)
                if not dst_cols:
                    r.status, r.reason = "stopped", "table missing in v0.4 target"
                    return r
                missing = [c for c in s.key_cols if c not in set(dst_cols)]
                if missing:
                    r.status, r.reason = "stopped", f"v0.4 table lacks the key column(s) {missing}"
                    return r
                cols = _common_cols(src_cols, dst_cols)
                r.columns_skipped = [c for c in src_cols if c not in set(cols)]
                self.dst_cols = set(dst_cols)
                # the GDPR decision reads the owner column even when v0.4 lacks it --
                # dropping it from the SELECT would silently bypass every
                # erased/blocked/unmapped-owner refusal for this table. The write strips
                # the columns v0.4 lacks, so the plan hash stays comparable to the requery.
                read_cols = cols + [c for c in (s.owner, s.parent[0] if s.parent else None)
                                    if c and c in src_cols and c not in cols]
            else:
                cols = src_cols
                read_cols = src_cols
            await self._copy(src, dst, read_cols)
            if s.table == "commit_history" and dst is not None:
                await self._retire_deleted_on_v05(src, dst)
            if not self.dry_run and dst is not None:
                await self._requery_target(dst, cols)     # what v0.4 holds now, for verify.check_postgres
            r.status = "dry_run" if self.dry_run else "done"
        except Exception as exc:                       # noqa: BLE001
            r.status, r.reason = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            await src.close()
            if dst is not None:
                await dst.close()
        return r

    async def _copy(self, src: asyncpg.Connection, dst: asyncpg.Connection | None, cols: list[str]) -> None:
        r, s = self.result, self.spec
        last: tuple | None = None
        key_cols = s.key_cols
        keys = ", ".join(_q(c) for c in key_cols)
        seen: Counter = Counter()   # identical serial-keyed content still gets N distinguishable keys
        # a child row is reversed only when its parent is too -- the decision the forward tool
        # made, or v0.4 gets a dangling foreign key (or an INSERT that fails on it). The parent
        # table precedes its children in TABLES, so this run's kept keys are complete by now.
        parents: set[str] = set()
        if s.parent is not None:
            parents = self.kept.get(f"{s.database}.{s.parent[1]}", set())
        kept_keys: set[str] = set()
        # a schema whose owner is not reversed but that other users' reversed runs ran on: v0.5's own
        # delete detaches such a schema (owner_id cleared) rather than dropping their results
        needed: set[str] = set()
        if s.table == "benchmark_schemas":
            needed = {str(x["schema_id"]) for x in await src.fetch(
                "SELECT DISTINCT schema_id, branch_id FROM benchmark_runs WHERE schema_id IS NOT NULL")
                if self._owner_source(x["branch_id"])[0] == "keep"}
        # a serial-keyed table cannot UPSERT: v0.4 still holds the rows the forward move copied
        # out of it (under new ids in v0.5), so a plain INSERT would duplicate them on the first
        # run. Content v0.4 already holds is matched one copy at a time, not inserted again.
        present: Counter = Counter()
        if not s.copy_key and not self.dry_run and dst is not None:
            present = Counter(k for k, _ in await self._target_hashes(dst, [c for c in cols if c in (self.dst_cols or cols)]))
        while True:
            params: list[Any] = []
            conds: list[str] = []
            if last is not None:
                params += list(last)
                marks = ", ".join(f"${i + 1}" for i in range(len(last)))
                conds.append(f"({keys}) > ({marks})")
            rows = [dict(x) for x in await src.fetch(
                f"SELECT {', '.join(_q(c) for c in cols)} FROM {_q(s.table)} WHERE {' AND '.join(conds) or 'TRUE'} "  # nosec B608 -- identifiers come from TABLES, quoted by _q()
                f"ORDER BY {keys} LIMIT {self.batch}", *params)]
            if not rows:
                break
            last = tuple(rows[-1][c] for c in key_cols)
            for row in rows:
                r.source += 1
                action, out = self.reverse_row(row)
                # never an erased owner's or one whose withdrawal v0.5 has not finished: prohibited
                # content stays out, the runs on it with it (parent_not_reversed)
                if action in _DETACHABLE and str(row.get(key_cols[0])) in needed:
                    action, out = self.reverse_row(dict(row, **{s.owner: None}))
                    r.detached += 1
                if action != "keep":
                    r.excluded[action.removeprefix("drop:")] += 1
                    continue
                if s.parent is not None and row.get(s.parent[0]) is not None \
                        and str(row[s.parent[0]]) not in parents:
                    r.excluded["parent_not_reversed"] += 1
                    continue
                kept_keys.add(str(row[key_cols[0]]))
                r.reversed += 1
                if not self.dry_run and dst is not None:
                    if self.dst_cols is not None:
                        out = {k: v for k, v in out.items() if k in self.dst_cols}
                    key, digest = _row_key(s, out)
                    if present[key] > 0:
                        present[key] -= 1
                        r.already_in_v04 += 1
                    else:
                        await self._upsert(dst, out)
                    if not s.copy_key:
                        # audit_log has no natural key: without the occurrence suffix the check
                        # under-counts and cannot see a v0.4 that kept fewer copies
                        seen[key] += 1
                        key = f"{key}#{seen[key]}"
                    r.plan_pairs[key] = digest
            if len(rows) < self.batch:
                break
        self.kept[s.store] = kept_keys

    async def _upsert(self, dst: asyncpg.Connection, out: dict[str, Any]) -> None:
        s = self.spec
        cols = list(out)
        set_cols = [c for c in cols if c not in s.key_cols]
        # A serial-keyed table has no natural key to UPSERT on: _copy inserts only content v0.4
        # does not hold yet. A natural-keyed table UPSERTs, so a re-run rewrites rather than duplicates.
        if not s.copy_key:
            await dst.execute(
                f"INSERT INTO {_q(s.table)} ({', '.join(_q(c) for c in cols)}) "  # nosec B608
                f"VALUES ({', '.join(f'${i + 1}' for i in range(len(cols)))})",
                *[out[c] for c in cols])
            return
        on_conflict = ", ".join(_q(c) for c in s.key_cols)
        updates = ", ".join(f"{_q(c)} = EXCLUDED.{_q(c)}" for c in set_cols) or f"{_q(s.key_cols[0])} = EXCLUDED.{_q(s.key_cols[0])}"
        await dst.execute(
            f"INSERT INTO {_q(s.table)} ({', '.join(_q(c) for c in cols)}) "  # nosec B608
            f"VALUES ({', '.join(f'${i + 1}' for i in range(len(cols)))}) "
            f"ON CONFLICT ({on_conflict}) DO UPDATE SET {updates}",
            *[out[c] for c in cols])

    async def _target_hashes(self, dst: asyncpg.Connection, cols: list[str]) -> list[tuple[str, str]]:
        """(key, content hash) of every v0.4 row over `cols`, keyed as _row_key keys the plan."""
        s, out = self.spec, []
        keys = ", ".join(_q(c) for c in s.key_cols)
        last: tuple | None = None
        while True:
            params: list[Any] = list(last) if last is not None else []
            where = (f"({keys}) > ({', '.join(f'${i + 1}' for i in range(len(last)))})"
                     if last is not None else "TRUE")
            rows = [dict(x) for x in await dst.fetch(
                f"SELECT {', '.join(_q(c) for c in cols)} FROM {_q(s.table)} WHERE {where} "  # nosec B608
                f"ORDER BY {keys} LIMIT {self.batch}", *params)]
            if not rows:
                break
            last = tuple(rows[-1][c] for c in s.key_cols)
            out += [_row_key(s, row) for row in rows]
            if len(rows) < self.batch:
                break
        return out

    async def _requery_target(self, dst: asyncpg.Connection, cols: list[str]) -> None:
        """Re-read what v0.4 now holds for this table over the same columns the run wrote, keyed
        the same way as the plan -- so verify.check_postgres compares like with like, not the
        write's own claim."""
        r, s = self.result, self.spec
        last: tuple | None = None
        key_cols = s.key_cols
        keys = ", ".join(_q(c) for c in key_cols)
        seen: Counter = Counter()   # the same occurrence suffixes _copy assigned, so keys match
        while True:
            params: list[Any] = []
            conds: list[str] = []
            if last is not None:
                params += list(last)
                marks = ", ".join(f"${i + 1}" for i in range(len(last)))
                conds.append(f"({keys}) > ({marks})")
            rows = [dict(x) for x in await dst.fetch(
                f"SELECT {', '.join(_q(c) for c in cols)} FROM {_q(s.table)} WHERE {' AND '.join(conds) or 'TRUE'} "  # nosec B608
                f"ORDER BY {keys} LIMIT {self.batch}", *params)]
            if not rows:
                break
            last = tuple(rows[-1][c] for c in key_cols)
            for row in rows:
                key, digest = _row_key(s, row)
                if not s.copy_key:
                    seen[key] += 1
                    key = f"{key}#{seen[key]}"
                r.target_rows[key] = digest
            if len(rows) < self.batch:
                break


async def orphan_counts(src_pg: PgEndpoint) -> dict[str, int]:
    """How many rows each v0.5-only table holds in v0.5 -- counted, never written to v0.4. The
    table list comes from scope.PG_V05_ONLY, so the boundary lives in one place."""
    out: dict[str, int] = {}
    for database, table in sorted(PG_V05_ONLY):
        try:
            conn = await connect(src_pg, database)
        except asyncpg.InvalidCatalogNameError:
            continue
        try:
            if await conn.fetchval(f"SELECT to_regclass('public.{table}')") is not None:  # nosec B608 -- name from scope.PG_V05_ONLY
                out[f"{database}.{table}"] = await conn.fetchval(f"SELECT count(*) FROM {table}")  # nosec B608
        finally:
            await conn.close()
    return out
