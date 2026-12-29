"""PostgreSQL tables that tie rows to a user: GDPR legal records (Module 33, PRIV-X4's legal holds
included), Module 25's audit and dedup tables, Module 04's asset metadata, the benchmark tables and
CM-5's moderation flags (Module 23).

Each row's owner column decides what happens to it:
- mapped user          -> migrated, owner rewritten to the v0.5 user;
- erased user          -> legal records keep their original id (no v0.5 account will ever exist for
                          the subject, and the record is proof of what was done); other rows dropped;
- restricted user      -> legal records migrate; other rows held back unless --allow-restricted;
- unmapped user        -> stopped, never migrated under the original id;
- no owner (NULL)      -> migrated as it is (e.g. an admin listing in the access log).
Actor columns (who requested an erasure, who read data) are rewritten when the actor is mapped and
kept otherwise -- they record who acted, they grant nothing. An erased subject's id is always kept, even
if the mapping lists them: they must not be tied to a v0.5 account.

Rows past their retention window are not migrated: a table with an auto-deleting GD-3 policy
(gdpr_retention_policies.auto_delete) drops rows older than retention_days. Policies with
auto_delete false keep everything. A table whose rows fall under different policies (moderation flags:
cleared vs. flagged/removed) names the policy per row.

PRIV-X4's gdpr_legal_holds rows (a user whose erasure is suspended) are legal records: they move with the
user, released holds included, so the hold history -- and an open hold blocking erasure -- survives.

Idempotency: each target database gets a raptor_migration.ledger table; a row and its ledger entry are
written in one transaction, and a source row whose ledger entry exists is not written again. Serial ids
are not copied (the target has its own sequence); uuid and hash keys are, and an existing target row
with that key that the ledger does not know is reported as a conflict, never overwritten.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg

from app.checksum import digest, record_hash
from app.config import PgEndpoint
from app.logs import Log, outcome_level
from app.mapping import Mapping, db_name_for
from app.objects import asset_gone  # one rule for the asset rows and their files
from app.subjects import Subjects

LEDGER_DDL = (
    "CREATE SCHEMA IF NOT EXISTS raptor_migration",
    ("CREATE TABLE IF NOT EXISTS raptor_migration.ledger ("
     " store TEXT NOT NULL, source_key TEXT NOT NULL, target_key TEXT NOT NULL, row_hash TEXT NOT NULL,"
     " run_id TEXT NOT NULL, migrated_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY (store, source_key))"),
)


def _event_id(row: dict[str, Any], target_user: str) -> str:
    """Module 25's dedup id (index_events.compute_event_id) for the new owner: without it, v0.5 would
    not recognise an asset version as already indexed."""
    raw = "\x1f".join([row.get("asset_path") or "", row.get("version_id") or "", target_user])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TableSpec:
    database: str
    table: str
    key: str | tuple[str, ...]           # the row's identity in the source (a column, or a composite key)
    owner: str | None                    # column tying the row to one user
    copy_key: bool                       # False: serial id, the target assigns its own
    legal_record: bool = False
    actors: tuple[str, ...] = ()
    # gdpr_retention_policies.data_category, or a function picking it per row
    retention: str | Callable[[dict[str, Any]], str] | None = None
    time_column: str | None = None
    rewrite: Callable[[dict[str, Any], str | None], None] | None = None   # (row, new owner) -> in place
    parent: tuple[str, str] | None = None   # (column, table): a foreign key the target enforces
    row_filter: Callable[[dict[str, Any], datetime], str | None] | None = None   # -> reason to leave it out
    # A column the real table has and an older placeholder of it lacks. A source table without it is that
    # placeholder: nothing to migrate when empty; when it holds rows, a stop (its rows need a hand mapping).
    placeholder_without: str | None = None

    @property
    def store(self) -> str:
        return f"{self.database}.{self.table}"

    @property
    def key_cols(self) -> tuple[str, ...]:
        return (self.key,) if isinstance(self.key, str) else self.key

    def key_of(self, row: dict[str, Any]) -> str:
        """The ledger's key text: the value for a one-column key (as before), JSON for a composite one."""
        if isinstance(self.key, str):
            return str(row[self.key])
        return json.dumps([str(row[c]) for c in self.key])


def _drop_presigned_urls(row: dict[str, Any], _owner: str | None) -> None:
    # An export's download links are bearer access to the user's files; they expired after 72h anyway.
    if "download_urls" in row:
        row["download_urls"] = None


def _rewrite_database(row: dict[str, Any], owner: str | None) -> None:
    if owner is not None and row.get("database"):
        row["database"] = db_name_for(owner)


def _rewrite_event_id(row: dict[str, Any], owner: str | None) -> None:
    if owner is not None:
        row["event_id"] = _event_id(row, owner)


def _drop_audit_event_link(row: dict[str, Any], _owner: str | None) -> None:
    # moderation_flags.event_id is a foreign key to the source's own audit_events, which are not migrated
    # (hash-only CF-4 events of the v0.4 host); the target table's FK would refuse it. ON DELETE SET NULL is
    # what that FK does when an audit event ages out, so a flag without one is a state v0.5 already knows.
    row["event_id"] = None


def _moderation_retention(row: dict[str, Any]) -> str:
    # 004_gdpr_retention.sql: cleared flags 90 days; flagged (pending review) and removed (confirmed
    # violation) are kept as a legal record for 1095.
    return "moderation_flags" if row.get("status") == "cleared" else "moderation_flags_actionable"


TABLES: tuple[TableSpec, ...] = (
    TableSpec("privacy_compliance", "gdpr_consent_history", "id", "user_id", copy_key=False, legal_record=True,
              retention="gdpr_consent_history", time_column="timestamp"),
    TableSpec("privacy_compliance", "gdpr_erasure_jobs", "job_id", "user_id", copy_key=True, legal_record=True,
              actors=("requested_by",), retention="gdpr_erasure_jobs", time_column="requested_at",
              rewrite=_drop_presigned_urls),
    # v0.4 hosts that never applied 007_gdpr_access_log.sql still hold GD-3's empty placeholder (id, user_id,
    # action, timestamp); 007 itself drops it only while empty, and so does this tool.
    TableSpec("privacy_compliance", "gdpr_access_log", "id", "user_id", copy_key=True, legal_record=True,
              actors=("accessor_id",), retention="gdpr_access_log", time_column="timestamp",
              placeholder_without="accessor_id"),
    TableSpec("privacy_compliance", "gdpr_restriction_log", "id", "user_id", copy_key=False, legal_record=True),
    TableSpec("privacy_compliance", "gdpr_objection_log", "id", "user_id", copy_key=False, legal_record=True),
    TableSpec("privacy_compliance", "gdpr_legal_holds", "id", "user_id", copy_key=False, legal_record=True),
    TableSpec("personal_db", "personal_db_audit", "id", "user_id", copy_key=True, legal_record=True,
              rewrite=_rewrite_database),
    TableSpec("personal_db", "personal_index_events", "event_id", "user_id", copy_key=True,
              rewrite=_rewrite_event_id),
    # Module 04's asset metadata: rows whose files objects.py leaves out (destroyed, expired) stay out too.
    TableSpec("asset_management", "commit_history", ("asset_path", "version_id", "branch"), "branch", copy_key=True,
              row_filter=asset_gone),
    TableSpec("asset_management", "audit_log", "id", "branch", copy_key=False, legal_record=True, actors=("username",)),
    # Schemas before runs: a run is only migrated when the schema it points at is in the target.
    TableSpec("benchmark", "benchmark_schemas", "id", "owner_id", copy_key=True),
    TableSpec("benchmark", "benchmark_runs", "id", "branch_id", copy_key=True, retention="benchmark_runs",
              time_column="created_at", parent=("schema_id", "benchmark_schemas")),
    # CM-5: branch_id is the flagged content's own user. Rows of erased users are not migrated (GD-1 deletes
    # them too); asset_path/version_id stay as they are, like Module 04's commit_history keys.
    TableSpec("guardrails", "moderation_flags", "id", "branch_id", copy_key=True,
              retention=_moderation_retention, time_column="created_at", rewrite=_drop_audit_event_link),
)


@dataclass
class TableResult:
    store: str
    status: str = "pending"              # done | dry_run | stopped | failed
    reason: str | None = None
    source: int = 0
    migrated: int = 0
    unchanged: int = 0                   # already in the target (ledger)
    excluded: Counter = field(default_factory=Counter)
    stopped_users: Counter = field(default_factory=Counter)   # unmapped owner -> rows held back
    actors_outside_run: int = 0          # actor ids rewritten to accounts this run does not migrate (a pilot)
    conflicts: list[str] = field(default_factory=list)
    unmapped_actors: int = 0
    hashes: list[str] = field(default_factory=list)
    pairs: dict[str, str] = field(default_factory=dict)       # source key -> row hash (for reconcile)
    columns: list[str] = field(default_factory=list)          # what is copied (and compared)

    def as_dict(self) -> dict[str, Any]:
        return {"store": self.store, "status": self.status, "reason": self.reason, "source": self.source,
                "migrated": self.migrated, "unchanged": self.unchanged, "excluded": dict(self.excluded),
                "stopped_users": dict(self.stopped_users), "conflicts": self.conflicts[:20], "unmapped_actors": self.unmapped_actors,
                "actors_outside_run": self.actors_outside_run, "count": len(self.hashes), "digest": digest(self.hashes)}


async def connect(pg: PgEndpoint, database: str) -> asyncpg.Connection:
    return await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database=pg.database(database))


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


async def _columns(conn: asyncpg.Connection, table: str) -> list[str]:
    rows = await conn.fetch("SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' "
                            "AND table_name = $1 ORDER BY ordinal_position", table)
    return [r["column_name"] for r in rows]


async def retention_cutoffs(src: asyncpg.Connection, now: datetime) -> dict[str, datetime]:
    """data_category -> rows older than this have expired (auto-deleting policies only). A source
    without the policy table (GD-3 never applied) has no retention to apply."""
    if await src.fetchval("SELECT to_regclass('public.gdpr_retention_policies')") is None:
        return {}
    rows = await src.fetch("SELECT data_category, retention_days FROM gdpr_retention_policies WHERE auto_delete")
    return {r["data_category"]: now - timedelta(days=r["retention_days"]) for r in rows}


def _normal(row: dict[str, Any]) -> dict[str, Any]:
    return {k: (str(v) if not isinstance(v, (str, int, float, bool, list, type(None))) else v) for k, v in row.items()}


class TableMigration:
    def __init__(self, spec: TableSpec, src_pg: PgEndpoint, dst_pg: PgEndpoint | None, mapping: Mapping,
                 subjects: Subjects, *, log: Log, run_id: str, dry_run: bool, allow_restricted: bool = False,
                 cutoffs: dict[str, datetime] | None = None, users: set[str] | None = None, batch: int = 500,
                 kept: dict[str, set[str]] | None = None):
        self.spec, self.src_pg, self.dst_pg = spec, src_pg, dst_pg
        self.mapping, self.subjects, self.log, self.run_id = mapping, subjects, log, run_id
        self.dry_run, self.allow_restricted, self.batch = dry_run, allow_restricted, batch
        self.cutoffs = cutoffs or {}
        self.users = users                   # --users: only rows owned by these source users
        self.kept = kept if kept is not None else {}   # store -> source keys this run migrates (parents)
        self.now = datetime.now(timezone.utc)
        self.result = TableResult(spec.store)

    def _owner_target(self, owner: str | None) -> tuple[str, str | None]:
        """(action, owner value in the target). action: keep | drop:<reason> | stop"""
        s = self.spec
        if owner is None:
            return "keep", None
        if owner in self.subjects.erased:
            return ("keep", owner) if s.legal_record else ("drop:erased", None)
        if owner in self.mapping.excluded:             # decided not to move, legal records included
            return "drop:by_decision", None
        target = self.mapping.target(owner)
        if target is None:
            return "stop", None
        if owner in self.subjects.restricted and not (s.legal_record or self.allow_restricted):
            return "drop:restricted", None
        return "keep", target

    def plan_row(self, row: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        s = self.spec
        if s.row_filter and (reason := s.row_filter(row, self.now)):
            return f"drop:{reason}", None
        category = s.retention(row) if callable(s.retention) else s.retention
        if category and s.time_column and category in self.cutoffs:
            ts = row.get(s.time_column)
            if ts is not None and ts < self.cutoffs[category]:
                return "drop:expired", None
        owner = row.get(s.owner) if s.owner else None
        action, new_owner = self._owner_target(owner)
        if action != "keep":
            return action, None
        out = dict(row)
        if s.owner and s.owner in row:       # a source without the owner column (benchmark_schemas before 006)
            out[s.owner] = new_owner         # has nothing to rewrite; adding it would plan a column never copied
        for actor in s.actors:
            if out.get(actor) is not None and out[actor] not in self.subjects.erased:   # never tie an erased
                mapped = self.mapping.actor_target(out[actor])                       # subject to a v0.5 account
                if mapped is None:
                    self.result.unmapped_actors += 1
                else:
                    if self.mapping.target(out[actor]) is None:
                        self.result.actors_outside_run += 1   # its account comes with a later run
                    out[actor] = mapped
        if s.rewrite:
            s.rewrite(out, new_owner)
        if not s.copy_key:
            out.pop(s.key, None)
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
            if s.placeholder_without and s.placeholder_without not in src_cols:
                if await src.fetchval(f"SELECT EXISTS (SELECT 1 FROM {_q(s.table)})"):  # nosec B608 -- name from TABLES, quoted by _q()
                    raise _Stop(f"the source table is the pre-{s.placeholder_without} placeholder and holds rows; "
                                "map them by hand first")
                r.status, r.reason = "no_data", "empty placeholder in the source (never written)"
                return r
            if dst is not None:
                dst_cols = await _columns(dst, s.table)
                if not dst_cols:
                    raise _Stop("table missing in the target -- apply v0.5's 03-database init SQL first")
                lost = [c for c in src_cols if c not in dst_cols and not (c in s.key_cols and not s.copy_key)]
                if lost:
                    raise _Stop(f"source columns the target does not have: {lost}")
                if not self.dry_run:
                    for stmt in LEDGER_DDL:
                        await dst.execute(stmt)
            r.columns = [c for c in src_cols if s.copy_key or c not in s.key_cols]
            await self._copy(src, dst, src_cols)
            r.status = "dry_run" if self.dry_run else "done"
        except _Stop as exc:
            r.status, r.reason = "stopped", str(exc)
        except Exception as exc:                       # noqa: BLE001
            r.status, r.reason = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            await src.close()
            if dst is not None:
                await dst.close()
        self.log.event("postgres_table", level=outcome_level(r.status),
                       store=s.store, status=r.status, why=r.reason, source=r.source, migrated=r.migrated,
                       unchanged=r.unchanged, excluded=dict(r.excluded), held_back=sum(r.stopped_users.values()),
                       conflicts=len(r.conflicts), unmapped_actors=r.unmapped_actors)
        return r

    async def _copy(self, src: asyncpg.Connection, dst: asyncpg.Connection | None, cols: list[str]) -> None:
        r, s = self.result, self.spec
        ledger_ready = dst is not None and await dst.fetchval("SELECT to_regclass('raptor_migration.ledger')") is not None
        last: tuple | None = None
        keys = ", ".join(_q(c) for c in s.key_cols)
        while True:
            params: list[Any] = []
            conds: list[str] = []
            if last is not None:
                params += list(last)
                marks = ", ".join(f"${i + 1}" for i in range(len(last)))
                conds.append(f"({keys}) > ({marks})")
            if self.users is not None and s.owner and s.owner in cols:   # no owner column: every row is ownerless
                params.append(sorted(self.users))
                conds.append(f"({_q(s.owner)} = ANY(${len(params)}::text[]) OR {_q(s.owner)} IS NULL)")
            rows = [dict(x) for x in await src.fetch(
                f"SELECT {', '.join(_q(c) for c in cols)} FROM {_q(s.table)} WHERE {' AND '.join(conds) or 'TRUE'} "  # nosec B608 -- identifiers come from TABLES and information_schema, quoted by _q()
                f"ORDER BY {keys} LIMIT {self.batch}", *params)]
            if not rows:
                break
            last = tuple(rows[-1][c] for c in s.key_cols)
            planned = [(row, *self.plan_row(row)) for row in rows]
            parents = await self._parents_present(dst, ledger_ready, planned)
            page: list[tuple[str, dict[str, Any], str]] = []
            for row, action, out in planned:
                r.source += 1
                if action == "stop":
                    r.stopped_users[row.get(s.owner)] += 1
                    continue
                if action.startswith("drop:"):
                    r.excluded[action[5:]] += 1
                    continue
                if s.parent and row.get(s.parent[0]) is not None and str(row[s.parent[0]]) not in parents:
                    r.excluded["parent_not_migrated"] += 1
                    continue
                h = record_hash(_normal(out))
                r.hashes.append(h)
                r.pairs[s.key_of(row)] = h
                page.append((s.key_of(row), out, h))
            await self._write(dst, page, ledger_ready)
            if len(rows) < self.batch:
                break
        self.kept[s.store] = set(r.pairs)

    async def _parents_present(self, dst: asyncpg.Connection | None, ledger_ready: bool, planned: list) -> set[str]:
        """Parent keys this run migrates, plus (for a partial --users run) those an earlier run did."""
        s = self.spec
        if not s.parent:
            return set()
        store = f"{s.database}.{s.parent[1]}"
        wanted = {str(row[s.parent[0]]) for row, action, _ in planned
                  if action == "keep" and row.get(s.parent[0]) is not None}
        present = wanted & self.kept.get(store, set())
        if dst is not None and ledger_ready and wanted - present:
            present |= {x["source_key"] for x in await dst.fetch(
                "SELECT source_key FROM raptor_migration.ledger WHERE store = $1 AND source_key = ANY($2::text[])",
                store, sorted(wanted - present))}
        return present

    async def _write(self, dst: asyncpg.Connection | None, page: list[tuple[str, dict[str, Any], str]],
                     ledger_ready: bool) -> None:
        r, s = self.result, self.spec
        if not page:
            return
        known: dict[str, str] = {}
        if dst is not None and (ledger_ready or not self.dry_run):
            rows = await dst.fetch("SELECT source_key, row_hash FROM raptor_migration.ledger "
                                   "WHERE store = $1 AND source_key = ANY($2::text[])", s.store, [k for k, *_ in page])
            known = {x["source_key"]: x["row_hash"] for x in rows}
        todo = []
        for key, out, h in page:
            if key in known:
                r.unchanged += 1
                if known[key] != h:
                    r.conflicts.append(f"{key}: source changed since it was migrated")
            else:
                todo.append((key, out, h))
        if s.copy_key and dst is not None and todo:
            taken = await _existing_keys(dst, s, [out for _, out, _ in todo])
            for key, out, h in list(todo):
                if s.key_of(out) in taken:
                    todo.remove((key, out, h))
                    r.conflicts.append(f"{key}: the target already has this {'/'.join(s.key_cols)}, "
                                       "not written by the migration")
        r.migrated += len(todo)
        if self.dry_run or dst is None or not todo:
            return
        async with dst.transaction():
            for key, out, h in todo:
                cols = list(out)
                new = await dst.fetchrow(
                    f"INSERT INTO {_q(s.table)} ({', '.join(_q(c) for c in cols)}) "  # nosec B608 -- identifiers come from TABLES and information_schema, quoted by _q()
                    f"VALUES ({', '.join(f'${i + 1}' for i in range(len(cols)))}) "
                    f"RETURNING {', '.join(_q(c) for c in s.key_cols)}",
                    *[out[c] for c in cols])
                await dst.execute("INSERT INTO raptor_migration.ledger (store, source_key, target_key, row_hash, run_id) "
                                  "VALUES ($1, $2, $3, $4, $5)", s.store, key, s.key_of(dict(new)), h, self.run_id)


class _Stop(Exception):
    pass


async def _existing_keys(dst: asyncpg.Connection, s: TableSpec, rows: list[dict[str, Any]]) -> set[str]:
    """Which of these rows' keys the target table already has (as key_of() text)."""
    cols = s.key_cols
    arrays = [[str(r[c]) for r in rows] for c in cols]
    found = await dst.fetch(
        f"SELECT {', '.join(_q(c) for c in cols)} FROM {_q(s.table)} "  # nosec B608 -- identifiers come from TABLES, quoted by _q()
        f"WHERE ({', '.join(f'{_q(c)}::text' for c in cols)}) IN "
        f"(SELECT * FROM unnest({', '.join(f'${i + 1}::text[]' for i in range(len(cols)))}))", *arrays)
    return {s.key_of(dict(x)) for x in found}


async def reconcile_table(spec: TableSpec, plan: TableResult, dst_pg: PgEndpoint, mapping: Mapping,
                          subjects: Subjects, sample: int = 5) -> dict[str, Any]:
    """Planned rows vs what the target holds for them (through the ledger), plus an owner spot-check."""
    dst = await connect(dst_pg, spec.database)
    try:
        if await dst.fetchval("SELECT to_regclass('raptor_migration.ledger')") is None:
            return {"store": spec.store, "match": not plan.pairs, "missing_in_target": len(plan.pairs),
                    "changed": 0, "owner_failures": []}
        ledger = {x["source_key"]: x["target_key"] for x in await dst.fetch(
            "SELECT source_key, target_key FROM raptor_migration.ledger WHERE store = $1", spec.store)}
        missing = [k for k in plan.pairs if k not in ledger]
        changed, owner_failures = [], []
        cols = plan.columns
        targets = [ledger[k] for k in plan.pairs if k in ledger]
        rows = {}
        key_cols = spec.key_cols
        for i in range(0, len(targets), 1000):
            chunk = targets[i:i + 1000]
            parts = [[t] for t in chunk] if isinstance(spec.key, str) else [json.loads(t) for t in chunk]
            arrays = [[p[j] for p in parts] for j in range(len(key_cols))]
            for x in await dst.fetch(
                    f"SELECT {', '.join(_q(c) for c in dict.fromkeys([*key_cols, *cols]))} FROM {_q(spec.table)} "  # nosec B608 -- identifiers come from TABLES and information_schema, quoted by _q()
                    f"WHERE ({', '.join(f'{_q(c)}::text' for c in key_cols)}) IN "
                    f"(SELECT * FROM unnest({', '.join(f'${j + 1}::text[]' for j in range(len(key_cols)))}))", *arrays):
                d = dict(x)
                rows[spec.key_of(d)] = {c: d[c] for c in cols}
        reverse = {v: k for k, v in mapping.pairs.items()}
        for n, k in enumerate(k for k in plan.pairs if k in ledger):
            row = rows.get(ledger[k])
            if row is None:
                missing.append(k)
                continue
            if record_hash(_normal(row)) != plan.pairs[k]:
                changed.append(k)
            if n < sample and spec.owner and row.get(spec.owner) is not None:
                owner = row[spec.owner]
                if owner not in reverse and owner not in subjects.erased:
                    owner_failures.append(f"{k}: owner {owner} is neither a mapped target nor an erased subject")
        return {"store": spec.store, "match": not missing and not changed and not owner_failures,
                "planned": len(plan.pairs), "missing_in_target": len(missing), "changed": len(changed),
                "changed_examples": changed[:5], "owner_failures": owner_failures}
    finally:
        await dst.close()
