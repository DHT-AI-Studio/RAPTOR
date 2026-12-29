"""Module 25's per-user ArcadeDB databases, reversed: v0.5 -> v0.4.

Adaptive on the v0.4 side, so it works whether v0.4 is a running deployment or brand empty:
list the user databases v0.4 already has, and for each user the mapping rolls back, fill the one
that is missing (create the database and its types directly) and write into the one that is
already there. Records are UPSERTed by their unique key and edges are created only when v0.4 does
not already link their endpoints, so a re-run duplicates nothing and resumes where a failed run
stopped.

Per record:
- a v0.5-only type (scope.ARCADEDB_V05_ONLY) has no v0.4 target -- it is left in v0.5, counted
  as orphaned, never written here and never deleted from the live store;
- a v0.4 type is written as it stands, except a TemporalFact, whose v0.5 backfill is undone: the
  original strings in time_start_raw / time_end_raw become time_start / time_end again and the
  derived backfill properties are dropped, so the record equals its v0.4 source.

The v0.5 backup is never read or written by this module -- it converts from the live v0.5 store.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app import rules
from app.arcade import Arcade, ident
from app.mapping import db_name_for
from app.scope import ARCADEDB_V04, ARCADEDB_V05_ONLY

# Module 25's per-user database types and their unique key -- the v0.4 subset of data-migration's
# personal_db.KEYS; the five v0.5-only types are in ARCADEDB_V05_ONLY (orphaned, not matched here).
KEYS: dict[str, str] = {
    "Source": "version_id", "Chunk": "chunk_id", "Entity": "entity_id", "TemporalFact": "fact_id",
    "FaceTrace": "trace_id", "Face": "face_id", "FaceGroup": "group_id", "Identity": "identity_id",
    "IdentityHistory": "history_id",
}
# the source version a record belongs to -- data-migration personal_db.VERSION_FIELD, v0.4 types
VERSION_FIELD = {"Source": "version_id", "Chunk": "version_id", "FaceTrace": "version_id", "Face": "version_id",
                 "FaceGroup": "version_id", "TemporalFact": "source_version_id"}
# v0.5 Module 25's purge_face_layer() types: what a face-consent withdrawal deletes
FACE_LAYER = frozenset({"IdentityHistory", "Identity", "FaceGroup", "FaceTrace", "Face"})
EDGES = ("HAS_CHUNK", "MENTIONS", "RELATION", "CO_OCCURS_WITH", "HAS_TEMPORAL_FACT", "OBSERVED_IN",
         "MENTIONED_IN", "TRACE_IN_SOURCE", "HAS_KEY_FACE", "TRACE_IN_GROUP", "GROUP_OF_IDENTITY",
         "HAS_PROFILE_FACE")
# v0.5-era TemporalFact props (reversibility matrix TMP-3/4/8, P16's ref_terms, confirmed_active_hi);
# reversing drops every one so the record equals its v0.4 source. v0.4's own props --
# fact_id/entity/relation/value/status, entity_id/confidence/source_version_id, the original
# dates -- are deliberately absent.
BACKFILL_PROPS = ("time_start", "time_end", "time_start_raw", "time_end_raw", "s_state", "e_state",
                  "s_lo", "s_hi", "e_lo", "e_hi", "precision", "timezone", "timeline_id", "axis",
                  "time_unit", "normalizer_version", "migration_version", "quarantine_reason",
                  "requires_reextraction", "reextraction_reason", "extent", "anchor", "date_text",
                  "source_sentence", "evidence_offsets", "confirmed_active_at", "confirmed_active_hi",
                  "derived", "support_ids", "network_version", "media_start_ms", "media_end_ms",
                  "extractor_version", "links", "ref_terms")


# Props that tell parallel edges between one endpoint pair apart, as module 25's writers dedupe
# them (graph_indexer.index_relation: relation + source_version_id). Every other edge type is
# one per endpoint pair, so mutable props (CO_OCCURS_WITH.weight) stay out of its identity.
EDGE_DISCRIMINATORS = {"RELATION": ("relation", "source_version_id")}


def edge_id(e: str, out_ref: tuple[str, Any], in_ref: tuple[str, Any], row: dict[str, Any]) -> str:
    base = f"{out_ref[0]}|{out_ref[1]}|{in_ref[0]}|{in_ref[1]}"
    props = EDGE_DISCRIMINATORS.get(e)
    if not props:
        return base
    return base + "|" + json.dumps([row.get(p) for p in props], default=str)


_RID = re.compile(r"#\d+:\d+")


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("@")}


def _digest(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(_strip(row), sort_keys=True, default=str).encode("utf-8")).hexdigest()


def reverse_temporal_fact(rec: dict[str, Any]) -> dict[str, Any]:
    """Undo the v0.5 backfill: on a backfilled fact (migration_version set) the original strings
    become the dates again; on one the backfill never reached, its own dates stand. Derived props
    go either way. The guard is the forward tool's comparable(), mirrored -- without it a fact the
    backfill never touched would lose its dates to None."""
    out = {k: v for k, v in rec.items() if k not in BACKFILL_PROPS}
    backfilled = rec.get("migration_version")
    out["time_start"] = rec.get("time_start_raw") if backfilled else rec.get("time_start")
    out["time_end"] = rec.get("time_end_raw") if backfilled else rec.get("time_end")
    return out


# orphaned content a v0.4 that already holds a copy keeps serving: listed for the operator
CONTENT_GONE = frozenset({"expired", "moderation_removed", "moderation_flagged", "moderation_source"})


def derived(t: str, rec: dict[str, Any]) -> bool:
    """A temporal-v2 inference (temporal_jobs' tf-der-*): no v0.4 equivalent, and no original
    dates for reverse_temporal_fact to restore -- orphaned, like the other v0.5-era data."""
    return t == "TemporalFact" and bool(rec.get("derived"))


def reverse_record(t: str, rec: dict[str, Any], branch_map: tuple[str, str] | None = None) -> dict[str, Any]:
    rec = _strip(rec)
    if t == "TemporalFact":
        rec = reverse_temporal_fact(rec)
    # v0.5 Module 04 returns the branch itself as the ref of a re-uploaded identical seed photo;
    # the 04 leg renames that branch to the v0.4 sub
    if branch_map and t in ("Face", "Identity") and rec.get("image_version_id") == branch_map[0]:
        rec["image_version_id"] = branch_map[1]
    return rec


@dataclass
class TypeStats:
    source: int = 0
    reversed: int = 0
    unchanged: int = 0
    orphaned: Counter = field(default_factory=Counter)
    null_key: int = 0          # records whose unique key is NULL -- unmatchable, left in v0.5


@dataclass
class UserResult:
    source_user: str                      # the v0.5 user being rolled back
    target_user: str                      # the v0.4 user it maps to
    source_database: str
    target_database: str
    status: str = "pending"               # done | dry_run | no_data | stopped | failed
    reason: str | None = None
    types: dict[str, TypeStats] = field(default_factory=dict)
    plan_hashes: dict[str, dict[str, Any]] = field(default_factory=dict)   # type -> {key: digest}
    plan_edges: dict[str, set[str]] = field(default_factory=dict)          # edge type -> {out|outkey|in|inkey}
    gone_on_v05: bool = False             # v0.5 has no database for the user while v0.4 still has one (listed only with v0.5 audit evidence)

    def as_dict(self) -> dict[str, Any]:
        return {"store": "arcadedb_personal", "source_user": self.source_user, "target_user": self.target_user,
                "source_database": self.source_database, "target_database": self.target_database,
                "status": self.status, "reason": self.reason,
                "types": {t: {"source": s.source, "reversed": s.reversed, "unchanged": s.unchanged,
                              "null_key": s.null_key,
                              "orphaned": dict(s.orphaned)} for t, s in self.types.items()
                          if s.source or s.null_key}}


class MisdirectedProvision(RuntimeError):
    """DST_PERSONAL_DB_URL's Module 25 wrote the database somewhere other than DST_ARCADEDB_URL:
    the whole leg stops, so no further user is provisioned there."""


def expired_versions(rows: list[dict[str, Any]], now_ms: int) -> set[str]:
    """SourceExpiry version_ids not rolled back: swept, or pending past a set date. A pending
    row with no expires_at has no date yet -- kept."""
    return {r["version_id"] for r in rows
            if r.get("state") != "pending" or (r.get("expires_at") is not None and r["expires_at"] <= now_ms)}


class ReverseUser:
    """Roll one v0.5 user's database back into v0.4."""

    def __init__(self, src: Arcade, dst: Arcade | None, source_user: str, target_user: str, *,
                 dry_run: bool, batch: int = 200, provision_url: str | None = None, timeout: float = 120.0,
                 skip_types: frozenset[str] = frozenset()):
        self.src, self.dst = src, dst
        self.provision_url, self.timeout = provision_url, timeout
        self.skip_types = skip_types     # face layer of an unfinished face-consent withdrawal
        self.dry_run, self.batch = dry_run, batch
        self.source_user, self.target_user = source_user, target_user
        self.sdb, self.ddb = db_name_for(source_user), db_name_for(target_user)
        self.result = UserResult(source_user, target_user, self.sdb, self.ddb)
        self.rid_keys: dict[str, tuple[str, str]] = {}   # v0.5 vertex @rid -> (type, key value)
        self._edge_rids: dict[tuple[str, str], str] = {}   # (edge type, edge_id) -> v0.4 @rid
        self.deleted_identities: set[str] = set()
        self.content_gone: dict[str, set[str]] = {}   # type -> keys orphaned as moderated / expired
        self.edges_gone_held: list[str] = []          # "<edge type>\t<edge id>" of those v0.4 still holds
        self._expired: set[str] = set()      # v0.5 source versions past their SourceExpiry
        self._moderated: set[str] = set()    # v0.5 source versions a moderator flagged / removed
        self._entity_versions: dict[str, set[str]] = {}   # entity_id -> versions mentioning it
        self._edge_props: dict[tuple[str, str], set[str]] = {}   # (edge type, edge_id) -> v0.4 property names

    async def run(self) -> UserResult:
        r = self.result
        try:
            if not await self.src.database_exists(self.sdb):
                r.status = "no_data"
                # the forward move made one for every user it carried: none now means deleted on v0.5
                r.gone_on_v05 = self.dst is not None and await self.dst.database_exists(self.ddb)
                return r
            src_types = await self.src.types(self.sdb)
            await self._prepare_target(src_types)
            if "SourceExpiry" in src_types:
                now_ms = int(rules.run_now().timestamp() * 1000)     # the run's clock, as 03/04 use
                rows = await self.src.query(self.sdb, "SELECT version_id, state, expires_at FROM SourceExpiry", {})
                self._expired = expired_versions(rows, now_ms)
            if "Source" in src_types:
                # a source a moderator flagged / removed: its facts, faces and entity-only entities go with it
                rows = await self.src.query(self.sdb, "SELECT version_id FROM Source WHERE "
                                            "review_status = 'removed' OR review_status = 'flagged'", {})
                self._moderated = {r["version_id"] for r in rows if r.get("version_id")}
            if (self._expired or self._moderated) and "Entity" in src_types:
                ents = await self.src.query(
                    self.sdb, "SELECT entity_id, in('MENTIONS').version_id AS c, "
                              "out('MENTIONED_IN').version_id AS s FROM Entity", {})
                self._entity_versions = {r["entity_id"]: {v for v in (r.get("c") or []) + (r.get("s") or []) if v}
                                         for r in ents}
            if "Identity" in src_types:
                # Face is copied before Identity: the deleted ids are needed for its seeds first
                gone = await self.src.query(self.sdb, "SELECT identity_id FROM Identity "
                                            "WHERE identity_status = 'deleted'", {})
                self.deleted_identities = {r["identity_id"] for r in gone}
            for t in KEYS:
                if t in self.skip_types and t in src_types:
                    self.result.types.setdefault(t, TypeStats()).orphaned["withdrawal_unfinished"] += 1
                elif t in src_types:
                    await self._copy_records(t, src_types[t])
            # What v0.4 already holds, resolved by endpoints, so a re-run recreates no edge twice.
            existing_edges: dict[str, dict[str, str]] = {}
            if not self.dry_run and self.dst is not None:
                _, held = await self.target_state()
                existing_edges = {e: dict(x.rsplit("#", 1) for x in xs) for e, xs in held.items()}
            for e in EDGES:
                if e in src_types:
                    await self._copy_edges(e, existing_edges.get(e, {}))
            r.status = "dry_run" if self.dry_run else "done"
        except MisdirectedProvision:
            raise                                       # not one user's failure: the leg stops
        except Exception as exc:                        # noqa: BLE001 -- one user's failure must not stop the others
            r.status, r.reason = "failed", f"{type(exc).__name__}: {exc}"
        return r

    async def target_state(self) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
        """(records, edges): what v0.4 holds now -- type -> {key: digest} for records, and
        edge type -> {edge_id()} for edges. A re-query of v0.4 after the
        write, for verify.check_arcade -- replaying is not assumed correct. The rid -> key map built
        while re-querying the records resolves each v0.4 edge's endpoints back to keys."""
        records: dict[str, dict[str, Any]] = {}
        edges: dict[str, set[str]] = {}
        if self.dst is None or not await self.dst.database_exists(self.ddb):
            return records, edges
        types = await self.dst.types(self.ddb)
        rid_keys: dict[str, tuple[str, str]] = {}
        for t, key in KEYS.items():
            if t not in types:
                continue
            qt, qk = ident(t), ident(key)
            digests: dict[str, Any] = {}
            last: Any = None
            while True:
                where = f"{qk} IS NOT NULL" + ("" if last is None else f" AND {qk} > :last")
                rows = await self.dst.query(self.ddb,
                                            f"SELECT FROM {qt} WHERE {where} ORDER BY {qk} LIMIT {int(self.batch)}",  # nosec B608
                                            {"last": last})
                if not rows:
                    break
                last = rows[-1][key]
                for row in rows:
                    digests[str(row[key])] = _digest(row)
                    rid_keys[row["@rid"]] = (t, str(row[key]))
                if len(rows) < self.batch:
                    break
            records[t] = digests
        for e in EDGES:
            if e not in types:
                continue
            resolved: set[str] = set()
            last_e: Any = None
            while True:
                where = "" if last_e is None else "WHERE @rid > :last"
                rows = await self.dst.query(self.ddb,
                                            f"SELECT FROM {ident(e)} {where} ORDER BY @rid LIMIT {int(self.batch)}",  # nosec B608
                                            {"last": last_e})
                if not rows:
                    break
                last_e = rows[-1]["@rid"]
                for row in rows:
                    out_ref = rid_keys.get(row.get("@out"))
                    in_ref = rid_keys.get(row.get("@in"))
                    if out_ref is not None and in_ref is not None:
                        endpoint = edge_id(e, out_ref, in_ref, row)
                        resolved.add(f"{endpoint}#{_digest(row)}")
                        self._edge_rids[(e, endpoint)] = row["@rid"]
                        self._edge_props[(e, endpoint)] = set(_strip(row))
                if len(rows) < self.batch:
                    break
            edges[e] = resolved
        return records, edges

    async def _prepare_target(self, src_types: dict[str, str]) -> None:
        """Make sure the v0.4 database and the boundary types the source holds exist -- adaptively:
        reuse a database v0.4 already has, creating only the types it lacks (one made before e.g.
        the face layer would fail every write into those), else create the database and its types.
        Types v0.4 already has are left untouched: a UNIQUE index forced onto a live type could fail
        on its existing rows."""
        if self.dst is None:
            return
        exists = await self.dst.database_exists(self.ddb)
        if self.dry_run:
            if not exists and not self.provision_url:        # the gate must fail as the real run will
                raise RuntimeError(f"{self.ddb} does not exist in v0.4 and DST_PERSONAL_DB_URL is not set")
            return
        if self.provision_url and not exists:
            # only for a database v0.4 lacks, checked right after: a DST_PERSONAL_DB_URL that
            # reaches another Module 25 (v0.5's) stops the whole leg at the first such user.
            # v0.4 Module 25's own init: the database plus its full schema -- the
            # embedding property types and the FULL_TEXT / vector indexes search needs, which raw
            # DDL here would not declare before the records go in
            import httpx
            async with httpx.AsyncClient(timeout=self.timeout) as http:
                resp = await http.post(f"{self.provision_url}/internal/db/init",
                                       headers={"X-User-ID": self.target_user})
            if resp.status_code >= 400:
                raise RuntimeError(f"v0.4 Module 25 /internal/db/init answered HTTP {resp.status_code}")
            if not await self.dst.database_exists(self.ddb):
                # DST_PERSONAL_DB_URL reached a Module 25 that writes to another ArcadeDB --
                # possibly v0.5's: stop before anything else lands there
                raise MisdirectedProvision(f"DST_PERSONAL_DB_URL provisioned {self.ddb}, but it is not on "
                                           "DST_ARCADEDB_URL -- that Module 25 writes to another ArcadeDB")
        elif not exists:
            raise RuntimeError(f"{self.ddb} does not exist in v0.4 and DST_PERSONAL_DB_URL is not set -- "
                               "a database created here would lack Module 25's search indexes")
        have = set(await self.dst.types(self.ddb))
        ddl: list[str] = []
        for t, kind in src_types.items():
            if t in have or t in ARCADEDB_V05_ONLY or kind not in ("vertex", "edge", "document"):
                continue
            boundary = ARCADEDB_V04 if kind == "vertex" else EDGES if kind == "edge" else frozenset()
            if t not in boundary:
                continue    # a type the v0.4 boundary does not know: orphaned like v0.5-only, never created here
            ddl.append(f"CREATE {kind.upper()} TYPE {ident(t)} IF NOT EXISTS")
            if t in KEYS:
                ddl += [f"CREATE PROPERTY {ident(t)}.{ident(KEYS[t])} IF NOT EXISTS STRING",
                        f"CREATE INDEX IF NOT EXISTS ON {ident(t)} ({ident(KEYS[t])}) UNIQUE"]
        for stmt in ddl:
            await self.dst.command(self.ddb, stmt)

    def _orphan_reason(self, t: str, row: dict[str, Any]) -> str | None:
        if derived(t, row):
            return "derived_fact"
        # expired on v0.5 (the forward tool's rule): v0.4 has no SourceExpiry and no sweeper, so
        # reversed it would stay searchable forever, beside an asset the 03/04 legs left out
        if (vf := VERSION_FIELD.get(t)) and row.get(vf) in self._expired:
            return "expired"
        ents = self._entity_versions.get(row.get("entity_id")) if t == "Entity" else None
        if ents and ents <= self._expired:
            return "expired"        # only expired sources mention it
        # v0.4 search has no review_status filter, and an `archived` copy would not hold: v0.4's
        # indexer rewrites Chunk/Source status by version_id on every asset status event
        if t in ("Chunk", "Source") and row.get("review_status") in ("removed", "flagged"):
            return f"moderation_{row['review_status']}"
        if (vf and row.get(vf) in self._moderated) or (ents and ents <= self._expired | self._moderated):
            return "moderation_source"
        # a person deleted on v0.5 is a soft delete (identity_status 'deleted', seeds kept for undo);
        # v0.4 knows no such status and would list it and match new faces to its seeds
        if t == "Identity" and row.get("identity_status") == "deleted":
            return "deleted_identity"
        if t == "Face" and row.get("kind") == "seed" and row.get("identity_id") in self.deleted_identities:
            return "deleted_identity_seed"
        return None

    async def _copy_records(self, t: str, kind: str) -> None:
        key = KEYS[t]
        qt, qk = ident(t), ident(key)
        stats = self.result.types.setdefault(t, TypeStats())
        # a record whose unique key is NULL can be neither matched nor UPSERTed -- it stays in
        # v0.5; counted here so the report names what the reverse could not carry
        nulls = await self.src.query(self.sdb, f"SELECT count(*) AS n FROM {qt} WHERE {qk} IS NULL", {})  # nosec B608 -- ident()
        stats.null_key = int(nulls[0]["n"]) if nulls else 0
        last: Any = None
        while True:
            where = f"{qk} IS NOT NULL" + ("" if last is None else f" AND {qk} > :last")
            rows = await self.src.query(self.sdb,
                                        f"SELECT FROM {qt} WHERE {where} ORDER BY {qk} LIMIT {int(self.batch)}",  # nosec B608 -- names pass ident()
                                        {"last": last})
            if not rows:
                break
            last = rows[-1][key]
            stats.source += len(rows)
            rows_kept = []
            for row in rows:
                if why := self._orphan_reason(t, row):
                    stats.orphaned[why] += 1
                    if why in CONTENT_GONE:
                        self.content_gone.setdefault(t, set()).add(str(row[key]))
                else:
                    rows_kept.append(row)
            for row in rows_kept:
                if kind == "vertex":
                    # for _copy_edges to resolve endpoints; a derived fact's edges are orphaned with it
                    self.rid_keys[row["@rid"]] = (t, row[key])
            keep = [reverse_record(t, row, (self.source_user, self.target_user)) for row in rows_kept]
            await self._write_records(t, key, keep, stats)
            if len(rows) < self.batch:
                break

    async def _write_records(self, t: str, key: str, keep: list[dict[str, Any]], stats: TypeStats) -> None:
        if self.dry_run or self.dst is None:
            stats.reversed += len(keep)
            return
        for rec in keep:                       # what the run intends v0.4 to hold, for check_arcade
            self.result.plan_hashes.setdefault(t, {})[str(rec[key])] = _digest(rec)
        statements, params = [], {}
        for i, rec in enumerate(keep):
            statements.append(f"UPDATE {ident(t)} CONTENT :c{i} UPSERT WHERE {ident(key)} = :k{i}")  # nosec B608
            params[f"c{i}"], params[f"k{i}"] = rec, rec[key]
        await self.dst.script(self.ddb, statements, params)
        stats.reversed += len(keep)

    async def _copy_edges(self, e: str, existing: dict[str, str]) -> None:
        """Edges are matched by edge_id() -- endpoints' keys plus the type's discriminators; a
        v0.5-only endpoint's edge is orphaned. An edge v0.4 already holds (existing: edge_id ->
        property digest) is not created again; its properties are rewritten when v0.5 changed them
        (CO_OCCURS_WITH.weight grows on every re-index). Plan entries carry the digest, so the
        check sees a stale property too.
        A dry run counts what the real run would create -- the plan stays symmetric with the
        record counts, or the dry-run report understates the rollback."""
        if self.dst is None and not self.dry_run:
            return
        stats = self.result.types.setdefault(e, TypeStats())
        planned: set[str] = set()       # edge ids already taken this run
        last: str | None = None
        while True:
            where = "" if last is None else "WHERE @rid > :last"
            rows = await self.src.query(self.sdb,
                                        f"SELECT FROM {ident(e)} {where} ORDER BY @rid LIMIT {int(self.batch)}",  # nosec B608
                                        {"last": last})
            if not rows:
                break
            last = rows[-1]["@rid"]
            stats.source += len(rows)
            # Edge reversal: re-create each edge between the (already-reversed) endpoint records.
            # Endpoints whose type is v0.5-only are orphaned -- the edge goes with them.
            statements, params = [], {}
            for i, row in enumerate(rows):
                out_ref = self.rid_keys.get(row.get("@out"))
                in_ref = self.rid_keys.get(row.get("@in"))
                vers = {row.get(f) for f in ("source_version_id", "version_id")} - {None}
                # the forward tool's EDGE_VERSION_FIELDS rule; a moderated source's edges go with it too
                why = "expired" if vers & self._expired else "moderation_source" if vers & self._moderated else None
                if why:
                    stats.orphaned[why] += 1
                    if out_ref and in_ref and (held := edge_id(e, out_ref, in_ref, row)) in existing:
                        self.edges_gone_held.append(f"{e}\t{held}")    # v0.4's copy still serves it
                    continue
                if out_ref is None or in_ref is None:
                    stats.orphaned["endpoint_orphaned"] += 1   # a v0.5-only endpoint -- the edge goes with it
                    continue
                out_t, out_k = out_ref
                in_t, in_k = in_ref
                endpoint = edge_id(e, out_ref, in_ref, row)
                if endpoint in planned:
                    # a parallel v0.5 edge with the same identity: v0.4 gets one, the first, or
                    # its digest and the other's could never both match and the check fails every run
                    stats.orphaned["parallel_edge"] += 1
                    continue
                planned.add(endpoint)
                if self.dry_run:
                    stats.reversed += 1     # what the real run would create; nothing planned or written
                    continue
                props = _strip(row)
                want = _digest(row)
                self.result.plan_edges.setdefault(e, set()).add(f"{endpoint}#{want}")
                if endpoint in existing:
                    rid = self._edge_rids.get((e, endpoint), "")
                    if existing[endpoint] == want or not _RID.fullmatch(rid):
                        stats.unchanged += 1
                        continue
                    statements.append(f"UPDATE {rid} MERGE :p{i}")   # nosec B608 -- rid matched _RID
                    # MERGE never drops a property: one v0.5 unset would keep the digest off forever
                    if dropped := sorted(self._edge_props.get((e, endpoint), set()) - set(props)):
                        statements.append(f"UPDATE {rid} REMOVE {', '.join(ident(k) for k in dropped)}")  # nosec B608
                    params[f"p{i}"] = props
                    existing[endpoint] = want
                    continue
                existing[endpoint] = want
                statements.append(
                    f"LET edge{i} = CREATE EDGE {ident(e)} FROM (SELECT FROM {ident(out_t)} WHERE {ident(KEYS[out_t])} = :o{i}) "  # nosec B608
                    f"TO (SELECT FROM {ident(in_t)} WHERE {ident(KEYS[in_t])} = :i{i}) CONTENT :p{i}")
                params.update({f"o{i}": out_k, f"i{i}": in_k, f"p{i}": props})
            if statements:
                await self.dst.script(self.ddb, statements, params)
                stats.reversed += len(statements)
            if len(rows) < self.batch:
                break
