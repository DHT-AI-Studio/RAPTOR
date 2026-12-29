"""Pure comparison helpers, unit-tested without any store: canonical record hashes, order-independent
digests, and the baseline-vs-restored comparisons.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)

def record_hash(record: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(record).encode("utf-8")).hexdigest()

def digest(hashes: Any) -> str:
    h = hashlib.sha256()
    for item in sorted(hashes):
        h.update(item.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()

def _strip(row: dict[str, Any]) -> dict[str, Any]:
    """Drop ArcadeDB's @-prefixed bookkeeping (@rid/@type/@…) so two copies of a record
    hash equal regardless of their internal rid — the migration tool's _strip."""
    return {k: v for k, v in row.items() if not k.startswith("@")}

def _content_hash(t: str, rec: dict[str, Any]) -> str:
    """The content hash the isolation spot-check compares. record_hash over the stripped
    record; TemporalFact is compared on its original dates (the rollback tool's
    reverse_temporal_fact(), the full v0.5-era set per the reversibility matrix), so a
    normalised fact still equals its source."""
    body = rec
    if t == "TemporalFact":
        backfilled = rec.get("migration_version")
        body = {k: v for k, v in rec.items() if k not in _BACKFILL_PROPS}
        # a derived fact (temporal_jobs) has migration_version but no raw strings: its own dates stand
        raw = backfilled and "time_start_raw" in rec
        body["time_start"] = rec.get("time_start_raw") if raw else rec.get("time_start")
        body["time_end"] = rec.get("time_end_raw") if raw else rec.get("time_end")
    return record_hash(body)

_BACKFILL_PROPS = frozenset({
    "time_start_raw", "time_end_raw", "timeline_id", "s_state", "e_state", "s_lo", "s_hi",
    "e_lo", "e_hi", "precision", "timezone", "normalizer_version", "migration_version",
    "quarantine_reason", "requires_reextraction", "reextraction_reason", "axis", "time_unit",
    "extent", "anchor", "date_text", "source_sentence", "evidence_offsets",
    "confirmed_active_at", "confirmed_active_hi", "derived", "support_ids", "network_version", "media_start_ms",
    "media_end_ms", "extractor_version", "links", "ref_terms",
})

def edge_record(row: dict[str, Any], keys: dict[str, str]) -> dict[str, Any]:
    """An edge as content: its own properties plus each end as (type, key value) -- the ends'
    @rids are storage identifiers a restore may reassign. Reads the _ot/_it/_o_<f>/_i_<f>
    columns the edge query selects."""
    def end(side: str) -> list[Any]:
        t = row.get(f"_{side}t")
        return [t, row.get(f"_{side}_{keys[t]}") if t in keys else None]
    props = {k: v for k, v in row.items() if not k.startswith(("@", "_o", "_i"))}
    return {**props, "_out": end("o"), "_in": end("i")}

def persistent_keys(keyspace: dict[str, Any], db: str) -> int:
    """Keys without a TTL in one db, from INFO keyspace ({"db0": {"keys": n, "expires": m}})."""
    info = keyspace.get(db) or {}
    return int(info.get("keys", 0)) - int(info.get("expires", 0))

def digests_match(baseline: dict[str, str], restored: dict[str, str]) -> tuple[bool, list[str]]:
    """Per-type digests equal on both sides. Returns (ok, differing_types)."""
    differing = sorted(set(baseline) | set(restored))
    bad = [t for t in differing if baseline.get(t) != restored.get(t)]
    return (not bad), bad

def counts_match(baseline: dict[str, int], restored: dict[str, int]) -> tuple[bool, list[str]]:
    """Per-table counts equal (a restored legal-record table must hold what the backup held)."""
    bad = [t for t in sorted(set(baseline) | set(restored)) if baseline.get(t) != restored.get(t)]
    return (not bad), bad

def realm_matches(baseline_uuid: str | None, restored_uuid: str | None) -> bool:
    """The restored realm is the SAME realm (its UUID), not a fresh one Keycloak bootstrapped."""
    return bool(baseline_uuid) and baseline_uuid == restored_uuid
