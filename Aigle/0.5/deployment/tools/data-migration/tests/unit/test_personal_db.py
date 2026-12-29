"""The per-record rules of the ArcadeDB migration; the whole flow runs in tests/integration."""
import ast
import io
from pathlib import Path

from app.checksum import digest, record_hash
from app.logs import Log
from app.personal_db import (
    BACKFILL_PROPS,
    EDGES,
    KEYS,
    TypeStats,
    UserMigration,
    UserResult,
    _hash,
    compare,
    edge_id,
    id_hash,
    sample_access,
)


def _m() -> UserMigration:
    m = UserMigration(None, None, "src-user", "dst-user", log=Log("r", stream=io.StringIO()), run_id="r", dry_run=True)
    m.expired = {"vB"}
    return m


def test_every_module_25_type_is_classified():
    assert len(KEYS) == 14 and len(EDGES) == 12 and not set(KEYS) & set(EDGES)


def test_records_of_an_expired_source_are_left_out():
    m = _m()
    assert m._exclusion("Chunk", {"version_id": "vB"}, {}) == "expired"
    assert m._exclusion("TemporalFact", {"source_version_id": "vB"}, {}) == "expired"
    assert m._exclusion("Chunk", {"version_id": "vA"}, {}) is None
    assert m._exclusion("Identity", {"identity_id": "i"}, {}) is None          # people are not per source


def test_an_entity_goes_only_when_every_source_mentioning_it_expired():
    m = _m()
    assert m._exclusion("Entity", {"entity_id": "e"}, {"e": {"vB"}}) == "expired"
    assert m._exclusion("Entity", {"entity_id": "e"}, {"e": {"vA", "vB"}}) is None
    assert m._exclusion("Entity", {"entity_id": "e"}, {"e": set()}) is None


def test_a_foreign_branch_id_is_left_out_and_takes_its_segments_with_it():
    m = _m()
    assert m._exclusion("TemporalJob", {"branch_id": "someone-else", "source_version_id": "vA"}, {}) == "foreign_owner"
    m.excluded_jobs["j3"] = "foreign_owner"
    assert m._exclusion("TemporalJobSegment", {"job_key": "j3"}, {}) == "foreign_owner"
    assert m._exclusion("TemporalJobSegment", {"job_key": "j1"}, {}) is None


def test_branch_id_is_rewritten_and_system_fields_dropped():
    m = _m()
    rec = m._transform("TemporalJob", {"@rid": "#1:0", "@type": "TemporalJob", "job_key": "j", "branch_id": "src-user"})
    assert rec == {"job_key": "j", "branch_id": "dst-user"}
    assert m._transform("Chunk", {"@rid": "#2:0", "chunk_id": "c", "branch_id": "x"}) == {"chunk_id": "c", "branch_id": "x"}


def test_edge_ids_cover_type_endpoints_and_properties():
    a = edge_id("RELATION", ("Entity", "e1"), ("Entity", "e3"), {"relation": "knows"})
    assert a == edge_id("RELATION", ("Entity", "e1"), ("Entity", "e3"), {"relation": "knows"})
    assert a != edge_id("RELATION", ("Entity", "e1"), ("Entity", "e3"), {"relation": "works_with"})
    assert a != edge_id("RELATION", ("Entity", "e3"), ("Entity", "e1"), {"relation": "knows"})
    assert a != edge_id("MENTIONS", ("Entity", "e1"), ("Entity", "e3"), {"relation": "knows"})


def test_record_hashes_ignore_key_order_but_not_values():
    assert record_hash({"a": 1, "b": [1, 2]}) == record_hash({"b": [1, 2], "a": 1})
    assert record_hash({"a": 1}) != record_hash({"a": 1.5})
    assert digest(["b", "a"]) == digest(["a", "b"])


def test_compare_reports_missing_and_unexpected_records():
    plan = UserResult("s", "t", "user_s", "user_t")
    h1, h2, h3 = record_hash({"k": 1}), record_hash({"k": 2}), record_hash({"k": 3})
    plan.types["Chunk"] = TypeStats(hashes=[h1, h2])
    out = compare(plan, {"Chunk": {h1: "c1", h3: "c3"}, "Entity": {}})
    assert not out["match"]
    assert out["types"]["Chunk"]["missing_in_target"] == 1
    assert out["types"]["Chunk"]["unexpected_examples"] == ["c3"]
    assert "Entity" not in out["types"]
    assert compare(plan, {"Chunk": {h1: "c1", h2: "c2"}})["match"]


class _ClaimedTarget:
    """A target another run claimed between our check and our insert."""
    async def command(self, db, sql, params=None):
        from app.arcade import ArcadeError
        raise ArcadeError("ArcadeDB command -> HTTP 503 DuplicatedKeyException")

    async def types(self, db):
        return {"MigrationLedger": "document"}

    async def query(self, db, sql, params=None):
        return [{"ledger_key": "claim", "run_id": "other-run"}]


class _OwnClaimReplyLost(_ClaimedTarget):
    async def query(self, db, sql, params=None):
        return [{"ledger_key": "claim", "run_id": "r"}]


async def test_a_claim_whose_reply_was_lost_is_kept():
    m = UserMigration(None, _OwnClaimReplyLost(), "src-user", "dst-user", log=Log("r", stream=io.StringIO()),
                      run_id="r", dry_run=False)
    await m._take_claim()                                   # no error: the claim is this run's


async def test_a_second_run_cannot_claim_a_target_another_run_took():
    import pytest
    from app.personal_db import StopUser
    m = UserMigration(None, _ClaimedTarget(), "src-user", "dst-user", log=Log("r", stream=io.StringIO()),
                      run_id="r", dry_run=False)
    with pytest.raises(StopUser, match="another run"):
        await m._take_claim()


class _CountingTarget:
    """An empty target database that records the calls made to it."""
    def __init__(self):
        self.calls: list[str] = []

    async def database_exists(self, _db):
        return True

    async def types(self, _db):
        self.calls.append("types")
        return {}

    async def query(self, _db, _sql, *_a):
        return []

    async def command(self, _db, sql, *_a):
        self.calls.append("insert" if sql.startswith("INSERT") else "ddl")
        return []


async def test_the_target_schema_is_read_once_before_the_ddl_and_once_after():
    dst = _CountingTarget()
    m = UserMigration(None, dst, "src-user", "dst-user", log=Log("r", stream=io.StringIO()), run_id="r", dry_run=False)
    await m._prepare_target({"Chunk": "vertex"})
    first_ddl = dst.calls.index("ddl")
    assert dst.calls[:first_ddl] == ["types"]
    assert dst.calls[first_ddl:].count("types") == 1 and dst.calls[-1] == "insert"


# ── TMP-3 backfill on v0.5 ─────────────────────────────────────────────────────

def test_backfill_props_are_module_25s():
    """The properties temporal_backfill rewrites, read from Module 25 itself (not imported)."""
    src = Path(__file__).resolve().parents[4] / "modules/25-personal-db-service/app/services/temporal_backfill.py"
    node = next(n for n in ast.parse(src.read_text(encoding="utf-8")).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "_DATE_PROPS")
    assert set(BACKFILL_PROPS) == set(ast.literal_eval(node.value))


def test_a_backfilled_fact_still_equals_its_v04_source():
    legacy = {"fact_id": "f1", "entity_id": "e1", "status": "active", "time_start": "2011", "time_end": "null"}
    backfilled = {"fact_id": "f1", "entity_id": "e1", "status": "active",
                  "time_start": "2011-01-01T00:00:00+00:00", "time_end": None,
                  "time_start_raw": "2011", "time_end_raw": "null", "s_state": "range",
                  "s_lo": 1293840000000, "s_hi": 1325375999999, "precision": "year",
                  "migration_version": "tmp3-v1", "normalizer_version": "tmp3-v1"}
    assert _hash("TemporalFact", legacy) == _hash("TemporalFact", backfilled)


def test_a_fact_that_differs_outside_its_dates_is_still_a_change():
    a = {"fact_id": "f1", "status": "active", "time_start": "2011"}
    assert _hash("TemporalFact", a) != _hash("TemporalFact", {**a, "status": "retracted"})
    assert _hash("TemporalFact", a) != _hash("TemporalFact", {**a, "time_start": "2012"})
    # a backfilled fact whose original dates differ is a change too
    assert _hash("TemporalFact", a) != _hash("TemporalFact", {"fact_id": "f1", "status": "active",
                                                               "time_start_raw": "2012", "migration_version": "v"})


def test_other_types_are_compared_as_they_are():
    rec = {"chunk_id": "c1", "time_start": "x", "time_start_raw": "y"}
    assert _hash("Chunk", rec) == record_hash(rec)



# ── tenant-isolation spot check ─────────────────────────────────────────────────

class _Tenants:
    """Target databases holding Entity rows; mine is user_a."""

    def __init__(self, other_entity):
        self.dbs = {"user_a": [{"entity_id": "藍天", "name": "藍天", "mention_count": 3}],
                    "user_b": [other_entity]}

    async def query(self, db, sql, params=None):
        if "MigrationLedger" in sql:
            return [{"source_user_hash": id_hash("src-a")}]
        rows = self.dbs[db]
        if params and "k" in params:
            return [dict(r) for r in rows if r["entity_id"] == params["k"]]
        return [{"entity_id": r["entity_id"]} for r in rows]

    async def types(self, db):
        return {"Entity": "vertex"}


def _plan():
    p = UserResult("src-a", "dst-a", "user_src_a", "user_a")
    p.types["Entity"] = TypeStats(migrated=1)
    return p


async def test_the_same_natural_key_in_another_tenant_is_not_a_leak():
    """Two users who both mention 藍天 each have an Entity keyed 藍天 -- found on the v0.4 copy."""
    other = {"entity_id": "藍天", "name": "藍天", "mention_count": 9}
    r = await sample_access(_Tenants(other), _plan(), ["user_b"])
    assert (r["checks"], r["failures"]) == (1, [])


async def test_an_identical_record_in_another_tenant_is_a_leak():
    copy = {"entity_id": "藍天", "name": "藍天", "mention_count": 3}
    r = await sample_access(_Tenants(copy), _plan(), ["user_b"])
    assert r["failures"] == ["Entity 藍天 is also in user_b"]
