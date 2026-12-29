import re
from pathlib import Path

from app.reverse_personal_db import (
    BACKFILL_PROPS,
    _digest,
    _strip,
    reverse_record,
    reverse_temporal_fact,
)


def test_strip_removes_at_fields():
    assert _strip({"@rid": "#1:0", "@type": "d", "a": 1}) == {"a": 1}


def test_digest_is_stable_and_ignores_key_order():
    assert _digest({"b": 2, "a": 1}) == _digest({"a": 1, "b": 2})
    assert _digest({"a": 1}) != _digest({"a": 2})


def test_reverse_temporal_fact_restores_raw_strings_and_drops_v05_props():
    rec = {"fact_id": "f1", "time_start": "2024-01-01T00:00:00", "time_start_raw": "jan 1st",
           "time_end": "2024-01-02T00:00:00", "time_end_raw": "jan 2nd", "migration_version": "v5",
           "s_state": "x", "precision": "day", "timeline_id": "t1",
           "extent": "e", "confirmed_active_at": 123, "entity_id": "v04-era", "other": "keep",
           "ref_terms": ["jan", "1st"]}
    out = reverse_temporal_fact(rec)
    assert out["time_start"] == "jan 1st" and out["time_end"] == "jan 2nd"
    # v0.4 base and v0.4-era props survive
    assert out["fact_id"] == "f1" and out["other"] == "keep" and out["entity_id"] == "v04-era"
    # every v0.5-era prop -- TMP-3/4, the TMP-8 evidence fields, P16's ref_terms -- is dropped
    for gone in ("s_state", "precision", "timeline_id", "time_start_raw", "time_end_raw",
                 "extent", "confirmed_active_at", "ref_terms"):
        assert gone not in out


def test_reverse_record_strips_and_reverses_temporal_fact():
    rec = {"@rid": "#1:0", "fact_id": "f1", "time_start": "x", "time_start_raw": "raw",
           "migration_version": "v5"}
    out = reverse_record("TemporalFact", rec)
    assert "@rid" not in out and out["time_start"] == "raw"


def test_reverse_temporal_fact_keeps_the_dates_of_a_fact_the_backfill_never_reached():
    rec = {"fact_id": "f2", "time_start": "2024-03-01T00:00:00", "time_end": "2024-03-02T00:00:00",
           "entity_id": "v04-era"}
    out = reverse_temporal_fact(rec)
    assert out["time_start"] == "2024-03-01T00:00:00" and out["time_end"] == "2024-03-02T00:00:00"


def test_reverse_record_only_strips_other_types():
    assert reverse_record("Chunk", {"@rid": "#1:0", "chunk_id": "c1"}) == {"chunk_id": "c1"}

# _copy_edges -- an edge v0.4 already links is left as it is, so a re-run duplicates nothing.

class _FakeSrc:
    def __init__(self, rows):
        self.rows = rows

    async def query(self, db, sql, params=None):
        return self.rows


class _FakeDst:
    def __init__(self):
        self.batches = []

    async def script(self, db, statements, params):
        self.batches.append((statements, params))


def _edge_rows():
    return [{"@rid": "#1:0", "@out": "#1:1", "@in": "#1:2", "modality": "text"},
            {"@rid": "#1:3", "@out": "#1:4", "@in": "#1:5", "modality": "audio"}]


def test_copy_edges_skips_an_edge_v04_already_links():
    import asyncio

    from app.reverse_personal_db import ReverseUser
    src, dst = _FakeSrc(_edge_rows()), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=False)
    m.rid_keys = {"#1:1": ("Source", "s1"), "#1:2": ("Chunk", "c1"),
                  "#1:4": ("Source", "s2"), "#1:5": ("Chunk", "c2")}
    from app.reverse_personal_db import _digest
    existing = {"Source|s1|Chunk|c1": _digest(_edge_rows()[0])}   # the first edge is already in v0.4
    asyncio.run(m._copy_edges("HAS_CHUNK", existing))
    created = {v for _st, pr in dst.batches for k, v in pr.items() if k.startswith("o")}
    assert created == {"s2"}                    # only the missing edge is created
    assert m.result.types["HAS_CHUNK"].unchanged == 1


def test_an_existing_edge_whose_properties_v05_changed_is_rewritten():
    # regression: CO_OCCURS_WITH.weight grown on v0.5 was skipped as unchanged by edge_id alone
    import asyncio

    from app.reverse_personal_db import ReverseUser
    src, dst = _FakeSrc(_edge_rows()[:1]), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=False)
    m.rid_keys = {"#1:1": ("Source", "s1"), "#1:2": ("Chunk", "c1")}
    m._edge_rids[("HAS_CHUNK", "Source|s1|Chunk|c1")] = "#9:7"
    asyncio.run(m._copy_edges("HAS_CHUNK", {"Source|s1|Chunk|c1": "stale"}))
    assert dst.batches[0][0] == ["UPDATE #9:7 MERGE :p0"]
    assert dst.batches[0][1]["p0"] == {"modality": "text"}


def test_copy_edges_creates_everything_on_a_first_run():
    import asyncio

    from app.reverse_personal_db import ReverseUser
    src, dst = _FakeSrc(_edge_rows()), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=False)
    m.rid_keys = {"#1:1": ("Source", "s1"), "#1:2": ("Chunk", "c1"),
                  "#1:4": ("Source", "s2"), "#1:5": ("Chunk", "c2")}
    asyncio.run(m._copy_edges("HAS_CHUNK", {}))
    assert len(dst.batches) == 1 and len(dst.batches[0][0]) == 2
    assert {x.rsplit("#", 1)[0] for x in m.result.plan_edges["HAS_CHUNK"]} == {"Source|s1|Chunk|c1",
                                                                              "Source|s2|Chunk|c2"}


class _PrepDst:
    def __init__(self, exists):
        self.exists, self.commands = exists, []

    async def database_exists(self, db):
        return self.exists

    async def types(self, db):
        return []

    async def command(self, db, stmt):
        self.commands.append(stmt)


_SRC_TYPES = {"Source": "vertex", "Chunk": "vertex", "Mystery": "vertex",
              "HAS_CHUNK": "edge", "TemporalJob": "document", "Weird": "banana"}


def test_prepare_target_adds_the_boundary_types_an_existing_database_lacks():
    # regression: the DDL guard tested the type NAME against a tuple of KINDS, so it was
    # always true -- a database got zero types and every write failed
    import asyncio

    from app.reverse_personal_db import ReverseUser
    dst = _PrepDst(True)
    m = ReverseUser(_FakeSrc([]), dst, "u1", "u1", dry_run=False)
    asyncio.run(m._prepare_target(_SRC_TYPES))
    joined = "\n".join(dst.commands)
    assert "CREATE VERTEX TYPE `Source` IF NOT EXISTS" in joined
    assert "CREATE VERTEX TYPE `Chunk` IF NOT EXISTS" in joined
    assert "CREATE EDGE TYPE `HAS_CHUNK` IF NOT EXISTS" in joined
    assert "`TemporalJob`" not in joined     # v0.5-only: orphaned, never created in v0.4
    assert "`Mystery`" not in joined          # the v0.4 boundary does not know it: skipped
    assert "`Weird`" not in joined            # unknown kind: skipped, not guessed at
    assert any("version_id" in c and "UNIQUE" in c for c in dst.commands)


def test_a_missing_database_is_provisioned_by_v04_module_25_not_raw_ddl(monkeypatch):
    # regression: raw DDL left out the embedding types and the FULL_TEXT / vector indexes
    import asyncio

    import httpx
    import pytest
    from app.reverse_personal_db import ReverseUser
    calls = []

    class _Client:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None):
            calls.append((url, headers))
            dst.exists = provisions_here
            return httpx.Response(200)

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    provisions_here = True
    dst = _PrepDst(False)
    m = ReverseUser(_FakeSrc([]), dst, "u5", "u4", dry_run=False, provision_url="http://m25:8025")
    asyncio.run(m._prepare_target({}))
    assert calls == [("http://m25:8025/internal/db/init", {"X-User-ID": "u4"})]
    # a Module 25 that wrote to another ArcadeDB (e.g. v0.5's) is caught at once
    provisions_here = False
    dst = _PrepDst(False)
    with pytest.raises(RuntimeError, match="another ArcadeDB"):
        asyncio.run(ReverseUser(_FakeSrc([]), dst, "u5", "u4", dry_run=False,
                                provision_url="http://m25:8025")._prepare_target({}))
    with pytest.raises(RuntimeError, match="DST_PERSONAL_DB_URL"):
        asyncio.run(ReverseUser(_FakeSrc([]), _PrepDst(False), "u5", "u4", dry_run=False)._prepare_target({}))
    # regression: an existing v0.4 database was still sent to Module 25's init -- a misdirected
    # DST_PERSONAL_DB_URL then created a v0.4-named database in v0.5 for every user, unnoticed
    calls.clear()
    asyncio.run(ReverseUser(_FakeSrc([]), _PrepDst(True), "u5", "u4", dry_run=False,
                            provision_url="http://m25:8025")._prepare_target({}))
    assert calls == []


def test_a_dry_run_counts_the_edges_it_would_create():
    # the dry-run plan stays symmetric with the record counts, or the report
    # understates the rollback (edges absent entirely)
    import asyncio

    from app.reverse_personal_db import ReverseUser
    src, dst = _FakeSrc(_edge_rows()), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=True)
    m.rid_keys = {"#1:1": ("Source", "s1"), "#1:2": ("Chunk", "c1"),
                  "#1:4": ("Source", "s2"), "#1:5": ("Chunk", "c2")}
    asyncio.run(m._copy_edges("HAS_CHUNK", {}))
    assert m.result.types["HAS_CHUNK"].source == 2
    assert m.result.types["HAS_CHUNK"].reversed == 2    # planned, not written
    assert dst.batches == []                             # nothing touched the target


_V04_TEMPORAL_FACT = {"fact_id", "entity", "relation", "value", "status", "entity_id",
                      "confidence", "source_version_id", "time_start", "time_end", "created_at"}


def test_backfill_props_cover_every_v05_temporal_fact_prop():
    services = Path(__file__).resolve().parents[5] / "deployment/modules/25-personal-db-service/app/services"
    declared = {m for f in services.glob("*.py")
                for m in re.findall(r"PROPERTY TemporalFact\.(\w+)", f.read_text())}
    assert declared, "no TemporalFact properties found -- schema moved?"
    assert sorted(declared - _V04_TEMPORAL_FACT - set(BACKFILL_PROPS)) == []


def test_parallel_relation_edges_between_one_pair_both_reverse():
    # regression: edges were keyed on endpoints only, so a second RELATION between the same
    # two entities was counted unchanged and never written -- and the check still passed
    import asyncio

    from app.reverse_personal_db import ReverseUser
    rows = [{"@rid": "#2:0", "@out": "#1:1", "@in": "#1:2", "relation": "works_at", "source_version_id": "v1"},
            {"@rid": "#2:1", "@out": "#1:1", "@in": "#1:2", "relation": "founded", "source_version_id": "v1"}]
    src, dst = _FakeSrc(rows), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=False)
    m.rid_keys = {"#1:1": ("Entity", "a"), "#1:2": ("Entity", "b")}
    asyncio.run(m._copy_edges("RELATION", {}))
    assert len(dst.batches[0][0]) == 2
    assert len(m.result.plan_edges["RELATION"]) == 2
    assert m.result.types["RELATION"].unchanged == 0


def test_a_weight_change_does_not_split_a_co_occurrence_edge():
    # CO_OCCURS_WITH is one per pair; its weight moves, so it is not part of the identity
    from app.reverse_personal_db import edge_id
    a, b = ("Entity", "a"), ("Entity", "b")
    assert edge_id("CO_OCCURS_WITH", a, b, {"weight": 1}) == edge_id("CO_OCCURS_WITH", a, b, {"weight": 5})
    assert edge_id("RELATION", a, b, {"relation": "x"}) != edge_id("RELATION", a, b, {"relation": "y"})


def test_prepare_target_adds_only_the_types_an_existing_v04_database_lacks():
    # regression: an existing database returned early, so a v0.4 db made before the face
    # layer got no FaceGroup type and every write into it failed the whole user
    import asyncio

    from app.reverse_personal_db import ReverseUser

    class _Dst:
        def __init__(self):
            self.created: list[str] = []
            self.commands: list[str] = []

        async def database_exists(self, db):
            return True

        async def types(self, db):
            return {"Source": "vertex", "Chunk": "vertex", "HAS_CHUNK": "edge"}

        async def create_database(self, db):
            self.created.append(db)

        async def command(self, db, stmt):
            self.commands.append(stmt)

    dst = _Dst()
    m = ReverseUser(_FakeSrc([]), dst, "u1", "u1", dry_run=False)
    asyncio.run(m._prepare_target({"Source": "vertex", "FaceGroup": "vertex", "HAS_CHUNK": "edge",
                                   "TRACE_IN_GROUP": "edge"}))
    joined = "\n".join(dst.commands)
    assert dst.created == []
    assert "CREATE VERTEX TYPE `FaceGroup` IF NOT EXISTS" in joined
    assert "CREATE EDGE TYPE `TRACE_IN_GROUP` IF NOT EXISTS" in joined
    assert "`Source`" not in joined and "`HAS_CHUNK`" not in joined   # existing types untouched


def test_prepare_target_writes_nothing_on_a_dry_run_but_fails_as_the_real_run_would():
    # regression: a dry run passed where the real run fails every user (no database, no provisioner)
    import asyncio

    import pytest
    from app.reverse_personal_db import ReverseUser

    class _Dst:
        async def database_exists(self, db):           # read-only: the dry run may look
            return False

        def __getattr__(self, name):
            raise AssertionError(f"a dry run must not call {name} on the target")

    m = ReverseUser(_FakeSrc([]), _Dst(), "u1", "u1", dry_run=True)
    with pytest.raises(RuntimeError, match="DST_PERSONAL_DB_URL is not set"):
        asyncio.run(m._prepare_target({"FaceGroup": "vertex"}))
    m = ReverseUser(_FakeSrc([]), _Dst(), "u1", "u1", dry_run=True, provision_url="http://m25")
    asyncio.run(m._prepare_target({"FaceGroup": "vertex"}))


def test_a_moderated_sources_facts_faces_and_entities_go_with_it():
    # regression: only the Chunk / Source were orphaned; v0.4 still served what was extracted from them
    from app.reverse_personal_db import CONTENT_GONE, ReverseUser
    m = ReverseUser(_FakeSrc([]), None, "u1", "u1", dry_run=True)
    m._moderated = {"v7"}
    m._entity_versions = {"e-only": {"v7"}, "e-shared": {"v7", "v1"}}
    assert m._orphan_reason("TemporalFact", {"source_version_id": "v7"}) == "moderation_source"
    assert m._orphan_reason("FaceTrace", {"version_id": "v7"}) == "moderation_source"
    assert m._orphan_reason("Entity", {"entity_id": "e-only"}) == "moderation_source"
    assert m._orphan_reason("Entity", {"entity_id": "e-shared"}) is None
    assert m._orphan_reason("Source", {"version_id": "v7", "review_status": "removed"}) == "moderation_removed"
    assert "moderation_source" in CONTENT_GONE


def test_a_reversed_record_keeps_its_status():
    from app.reverse_personal_db import reverse_record
    assert reverse_record("Chunk", {"chunk_id": "c", "status": "active", "review_status": "approved"})["status"] == "active"


def test_derived_temporal_facts_are_orphaned_not_reversed_dateless():
    # regression: tf-der-* facts have migration_version but no *_raw, so they went to v0.4 with no dates
    from app.reverse_personal_db import derived
    assert derived("TemporalFact", {"fact_id": "tf-der-1", "derived": True, "migration_version": 1})
    assert not derived("TemporalFact", {"fact_id": "f1", "migration_version": 1})
    assert not derived("Chunk", {"derived": True})


def test_an_edge_property_v05_unset_is_removed_on_v04():
    # regression: MERGE kept it, the digest never matched and the check failed every run
    import asyncio

    from app.reverse_personal_db import ReverseUser
    src, dst = _FakeSrc(_edge_rows()[:1]), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=False)
    m.rid_keys = {"#1:1": ("Source", "s1"), "#1:2": ("Chunk", "c1")}
    m._edge_rids[("HAS_CHUNK", "Source|s1|Chunk|c1")] = "#9:7"
    m._edge_props[("HAS_CHUNK", "Source|s1|Chunk|c1")] = {"modality", "weight"}
    asyncio.run(m._copy_edges("HAS_CHUNK", {"Source|s1|Chunk|c1": "stale"}))
    assert dst.batches[0][0] == ["UPDATE #9:7 MERGE :p0", "UPDATE #9:7 REMOVE `weight`"]


def test_a_person_deleted_on_v05_and_its_seeds_are_orphaned():
    # regression: v0.5 soft-deletes (identity_status 'deleted'); v0.4 listed it and matched its seeds
    from app.reverse_personal_db import ReverseUser
    m = ReverseUser(_FakeSrc([]), None, "u1", "u1", dry_run=True)
    m.deleted_identities = {"i1"}
    assert m._orphan_reason("Identity", {"identity_status": "deleted"}) == "deleted_identity"
    assert m._orphan_reason("Face", {"kind": "seed", "identity_id": "i1"}) == "deleted_identity_seed"
    assert m._orphan_reason("Face", {"kind": "seed", "identity_id": "i2"}) is None


def test_expired_and_moderator_removed_records_are_orphaned():
    # regressions: expired-on-v0.5 content stayed searchable on v0.4 forever; a removed chunk
    # archived on v0.4 was reactivated by its status sync
    from app.reverse_personal_db import ReverseUser
    m = ReverseUser(_FakeSrc([]), None, "u1", "u1", dry_run=True)
    m._expired = {"v9"}
    assert m._orphan_reason("Chunk", {"version_id": "v9"}) == "expired"
    assert m._orphan_reason("TemporalFact", {"source_version_id": "v9"}) == "expired"
    assert m._orphan_reason("Chunk", {"version_id": "v1", "review_status": "removed"}) == "moderation_removed"
    # flagged too: an `archived` copy is reactivated by v0.4's status sync (indexer, by version_id)
    assert m._orphan_reason("Source", {"version_id": "v1", "review_status": "flagged"}) == "moderation_flagged"
    assert m._orphan_reason("Chunk", {"version_id": "v1", "review_status": "approved"}) is None


def test_moderated_and_expired_content_v04_still_holds_is_listed(monkeypatch):
    # regression: only deleted persons were listed; v0.4 kept serving removed / expired content
    import asyncio
    from types import SimpleNamespace

    from app import legs, reverse_personal_db, rules
    from app import subjects as subjects_mod
    from app.mapping import Mapping
    from app.subjects import Subjects

    class _User:
        def __init__(self, src, dst, v05, v04, **kw):
            self.deleted_identities = set()
            self.content_gone = {"Chunk": {"c-removed", "c-not-on-v04"}, "Source": {"s-expired"}}
            self.edges_gone_held = ["RELATION\tEntity|a|Entity|b"]

        async def run(self):
            return reverse_personal_db.UserResult("u5", "u4", "a", "b", status="done")

        async def target_state(self):
            return {"Chunk": {"c-removed": "d", "c-ok": "d"}, "Source": {"s-expired": "d"}}, {}

    class _Arcade:
        def __init__(self, *a):
            pass

        async def close(self):
            pass

    async def no_deletions(pg):
        return set()
    monkeypatch.setattr(subjects_mod, "personal_db_deletions", no_deletions)
    monkeypatch.setattr(legs, "Arcade", _Arcade)
    monkeypatch.setattr(reverse_personal_db, "ReverseUser", _User)
    monkeypatch.setattr(rules, "decide", lambda *a: SimpleNamespace(action="reverse", target="u4", reason=None))
    settings = SimpleNamespace(src_pg=None, src_arcade="s", dst_arcade="d", dst_personal_db_url=None,
                               http_timeout=1.0)
    args = SimpleNamespace(dry_run=False, allow_restricted=False)
    out, _check = asyncio.run(legs.arcade(args, settings, Mapping({"u4": "u5"}, "x"), Subjects()))
    assert out["_content_gone"] == ["u4\tChunk\tc-removed", "u4\tSource\ts-expired",
                                    "u4\tRELATION\tEntity|a|Entity|b"]


def test_a_moderated_sources_edges_are_orphaned_and_a_held_copy_listed():
    # regression: RELATION edges extracted from removed content still went to v0.4
    import asyncio

    from app.reverse_personal_db import ReverseUser
    rows = [{"@rid": "#1:0", "@out": "#1:1", "@in": "#1:2", "source_version_id": "v7"},
            {"@rid": "#1:3", "@out": "#1:1", "@in": "#1:2", "source_version_id": "v1"}]
    src, dst = _FakeSrc(rows), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=False)
    m._moderated = {"v7"}
    m.rid_keys = {"#1:1": ("Entity", "a"), "#1:2": ("Entity", "b")}
    from app.reverse_personal_db import edge_id
    held = edge_id("RELATION", ("Entity", "a"), ("Entity", "b"), rows[0])
    asyncio.run(m._copy_edges("RELATION", {held: "old"}))
    assert m.result.types["RELATION"].orphaned["moderation_source"] == 1
    assert m.edges_gone_held == [f"RELATION\t{held}"]


def test_an_entity_only_expired_sources_mention_is_orphaned():
    from app.reverse_personal_db import ReverseUser
    m = ReverseUser(_FakeSrc([]), None, "u1", "u1", dry_run=True)
    m._expired = {"v9"}
    m._entity_versions = {"e1": {"v9"}, "e2": {"v9", "v1"}}
    assert m._orphan_reason("Entity", {"entity_id": "e1"}) == "expired"
    assert m._orphan_reason("Entity", {"entity_id": "e2"}) is None


def test_an_edge_of_an_expired_source_is_orphaned():
    import asyncio

    from app.reverse_personal_db import ReverseUser
    rows = [dict(_edge_rows()[0], source_version_id="v9")]
    m = ReverseUser(_FakeSrc(rows), _FakeDst(), "u1", "u1", dry_run=False)
    m.rid_keys = {"#1:1": ("Source", "s1"), "#1:2": ("Chunk", "c1")}
    m._expired = {"v9"}
    asyncio.run(m._copy_edges("HAS_CHUNK", {}))
    assert m.result.types["HAS_CHUNK"].orphaned["expired"] == 1 and not m.result.plan_edges


def test_a_pending_expiry_with_no_date_is_not_expired():
    # regression: (expires_at or 0) <= now made every undated pending version expired
    from app.reverse_personal_db import expired_versions
    rows = [{"version_id": "undated", "state": "pending", "expires_at": None},
            {"version_id": "due", "state": "pending", "expires_at": 1000},
            {"version_id": "later", "state": "pending", "expires_at": 9000},
            {"version_id": "swept", "state": "expired", "expires_at": None}]
    assert expired_versions(rows, 5000) == {"due", "swept"}


def test_a_misdirected_provision_stops_the_leg_not_just_the_user(monkeypatch):
    # regression: run() caught it as one user's failure and the next user was provisioned there too
    import asyncio

    import httpx
    import pytest
    from app.reverse_personal_db import MisdirectedProvision, ReverseUser

    class _Client:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None):
            return httpx.Response(200)

    class _Src(_FakeSrc):
        async def database_exists(self, db):
            return True

        async def types(self, db):
            return {}

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    m = ReverseUser(_Src([]), _PrepDst(False), "u5", "u4", dry_run=False, provision_url="http://m25:8025")
    with pytest.raises(MisdirectedProvision):
        asyncio.run(m.run())


def test_parallel_v05_edges_with_one_identity_plan_one_v04_edge():
    # regression: both digests were planned, v0.4 held one, and the check failed on every run
    import asyncio

    from app.reverse_personal_db import ReverseUser
    rows = [{"@rid": "#1:0", "@out": "#1:1", "@in": "#1:2", "modality": "text"},
            {"@rid": "#1:3", "@out": "#1:1", "@in": "#1:2", "modality": "audio"}]
    src, dst = _FakeSrc(rows), _FakeDst()
    m = ReverseUser(src, dst, "u1", "u1", dry_run=False)
    m.rid_keys = {"#1:1": ("Chunk", "c1"), "#1:2": ("Entity", "e1")}
    asyncio.run(m._copy_edges("MENTIONS", {}))
    assert len(m.result.plan_edges["MENTIONS"]) == 1
    assert m.result.types["MENTIONS"].orphaned["parallel_edge"] == 1


def test_a_seed_photo_ref_to_the_v05_branch_follows_it_to_the_v04_branch():
    # regression: an identical re-upload's ref is the v0.5 sub's branch, which the 04 leg renames
    rec = {"@rid": "#1:0", "face_id": "f", "image_version_id": "v05sub"}
    assert reverse_record("Face", rec, ("v05sub", "v04sub"))["image_version_id"] == "v04sub"
    assert reverse_record("Identity", {"identity_id": "i", "image_version_id": "c0ffee"},
                          ("v05sub", "v04sub"))["image_version_id"] == "c0ffee"
