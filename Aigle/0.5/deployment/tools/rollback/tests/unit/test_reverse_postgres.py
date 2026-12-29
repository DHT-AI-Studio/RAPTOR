from app.mapping import Mapping
from app.reverse_postgres import (
    TABLES,
    ReverseTableSpec,
    TableReverse,
    _common_cols,
    _rewrite_database,
    _row_hash,
    _row_key,
)
from app.subjects import Subjects

M = Mapping({"a": "a5"}, "x")
S = Subjects(erased=frozenset({"c5"}), restricted=frozenset())


def test_row_hash_is_stable_and_ignores_key_order():
    assert _row_hash({"b": 2, "a": 1}) == _row_hash({"a": 1, "b": 2})
    assert _row_hash({"a": 1}) != _row_hash({"a": 2})


def test_row_key_keys_on_the_natural_key_for_copy_key_tables():
    spec = ReverseTableSpec("db", "t", "id", "user_id", copy_key=True)
    key, digest = _row_key(spec, {"id": "k1", "user_id": "a5", "data": "x"})
    assert key == '["k1"]'
    assert digest == _row_hash({"id": "k1", "user_id": "a5", "data": "x"})


def test_row_key_keys_on_the_content_hash_for_serial_key_tables():
    spec = ReverseTableSpec("db", "audit", "id", "branch", copy_key=False, actors=("username",))
    key, digest = _row_key(spec, {"id": 999, "branch": "b1", "username": "u1"})
    assert key == digest == _row_hash({"branch": "b1", "username": "u1"})


def _rev(spec, subjects=S):
    return TableReverse(spec, None, None, M, subjects, dry_run=True)


def test_reverse_row_maps_the_owner_back():
    spec = ReverseTableSpec("db", "t", "id", "user_id", copy_key=True)
    action, out = _rev(spec).reverse_row({"id": "k1", "user_id": "a5", "data": "x"})
    assert action == "keep" and out["user_id"] == "a" and out["data"] == "x"


def test_reverse_row_drops_an_erased_owner():
    spec = ReverseTableSpec("db", "t", "id", "user_id", copy_key=True)
    assert _rev(spec).reverse_row({"id": "k1", "user_id": "c5"}) == ("drop:erased", None)


def test_reverse_row_drops_a_restricted_owner():
    spec = ReverseTableSpec("db", "t", "id", "user_id", copy_key=True)
    s = Subjects(erased=frozenset(), restricted=frozenset({"a5"}))
    assert _rev(spec, s).reverse_row({"id": "k1", "user_id": "a5"}) == ("drop:restricted", None)


def test_reverse_row_drops_an_unmapped_owner():
    spec = ReverseTableSpec("db", "t", "id", "user_id", copy_key=True)
    assert _rev(spec).reverse_row({"id": "k1", "user_id": "ghost5"}) == ("drop:unmapped_owner", None)


def test_reverse_row_maps_actors_back_and_drops_the_serial_key():
    spec = ReverseTableSpec("db", "audit", "id", "branch", copy_key=False, actors=("username",))
    action, out = _rev(spec).reverse_row({"id": 1, "branch": "a5", "username": "a5"})
    assert action == "keep" and out["branch"] == "a" and out["username"] == "a" and "id" not in out


def test_reverse_row_applies_the_rewrite():
    spec = ReverseTableSpec("db", "t", "id", "user_id", copy_key=True, rewrite=_rewrite_database)
    action, out = _rev(spec).reverse_row({"id": "k1", "user_id": "a5", "database": "user_a5"})
    assert action == "keep" and out["database"] == "user_a"

# _common_cols -- a v0.5-only column is left in v0.5, never written into a v0.4 table that
# does not have it (the INSERT and the round-trip hash would both break on it).

def test_common_cols_keeps_src_order_and_drops_columns_v04_lacks():
    assert _common_cols(["id", "user_id", "v05_extra"], ["user_id", "id"]) == ["id", "user_id"]


def test_common_cols_of_identical_schemas_is_the_same_list():
    cols = ["id", "user_id", "data"]
    assert _common_cols(cols, cols) == cols


def test_common_cols_when_v04_lacks_everything_is_empty():
    assert _common_cols(["id"], ["other"]) == []


# ── the per-row decisions the forward tool made, mirrored ─────────────────────

def test_specs_carry_the_per_row_decisions_the_forward_tool_made():
    from app.replay_objects import asset_gone
    ch = next(t for t in TABLES if t.table == "commit_history")
    br = next(t for t in TABLES if t.table == "benchmark_runs")
    assert ch.row_filter is asset_gone
    assert br.parent == ("schema_id", "benchmark_schemas")


def test_asset_gone_filter_leaves_destroyed_and_expired_rows_out():
    from datetime import datetime, timezone
    ch = next(t for t in TABLES if t.table == "commit_history")
    rev = TableReverse(ch, None, None, M, S, dry_run=True)
    base = {"asset_path": "p", "version_id": "v", "branch": "a5"}
    assert rev.reverse_row({**base, "status": "destroyed"})[0] == "drop:destroyed"
    assert rev.reverse_row({**base, "destroy_date": datetime(2020, 1, 1, tzinfo=timezone.utc)})[0] == "drop:expired"
    assert rev.reverse_row({**base})[0] == "keep"


class _FakePgSrc:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    async def fetch(self, sql, *params):
        self.calls += 1
        return self.rows if self.calls == 1 else []


def test_parent_gating_leaves_a_run_out_when_its_schema_is_not_reversed():
    import asyncio
    spec = next(t for t in TABLES if t.table == "benchmark_runs")
    kept = {"benchmark.benchmark_schemas": {"s1"}}
    rev = TableReverse(spec, None, None, M, S, dry_run=True, kept=kept)
    rows = [{"id": "r1", "schema_id": "s1", "branch_id": "a5"},
            {"id": "r2", "schema_id": "sX", "branch_id": "a5"}]
    asyncio.run(rev._copy(_FakePgSrc(rows), None, ["id", "schema_id", "branch_id"]))
    assert rev.result.reversed == 1
    assert rev.result.excluded["parent_not_reversed"] == 1
    assert kept["benchmark.benchmark_schemas"] == {"s1"}      # the parent's own entry is untouched
    assert kept["benchmark.benchmark_runs"] == {"r1"}        # this run's kept keys are recorded


def test_pg_v05_only_covers_the_012_gdpr_table():
    from app.scope import PG_V05_ONLY
    assert ("privacy_compliance", "gdpr_authorized_agent_requests") in PG_V05_ONLY


def test_run_records_a_failure_rather_than_dying_on_an_unreachable_source():
    # regression: run()/_copy/_requery_target unpacked self.result alone -- a TypeError that
    # killed the whole 03 leg before a single row was read
    import asyncio
    rev = TableReverse(TABLES[0], None, None, M, S, dry_run=True)
    res = asyncio.run(rev.run())
    assert res.status == "failed" and res.reason


def test_identical_serial_key_rows_are_counted_not_collapsed():
    import asyncio

    from app.reverse_postgres import TABLES, TableReverse

    class _Src:
        def __init__(self, rows):
            self.rows = rows
            self.calls = 0

        async def fetch(self, sql, *params):
            self.calls += 1
            return self.rows if self.calls == 1 else []

    class _Dst:
        def __init__(self):
            self.inserts = 0

        async def execute(self, sql, *args):
            self.inserts += 1

        async def fetch(self, sql, *params):
            return []                 # v0.4 holds none of these rows yet

    spec = next(t for t in TABLES if t.table == "audit_log")
    rev = TableReverse(spec, None, None, M, S, dry_run=False)
    row = {"id": 1, "branch": "a5", "username": "u", "table_name": "t", "action": "x"}
    asyncio.run(rev._copy(_Src([row, {**row, "id": 2}]), _Dst(), list(row)))
    assert rev.result.reversed == 2
    bases = {k.split("#")[0] for k in rev.result.plan_pairs}
    assert len(bases) == 1 and len(rev.result.plan_pairs) == 2   # same content, two keys
    assert sorted(k.split("#")[1] for k in rev.result.plan_pairs) == ["1", "2"]


def test_the_target_requery_counts_identical_serial_rows_too():
    import asyncio

    from app.reverse_postgres import TABLES, TableReverse

    class _Dst:
        def __init__(self, rows):
            self.rows = rows
            self.calls = 0

        async def fetch(self, sql, *params):
            self.calls += 1
            return self.rows if self.calls == 1 else []

    spec = next(t for t in TABLES if t.table == "audit_log")
    rev = TableReverse(spec, None, None, M, S, dry_run=False)
    row = {"id": 1, "branch": "a5", "username": "u", "table_name": "t", "action": "x"}
    asyncio.run(rev._requery_target(_Dst([row, {**row, "id": 2}]), list(row)))
    assert len(rev.result.target_rows) == 2


def test_an_erased_owner_is_refused_even_when_v04_lacks_the_owner_column():
    # owner_id is a v0.5-only column: the SELECT must still read it, or every
    # erased/blocked/unmapped-owner refusal for the table is silently bypassed
    import asyncio

    from app.reverse_postgres import TABLES, TableReverse

    class _Src:
        def __init__(self, rows):
            self.rows = rows
            self.calls = 0

        async def fetch(self, sql, *params):
            if "benchmark_runs" in sql:
                return []
            self.calls += 1
            return self.rows if self.calls == 1 else []

    class _Dst:
        def __init__(self):
            self.sqls = []

        async def execute(self, sql, *args):
            self.sqls.append(sql)

    spec = next(t for t in TABLES if t.table == "benchmark_schemas")
    rev = TableReverse(spec, None, None, M, S, dry_run=False)
    rev.dst_cols = {"id", "name"}                        # v0.4's table has no owner_id
    rows = [{"id": "s1", "owner_id": "c5", "name": "x"},      # c5 is erased
            {"id": "s2", "owner_id": "a5", "name": "y"}]      # a5 reverses to a
    dst = _Dst()
    asyncio.run(rev._copy(_Src(rows), dst, ["id", "owner_id", "name"]))
    assert rev.result.reversed == 1
    assert rev.result.excluded["erased"] == 1
    assert len(dst.sqls) == 1 and "owner_id" not in dst.sqls[0]   # written without the column v0.4 lacks


def _erasure_spec():
    return next(s for s in TABLES if s.table == "gdpr_erasure_jobs")


def _job(**kw):
    return {"job_id": "j1", "user_id": "a5", "type": "erasure", "status": "completed",
            "store_statuses": {"arcadedb": "deleted"}, "requested_by": "a5", **kw}


def test_a_v05_erased_users_own_erasure_job_is_left_for_the_v04_rerun():
    # v0.4's POST /erasure returns already_erased for a completed job without deleting, so a
    # copied job would block the re-run that removes their pre-cutover v0.4 data
    erased = Subjects(erased=frozenset({"a5"}), restricted=frozenset())
    assert _rev(_erasure_spec(), erased).reverse_row(_job()) == ("drop:erasure_rerun_on_v04", None)


def test_none_of_an_erased_users_jobs_go_back_to_v04():
    # regression: a copied completed export is v0.4's newest job for the user, and its
    # POST /erasure then answers already_erased without erasing anything
    erased = Subjects(erased=frozenset({"a5"}), restricted=frozenset())
    assert _rev(_erasure_spec(), erased).reverse_row(_job())[0] == "drop:erasure_rerun_on_v04"


def test_export_and_unfinished_jobs_stay_in_v05():
    # regression: v0.4's POST /erasure reads the newest job of any type -- a copied export answered
    # already_erased, a copied in_progress job (its task gone with v0.5) blocked it for good
    rev = _rev(_erasure_spec(), S)
    assert rev.reverse_row(_job(type="export", download_urls=["https://x/sig"]))[0] == \
        "drop:request_record_stays_in_v05"
    assert rev.reverse_row(_job(status="in_progress"))[0] == "drop:unfinished_on_v05"


def test_another_users_erasure_job_is_kept_and_mapped_back():
    action, out = _rev(_erasure_spec()).reverse_row(_job())
    assert action == "keep" and out["user_id"] == "a" and out["requested_by"] == "a"


def test_a_pre_cutover_erasure_kept_under_the_v04_id_survives():
    # the forward move kept an erased subject's legal records under the original v0.4 id
    erased = Subjects(erased=frozenset({"old4"}), restricted=frozenset())
    action, out = _rev(_erasure_spec(), erased).reverse_row(_job(user_id="old4", requested_by="old4"))
    assert action == "keep" and out["user_id"] == "old4"


def test_an_erasure_record_with_no_v04_user_is_still_left_out():
    action, out = _rev(_erasure_spec()).reverse_row(_job(user_id="zz"))
    assert action == "drop:unmapped_owner" and out is None


def test_job_rows_with_v05_only_states_stay_in_v05():
    # v0.4 parses every row with its own enums; any of these would 500 its job API
    for row in (_job(status="deferred"), _job(status="pending_confirmation"), _job(status="expired"),
                _job(type="consent_withdrawal"), _job(store_statuses='{"x": "skipped"}')):
        assert _rev(_erasure_spec()).reverse_row(row) == ("drop:v05_only_job_state", None)


def test_audit_tables_are_legal_records_like_the_forward_tools():
    erased = Subjects(erased=frozenset({"a5"}), restricted=frozenset())
    spec = next(s for s in TABLES if s.table == "personal_db_audit")
    action, out = _rev(spec, erased).reverse_row({"id": "x", "user_id": "a5"})
    assert action == "keep" and out["user_id"] == "a"


def test_the_erased_filter_still_applies_to_ordinary_tables():
    spec = next(s for s in TABLES if s.table == "benchmark_schemas")
    erased = Subjects(erased=frozenset({"a5"}), restricted=frozenset())
    assert _rev(spec, erased).reverse_row({"id": 1, "owner_id": "a5"})[0] == "drop:erased"


def test_audit_log_rows_v04_already_holds_are_matched_not_reinserted():
    # regression: v0.5 holds the forward-migrated copies under new ids, so the first run against a
    # live v0.4 INSERTed every one of them again (2N+M rows) and the check still passed
    import asyncio

    from app.reverse_postgres import TABLES, TableReverse

    old = {"branch": "a", "username": "a", "table_name": "t", "action": "x"}     # as v0.4 holds it
    new = {**old, "action": "y"}                                                 # written on v0.5

    class _Src:
        def __init__(self):
            self.calls = 0

        async def fetch(self, sql, *params):
            self.calls += 1
            return [{"id": 7, **old, "branch": "a5", "username": "a5"},
                    {"id": 8, **new, "branch": "a5", "username": "a5"}] if self.calls == 1 else []

    class _Dst:
        def __init__(self):
            self.inserted = []

        async def execute(self, sql, *args):
            self.inserted.append(args)

        async def fetch(self, sql, *params):
            return [{"id": 1, **old}] if not params else []

    spec = next(t for t in TABLES if t.table == "audit_log")
    rev = TableReverse(spec, None, None, M, S, dry_run=False)
    dst = _Dst()
    asyncio.run(rev._copy(_Src(), dst, ["id", *old]))
    assert len(dst.inserted) == 1 and "y" in dst.inserted[0]
    assert rev.result.already_in_v04 == 1 and rev.result.reversed == 2
    assert len(rev.result.plan_pairs) == 2       # both are still checked against the requery


def test_an_asset_destroyed_on_v05_is_listed_for_retiring_on_v04():
    # regression: dropped from the 03 leg, so a live v0.4's pre-cutover copy stayed active
    spec = next(t for t in TABLES if t.table == "commit_history")
    rev = _rev(spec, S)
    row = {"asset_path": "x.mp4", "version_id": "v1", "branch": "a5", "status": "destroyed"}
    assert rev.reverse_row(row)[0] == "drop:destroyed"
    assert rev.result.retire == [("a", "x.mp4", "v1")]


def test_only_an_asset_v05_logged_as_destroyed_is_retired():
    # regressions: v0.5 DELETEs a destroyed asset's row; and a v0.4 row the forward move never
    # carried (held back, or already expired on v0.4) must not be inferred destroyed
    import asyncio
    spec = next(t for t in TABLES if t.table == "commit_history")
    rev = _rev(spec, S)

    class _Src:
        async def fetch(self, sql, branches):
            assert "Destroy" in sql and branches == ["a5"]
            return [{"asset_path": "gone.mp4", "version_id": "v2", "branch": "a5"}]

    class _Dst:
        async def fetch(self, sql, owners):
            assert owners == ["a"]
            return [{"asset_path": "never_carried.mp4", "version_id": "v1", "branch": "a"},
                    {"asset_path": "gone.mp4", "version_id": "v2", "branch": "a"}]

    asyncio.run(rev._retire_deleted_on_v05(_Src(), _Dst()))
    assert rev.result.retire == [("a", "gone.mp4", "v2")]


def test_an_awaiting_erasure_users_jobs_stay_in_v05():
    # regression: a copied completed export answered the later v0.4 POST /erasure with already_erased
    spec = next(t for t in TABLES if t.table == "gdpr_erasure_jobs")
    rev = _rev(spec, Subjects(awaiting={"a5": "deferred"}))
    assert rev._owner_source("a5", {})[0] == "drop:erasure_rerun_on_v04"


def test_an_unfinished_benchmark_withdrawal_holds_the_rows_back():
    spec = next(t for t in TABLES if t.table == "benchmark_runs")
    rev = _rev(spec, Subjects(unfinished={"a5": frozenset({"module_22"})}))
    assert rev._owner_source("a5", {})[0] == "drop:withdrawal_unfinished"


def test_commit_history_maps_updated_by_back():
    # regression: v0.4's GET /users/commits filters updated_by = the v0.4 sub
    spec = next(t for t in TABLES if t.table == "commit_history")
    assert "updated_by" in spec.actors


def test_no_v05_destroy_log_means_nothing_is_retired():
    import asyncio
    spec = next(t for t in TABLES if t.table == "commit_history")
    rev = _rev(spec, S)

    class _Src:
        async def fetch(self, *a):
            return []

    class _Dst:
        async def fetch(self, *a):
            raise AssertionError("no v0.5 destroy: v0.4 is not queried")

    asyncio.run(rev._retire_deleted_on_v05(_Src(), _Dst()))
    assert rev.result.retire == []


def test_a_schema_others_ran_on_is_detached_not_dropped_when_its_owner_is_held_back():
    # regression: a restricted owner's schema was dropped and every other user's run on it with it
    import asyncio
    from dataclasses import replace

    spec = next(t for t in TABLES if t.table == "benchmark_schemas")
    subj = replace(S, restricted=frozenset({"b5"}))

    class _Src:
        async def fetch(self, sql, *params):
            if "benchmark_runs" in sql:
                return [{"schema_id": "s1", "branch_id": "a5"}]
            if "> (" in sql:
                return []
            return [{"id": "s1", "owner_id": "b5"}, {"id": "s2", "owner_id": "b5"}]

    rev = TableReverse(spec, None, None, Mapping({"a": "a5", "b": "b5"}, "x"), subj, dry_run=True)
    asyncio.run(rev._copy(_Src(), None, ["id", "owner_id"]))
    assert rev.result.reversed == 1 and rev.result.detached == 1
    assert rev.result.excluded["restricted"] == 1


def test_an_erased_or_withdrawing_owners_schema_is_never_detached():
    # regression: any drop reason was detached, so an erased owner's schema reached v0.4 owner-less
    import asyncio
    from dataclasses import replace

    spec = next(t for t in TABLES if t.table == "benchmark_schemas")

    class _Src:
        async def fetch(self, sql, *params):
            if "benchmark_runs" in sql:
                return [{"schema_id": "s1", "branch_id": "a5"}]
            if "> (" in sql:
                return []
            return [{"id": "s1", "owner_id": "b5"}]

    for subj, reason in ((replace(S, erased=frozenset({"b5"})), "erased"),
                         (replace(S, unfinished={"b5": frozenset({"module_22"})}), "withdrawal_unfinished")):
        rev = TableReverse(spec, None, None, Mapping({"a": "a5", "b": "b5"}, "x"), subj, dry_run=True)
        asyncio.run(rev._copy(_Src(), None, ["id", "owner_id"]))
        assert rev.result.reversed == 0 and rev.result.detached == 0
        assert rev.result.excluded[reason] == 1


def test_the_03_and_04_legs_share_one_clock():
    # regression: each took its own now(), hours apart, and disagreed on which assets had expired
    from app import rules
    rules.start_clock()
    t = rules.run_now()
    spec = next(s for s in TABLES if s.table == "commit_history")
    assert _rev(spec, S).now == t == rules.run_now()
