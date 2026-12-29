"""Row rules of the PostgreSQL migration; the whole flow runs in tests/integration."""
import io
from datetime import datetime, timedelta, timezone

from app.logs import Log
from app.mapping import Mapping
from app.postgres import TABLES, TableMigration, _event_id
from app.subjects import Subjects

NOW = datetime(2026, 10, 29, tzinfo=timezone.utc)
SPEC = {s.table: s for s in TABLES}
M = Mapping({"a": "a5", "c": "c5", "d": "d5", "admin": "admin5"}, "x")
S = Subjects(erased=frozenset({"c"}), restricted=frozenset({"d"}))


def _t(table: str, **kw) -> TableMigration:
    return TableMigration(SPEC[table], None, None, M, S, log=Log("r", stream=io.StringIO()), run_id="r", dry_run=True,
                          cutoffs={"gdpr_access_log": NOW - timedelta(days=365)}, **kw)


def test_a_mapped_owner_is_rewritten_and_a_serial_id_dropped():
    action, out = _t("gdpr_consent_history").plan_row({"id": 7, "user_id": "a", "purpose": "memory"})
    assert action == "keep" and out == {"user_id": "a5", "purpose": "memory"}


def test_legal_records_of_an_erased_subject_keep_the_original_id():
    action, out = _t("gdpr_consent_history").plan_row({"id": 1, "user_id": "c"})
    assert action == "keep" and out["user_id"] == "c"


def test_other_rows_of_an_erased_subject_are_dropped():
    assert _t("personal_index_events").plan_row({"event_id": "e", "user_id": "c"})[0] == "drop:erased"


def test_a_restricted_subject_keeps_legal_records_and_holds_back_the_rest():
    assert _t("gdpr_restriction_log").plan_row({"id": 1, "user_id": "d"})[1]["user_id"] == "d5"
    assert _t("personal_index_events").plan_row({"event_id": "e", "user_id": "d"})[0] == "drop:restricted"
    assert _t("personal_index_events", allow_restricted=True).plan_row({"event_id": "e", "user_id": "d"})[0] == "keep"


def test_an_unmapped_owner_stops_the_row():
    assert _t("gdpr_consent_history").plan_row({"id": 1, "user_id": "z"}) == ("stop", None)


def test_a_row_without_an_owner_moves_as_it_is():
    action, out = _t("gdpr_access_log").plan_row({"id": "u", "user_id": None, "accessor_id": "admin",
                                                  "timestamp": NOW})
    assert action == "keep" and out["user_id"] is None and out["accessor_id"] == "admin5"


def test_rows_past_an_auto_delete_retention_are_dropped():
    old = {"id": "u", "user_id": "a", "accessor_id": "a", "timestamp": NOW - timedelta(days=400)}
    assert _t("gdpr_access_log").plan_row(old)[0] == "drop:expired"


def test_actors_are_mapped_when_known_and_kept_otherwise_but_never_for_erased_subjects():
    t = _t("gdpr_erasure_jobs")
    assert t.plan_row({"job_id": "j", "user_id": "a", "requested_by": "admin"})[1]["requested_by"] == "admin5"
    assert t.plan_row({"job_id": "j", "user_id": "a", "requested_by": "ops"})[1]["requested_by"] == "ops"
    assert t.result.unmapped_actors == 1
    t2 = _t("gdpr_access_log")
    assert t2.plan_row({"id": "u", "user_id": "c", "accessor_id": "c", "timestamp": NOW})[1]["accessor_id"] == "c"


def test_export_download_links_are_not_copied():
    out = _t("gdpr_erasure_jobs").plan_row({"job_id": "j", "user_id": "a", "requested_by": "a",
                                            "download_urls": '["https://x?X-Amz-Signature=s"]'})[1]
    assert out["download_urls"] is None


def test_dedup_ids_and_database_names_follow_the_new_owner():
    row = {"event_id": "old", "user_id": "a", "asset_path": "documents/x", "version_id": "v1"}
    out = _t("personal_index_events").plan_row(row)[1]
    assert out["event_id"] == _event_id(row, "a5") != _event_id(row, "a")
    audit = _t("personal_db_audit").plan_row({"id": "u", "user_id": "a", "database": "user_a"})[1]
    assert audit["database"] == "user_a5"
    erased = _t("personal_db_audit").plan_row({"id": "u", "user_id": "c", "database": "user_c"})[1]
    assert erased["database"] == "user_c"


def test_a_pilot_still_maps_actors_outside_it():
    pilot = TableMigration(SPEC["gdpr_erasure_jobs"], None, None, M.restrict(["a"]), S, log=Log("r", stream=io.StringIO()),
                           run_id="r", dry_run=True)
    assert pilot.plan_row({"job_id": "j", "user_id": "a", "requested_by": "admin"})[1]["requested_by"] == "admin5"
    assert pilot.plan_row({"job_id": "j", "user_id": "d", "requested_by": "a"})[0] == "stop"   # not in the pilot
    assert pilot.result.unmapped_actors == 0 and pilot.result.actors_outside_run == 1   # admin comes later


# ── PRIV-X4 legal holds, CM-5 moderation flags ─────────────────────────────────

def test_a_legal_hold_moves_with_its_user_and_survives_erasure_records():
    action, out = _t("gdpr_legal_holds").plan_row({"id": 3, "user_id": "a", "reason": "litigation",
                                                   "authority": "court", "released_at": None})
    assert action == "keep" and out == {"user_id": "a5", "reason": "litigation", "authority": "court",
                                        "released_at": None}                    # serial id: the target's own
    assert _t("gdpr_legal_holds").plan_row({"id": 4, "user_id": "c"})[1]["user_id"] == "c"   # legal record
    assert _t("gdpr_legal_holds").plan_row({"id": 5, "user_id": "d"})[0] == "keep"           # restricted too


def _flags() -> TableMigration:
    return TableMigration(SPEC["moderation_flags"], None, None, M, S, log=Log("r", stream=io.StringIO()), run_id="r",
                          dry_run=True, cutoffs={"moderation_flags": NOW - timedelta(days=90),
                                                 "moderation_flags_actionable": NOW - timedelta(days=1095)})


def _flag(status: str, age_days: int, **kw) -> dict:
    return {"id": "f1", "branch_id": "a", "status": status, "asset_path": "a/videos/v", "version_id": "v1",
            "event_id": "11111111-1111-1111-1111-111111111111", "created_at": NOW - timedelta(days=age_days), **kw}


def test_a_moderation_flag_moves_to_its_user_without_the_v04_audit_event_link():
    action, out = _flags().plan_row(_flag("flagged", 10))
    assert action == "keep" and out["branch_id"] == "a5" and out["id"] == "f1"
    assert out["event_id"] is None                       # the target's FK to audit_events would refuse it
    assert out["asset_path"] == "a/videos/v"             # Module 04 keys stay as they are


def test_moderation_flag_retention_depends_on_status():
    t = _flags()
    assert t.plan_row(_flag("cleared", 100))[0] == "drop:expired"      # cleared: 90 days
    assert t.plan_row(_flag("cleared", 30))[0] == "keep"
    assert t.plan_row(_flag("flagged", 100))[0] == "keep"              # flagged/removed: 1095 days
    assert t.plan_row(_flag("removed", 1000))[0] == "keep"
    assert t.plan_row(_flag("removed", 1100))[0] == "drop:expired"


def test_moderation_flags_of_an_erased_user_are_not_migrated():
    assert _flags().plan_row(_flag("flagged", 1, branch_id="c"))[0] == "drop:erased"


def test_rows_of_a_user_left_out_by_decision_are_dropped_legal_records_too():
    m = Mapping({"a": "a5"}, "x", excluded={"t": "test data"})
    t = TableMigration(SPEC["personal_db_audit"], None, None, m, S, log=Log("r", stream=io.StringIO()), run_id="r",
                       dry_run=True)
    assert t.plan_row({"id": 1, "user_id": "t", "database": "user_t"}) == ("drop:by_decision", None)
    assert t.plan_row({"id": 2, "user_id": "z", "database": "user_z"})[0] == "stop"     # unknown: still stops



def test_a_source_without_the_owner_column_plans_no_owner_column():
    """v0.4's benchmark_schemas predates 006 (no owner_id). Planning one would make reconcile compare a column
    that was never copied -- found on the copy of the v0.4 host."""
    action, out = _t("benchmark_schemas").plan_row({"id": "s1", "name": "n", "definition": "{}"})
    assert action == "keep" and "owner_id" not in out


async def test_a_pilot_does_not_filter_on_an_owner_column_the_source_lacks():
    """A --users run against v0.4's benchmark_schemas (no owner_id) failed with UndefinedColumnError -- found in
    the pilot to 160. Without the column every row is ownerless, so the pilot selects them as a full run would."""
    class Src:
        def __init__(self):
            self.sql = []

        async def fetch(self, sql, *params):
            self.sql.append(sql)
            return []

    src = Src()
    await _t("benchmark_schemas", users={"a"})._copy(src, None, ["id", "name", "definition"])
    assert src.sql and all("owner_id" not in q for q in src.sql)

    src = Src()
    await _t("benchmark_schemas", users={"a"})._copy(src, None, ["id", "name", "definition", "owner_id"])
    assert "owner_id" in src.sql[0]
