from app.verify import (
    StoreCheck,
    VerifyReport,
    check_arcade,
    check_keycloak,
    check_lakefs,
    check_memvid,
    check_postgres,
)

# 24 ArcadeDB -- every record and edge the run reversed is present in v0.4.

def test_arcade_passes_when_every_record_landed_with_its_digest():
    plan = {"Source": {"k1": "h1", "k2": "h2"}, "Chunk": {"k3": "h3"}}
    target = {"Source": {"k1": "h1", "k2": "h2"}, "Chunk": {"k3": "h3"}}
    check = check_arcade(plan, target, {}, {})
    assert check.passed and check.store == "arcadedb_personal"


def test_arcade_fails_on_a_missing_record():
    assert not check_arcade({"Source": {"k1": "h1"}}, {}, {}, {}).passed


def test_arcade_fails_on_an_altered_record():
    assert not check_arcade({"Source": {"k1": "h1"}}, {"Source": {"k1": "DIFFERENT"}}, {}, {}).passed


def test_arcade_reports_but_does_not_fail_on_an_unexpected_type():
    # the tool never deletes from a running v0.4, so extra data is reported, not failed on
    c = check_arcade({"Source": {"k": "h"}}, {"Source": {"k": "h"}, "Extra": {"k": "h"}}, {}, {})
    assert c.passed and "Extra" in c.detail


def test_arcade_passes_when_every_edge_landed():
    edges = {"HAS_CHUNK": {"Source|s1|Chunk|c1"}}
    assert check_arcade({}, {}, edges, {"HAS_CHUNK": {"Source|s1|Chunk|c1"}}).passed


def test_arcade_fails_on_a_missing_edge():
    assert not check_arcade({}, {}, {"HAS_CHUNK": {"Source|s1|Chunk|c1"}}, {}).passed


def test_arcade_reports_but_does_not_fail_on_an_unexpected_edge():
    # an edge the user deleted in v0.5 still sits in v0.4 -- no re-run could clear it
    c = check_arcade({"Source": {"k": "h"}}, {"Source": {"k": "h"}}, {},
                     {"HAS_CHUNK": {"Source|s1|Chunk|c1"}})
    assert c.passed and "edge_unexpected=1" in c.detail


# 03 PostgreSQL -- every row is in v0.4 under its key with the same hash.

def test_postgres_passes_when_every_row_landed_with_its_hash():
    check = check_postgres({"db.t|k1": "h1", "db.t|k2": "h2"}, {"db.t|k1": "h1", "db.t|k2": "h2"})
    assert check.passed


def test_postgres_fails_on_a_missing_row():
    assert not check_postgres({"db.t|k1": "h1"}, {}).passed


def test_postgres_fails_on_a_moved_hash():
    assert not check_postgres({"db.t|k1": "h1"}, {"db.t|k1": "DIFFERENT"}).passed


# 06 Keycloak -- every account the run replayed is in v0.4 and matches what was planned.

def test_keycloak_passes_when_every_account_matches():
    planned = {"u1": {"username": "x"}, "u2": {"username": "y"}}
    assert check_keycloak(planned, {"u1": {"username": "x"}, "u2": {"username": "y"}}).passed


def test_keycloak_fails_on_a_differing_account():
    assert not check_keycloak({"u1": {"username": "x"}}, {"u1": {"username": "WRONG"}}).passed


def test_keycloak_fails_on_a_missing_account():
    assert not check_keycloak({"u1": {"username": "x"}}, {}).passed


# 26 memvid -- every file is byte-identical and every session is listed.

def test_memvid_passes_when_files_and_sessions_landed():
    assert check_memvid({"a.mv2": {"sha256": "abc"}}, {"a.mv2": "abc"}, {"s1": {}}, {"s1"}).passed


def test_memvid_fails_on_a_missing_file():
    assert not check_memvid({"a.mv2": {"sha256": "abc"}}, {}, {}, set()).passed


def test_memvid_fails_on_an_altered_file():
    assert not check_memvid({"a.mv2": {"sha256": "abc"}}, {"a.mv2": "DIFFERENT"}, {}, set()).passed


def test_memvid_fails_on_an_unlisted_session():
    assert not check_memvid({}, {}, {"s1": {}}, set()).passed


# 04 lakeFS -- every object is readable with lakeFS's checksum and the history was restored.

def _head(md5=None, size=10, etag=""):
    """The raw S3 head response target_state re-queries -- what same_content() compares."""
    return {"Metadata": ({"md5": md5} if md5 else {}), "ContentLength": size, "ETag": etag}


def test_lakefs_passes_when_objects_and_history_landed():
    assert check_lakefs({"rel1": {"md5": "m1", "size": 10}}, {"rel1": _head(md5="m1")}, "restored").passed


def test_lakefs_fails_on_a_missing_object():
    assert not check_lakefs({"rel1": {"md5": "m1", "size": 10}}, {}, "restored").passed


def test_lakefs_fails_on_a_changed_md5():
    assert not check_lakefs({"rel1": {"md5": "m1", "size": 10}},
                            {"rel1": _head(md5="DIFFERENT")}, "restored").passed


def test_lakefs_passes_a_plan_entry_lakefs_gave_no_checksum():
    # no md5 in the plan: compared by size and the absence of md5 metadata -- an ETag is
    # not an MD5 for a multipart upload, so it must never decide this
    plan = {"rel1": {"md5": None, "size": 10}}
    assert check_lakefs(plan, {"rel1": _head(size=10, etag="NOTAMEANMD5")}, "restored").passed
    assert not check_lakefs(plan, {"rel1": _head(md5="m1")}, "restored").passed


def test_lakefs_matches_a_single_part_etag_when_metadata_is_absent():
    plan = {"rel1": {"md5": "d41d8cd98f00b204e9800998ecf8427e", "size": 10}}
    assert check_lakefs(plan, {"rel1": _head(etag="d41d8cd98f00b204e9800998ecf8427e")}, "restored").passed


def test_lakefs_fails_when_history_was_not_restored():
    assert not check_lakefs({"rel1": {"md5": "m1", "size": 10}},
                            {"rel1": _head(md5="m1")}, "planned").passed


# VerifyReport -- aggregation.

def test_report_fails_if_any_configured_check_fails():
    r = VerifyReport()
    r.checks += [StoreCheck("a", True, "ok"), StoreCheck("b", False, "bad")]
    assert not r.all_passed


def test_report_ignores_unconfigured_checks():
    r = VerifyReport()
    r.checks += [StoreCheck("a", True, "ok"), StoreCheck("b", False, "skipped", configured=False)]
    assert r.all_passed


def test_report_with_no_configured_checks_does_not_pass():
    r = VerifyReport()
    r.checks += [StoreCheck("a", True, "skipped", configured=False)]
    assert not r.all_passed

# Empty plans are skipped, never vacuously passed; zero-row target types are not "unexpected".

def test_arcade_skips_on_an_empty_plan():
    c = check_arcade({}, {}, {}, {})
    assert not c.configured and not c.passed and c.empty


def test_arcade_still_fails_when_an_empty_plan_meets_unexpected_target_data():
    assert not check_arcade({}, {}, {}, {"HAS_CHUNK": {"Source|s1|Chunk|c1"}}).passed


def test_arcade_ignores_a_zero_row_target_type():
    plan = {"Source": {"k": "h"}}
    target = {"Source": {"k": "h"}, "Empty": {}}
    assert check_arcade(plan, target, {}, {}).passed


def test_every_check_skips_on_an_empty_plan():
    for c in (check_postgres({}, {}),
              check_keycloak({}, {}),
              check_memvid({}, {}, {}, set()),
              check_lakefs({}, {}, "restored")):
        assert not c.configured and not c.passed and c.empty


def test_a_run_where_every_store_had_nothing_to_roll_back_passes():
    # regression: all-empty plans exited 1 with no failure named; an unconfigured store still fails
    r = VerifyReport([check_memvid({}, {}, {}, set()), check_postgres({}, {})])
    assert r.all_passed and r.nothing_to_roll_back
    r.checks.append(StoreCheck("keycloak_users", False, "DST_KEYCLOAK_URL is not set", configured=False))
    assert not r.all_passed
    r = VerifyReport([check_postgres({}, {}), StoreCheck("memvid", True, "ok")])
    assert r.all_passed and not r.nothing_to_roll_back
