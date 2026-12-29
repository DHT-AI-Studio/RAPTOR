"""Unit tests for restore-verify (VIE01-369 AC2).

These cover the stdlib-only logic — the isolation guard, the pure checksum/comparison
helpers, endpoint loading, the report shape (including the configured/skip rule), CLI
parsing, and that the five verifications are wired. The store legs themselves (health,
Keycloak, ArcadeDB, Redis, PostgreSQL, SeaweedFS) are async and grounded on the migration
tool's patterns; they are exercised live on an isolated host, not here — so this suite
needs no third-party packages and no running store.
"""
import re
import sys
from pathlib import Path

import pytest
import restore_verify as rv
from app import build_steps, checks, hashing, probes, reporting, settings, snapshot


@pytest.fixture(autouse=True)
def _archives_check_out(monkeypatch):
    # a unit test never runs the real build.py --check-backups; the tests below set it themselves
    monkeypatch.setattr(build_steps, "phase_check_archive", lambda *a: True)


# ── isolation guard ────────────────────────────────────────────────────────────
def test_isolation_guard_refuses_without_the_flag():
    with pytest.raises(SystemExit):
        settings._assert_isolated(None)


def test_isolation_guard_allows_with_the_flag():
    settings._assert_isolated("--i-am-on-an-isolated-host")  # must not raise or exit


def test_configured_modules_are_the_backup_configured_set():
    assert settings.CONFIGURED_MODULES == ("01", "02", "03", "06", "24")


def test_check_names_are_the_five_ac2_verifications_in_order():
    assert settings.CHECK_NAMES == ("service_health", "identity_boundaries", "indexes",
                              "privacy_audit", "sample_audio")


def test_the_five_check_functions_exist_and_are_wired():
    # phase_verify runs exactly these five; assert they are present and async.
    import inspect
    for name in settings.CHECK_NAMES:
        fn = getattr(checks, f"check_{name}")
        assert inspect.iscoroutinefunction(fn), f"check_{name} should be async"


# ── readiness body parsing (module 13's route nests the deps under "checks") ────
def test_ready_deps_reads_the_nested_checks_envelope():
    assert checks._ready_deps({"status": "ready",
                           "checks": {"keycloak": "ok", "redis": "ok", "kafka": "ok"}}) == \
        {"keycloak": "ok", "redis": "ok", "kafka": "ok"}
    assert checks._ready_deps({"status": "ready"}) == {}     # a flat body has no dep at top level
    assert checks._ready_deps("not a dict") == {}            # non-dict body -- empty, not a crash


# ── checksum primitives (local copy of the migration tool's shape) ──────────────
def test_canonical_sorts_keys_and_drops_whitespace():
    assert hashing.canonical({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_record_hash_is_stable_and_content_addressed():
    assert hashing.record_hash({"a": 1}) == hashing.record_hash({"a": 1})
    assert hashing.record_hash({"a": 1}) != hashing.record_hash({"a": 2})


def test_digest_is_order_independent():
    assert hashing.digest(["h2", "h1", "h3"]) == hashing.digest(["h1", "h2", "h3"])


# ── pure comparison helpers ──────────────────────────────────────────────────────
def test_digests_match_equal():
    ok, bad = hashing.digests_match({"a": "x", "b": "y"}, {"a": "x", "b": "y"})
    assert ok and bad == []


def test_digests_match_reports_differing_types():
    ok, bad = hashing.digests_match({"a": "x"}, {"a": "z", "c": "w"})
    assert not ok
    assert set(bad) == {"a", "c"}


def test_counts_match():
    assert hashing.counts_match({"t": 3}, {"t": 3}) == (True, [])
    ok, bad = hashing.counts_match({"t": 3, "u": 0}, {"t": 4, "u": 0})
    assert not ok and bad == ["t"]


def test_counts_match_flags_a_table_missing_on_one_side():
    # a legal-record table the backup held (even 0 rows) but the restore lacks is a mismatch
    ok, bad = hashing.counts_match({"t": 3, "u": 0}, {"t": 4})
    assert not ok and bad == ["t", "u"]


def test_realm_matches():
    assert hashing.realm_matches("u1", "u1") is True
    assert hashing.realm_matches("u1", "u2") is False
    assert hashing.realm_matches(None, "u1") is False   # no baseline -> not a match


# ── tenant-isolation pure helpers ────────────────────────────────────────────────────
def test_strip_drops_arcadedb_bookkeeping():
    assert hashing._strip({"@rid": "#1:0", "@type": "Chunk", "a": 1}) == {"a": 1}


def test_content_hash_is_record_hash_for_non_temporalfact():
    rec = {"chunk_id": "c", "text": "x"}
    assert hashing._content_hash("Chunk", rec) == hashing.record_hash(rec)


def test_content_hash_temporalfact_backfilled_compares_raw_dates():
    # a backfilled fact (migration_version set) is compared on its ORIGINAL dates, so it still
    # equals its v0.4 source — the migration tool's comparable() shape
    rec = {"migration_version": "1", "time_start": "2020-01-01", "time_start_raw": "2011",
           "time_end": None, "time_end_raw": "null", "entity_id": "e", "fact_id": "f"}
    body = {k: v for k, v in rec.items() if k not in hashing._BACKFILL_PROPS}
    body["time_start"] = "2011"
    body["time_end"] = "null"
    assert hashing._content_hash("TemporalFact", rec) == hashing.record_hash(body)


def test_isolation_keys_cover_the_migrated_vertex_types():
    assert settings.ISOLATION_KEYS["Chunk"] == "chunk_id"
    assert settings.ISOLATION_KEYS["Source"] == "version_id"
    assert settings.ISOLATION_KEYS["Entity"] == "entity_id"


# ── endpoint loading (environment only) ───────────────────────────────────────────
def test_load_endpoints_reads_env_and_applies_defaults():
    ep = settings.load_endpoints({"GATEWAY_URL": "http://h:8012/", "KEYCLOAK_URL": "http://kc/",
                            "PG_PORT": "5433", "ARCADEDB_USER": "u"})
    assert ep.gateway_url == "http://h:8012"        # trailing slash stripped
    assert ep.keycloak_url == "http://kc"
    assert ep.keycloak_realm == "dhtsolution"        # default
    assert ep.pg_port == 5433
    assert ep.arcade_user == "u"
    assert ep.arcade_password == ""                  # default
    assert ep.pg_user == "raptor"                    # default


def test_load_endpoints_treats_unset_stores_as_none():
    ep = settings.load_endpoints({})
    assert ep.gateway_url is None and ep.keycloak_url is None
    assert ep.arcade_url is None and ep.pg_host is None and ep.redis_url is None
    assert ep.seaweedfs_master_url is None and ep.seaweedfs_collection == ""


def test_load_endpoints_reads_seaweedfs_master_and_collection():
    ep = settings.load_endpoints({"SEAWEEDFS_MASTER_URL": "http://sw:9333/", "SEAWEEDFS_COLLECTION": "rec"})
    assert ep.seaweedfs_master_url == "http://sw:9333"   # trailing slash stripped
    assert ep.seaweedfs_collection == "rec"


# ── report shape + the configured/skip rule ─────────────────────────────────────────
def test_report_json_has_the_ac2_shape():
    rep = reporting.RunReport(started=1000.0)
    rep.checks.append(reporting.CheckResult(name="service_health", passed=True, detail="ok"))
    assert rep.to_json()["all_passed"] is False          # health alone proves no restore
    rep.checks.append(reporting.CheckResult(name="privacy_audit", passed=True, detail="ok"))
    j = rep.to_json()
    assert j["all_passed"] is True
    assert j["checks"][0]["name"] == "service_health"
    assert j["checks"][0]["configured"] is True
    for k in ("rto_seconds", "phases", "started_utc", "modules"):
        assert k in j


def test_a_skipped_check_is_not_a_failure():
    # a store absent from the environment is skipped (configured=False), not failed
    rep = reporting.RunReport(started=0.0)
    rep.checks.append(reporting.CheckResult(name="service_health", passed=False, configured=False,
                                     detail="GATEWAY_URL not set — skipped"))
    rep.checks.append(reporting.CheckResult(name="indexes", passed=True, configured=True, detail="ok"))
    assert rep.to_json()["all_passed"] is True   # only the configured check counts


def test_a_phase_that_ran_no_checks_carries_no_verdict():
    rep = reporting.RunReport(started=0.0)               # no checks at all
    # baseline / backup-set / restore exit 0 with no checks -- the JSON must not contradict
    # the exit code with all_passed=false; null says "no verdict was given"
    assert rep.to_json()["all_passed"] is None


def test_all_passed_is_false_when_a_configured_check_fails():
    rep = reporting.RunReport(started=0.0)
    rep.checks.append(reporting.CheckResult(name="privacy_audit", passed=False, configured=True, detail="mismatch"))
    assert rep.to_json()["all_passed"] is False


# ── CLI ─────────────────────────────────────────────────────────────────────────────
def test_cli_parses_phase_and_modules(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["restore_verify.py", "all", "-m", "6,24"])
    args = rv.parse_args()
    assert args.phase == "all"
    assert args.modules == "6,24"


def test_cli_accepts_the_baseline_phase(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["restore_verify.py", "baseline"])
    assert rv.parse_args().phase == "baseline"


def test_cli_requires_a_phase(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["restore_verify.py"])
    with pytest.raises(SystemExit):
        rv.parse_args()


def test_cli_rejects_an_unknown_phase(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["restore_verify.py", "frobnicate"])
    with pytest.raises(SystemExit):
        rv.parse_args()

# ── baseline resilience & the verify exit rule ────────────────────────────────
def test_phase_verify_with_nothing_configured_does_not_pass():
    # the exit code and the report's all_passed must agree: an empty environment verifies nothing
    import asyncio
    import time
    report = reporting.RunReport(started=time.time())
    ok = asyncio.run(checks.phase_verify(settings.load_endpoints({}), snapshot.Baseline(), report))
    assert not ok and not report.to_json()["all_passed"]


def test_capture_baseline_records_an_unreachable_leg_without_dying(monkeypatch):
    import asyncio

    async def ok_counts(_ep):
        return {}

    async def boom(_ep, _as_of):
        raise RuntimeError("no realtime_audio database")

    monkeypatch.setattr(probes, "_gdpr_counts", ok_counts)
    monkeypatch.setattr(probes, "_audio_sample_count", boom)
    base = asyncio.run(snapshot.capture_baseline(settings.load_endpoints({"PG_HOST": "h"})))
    assert base.captured and base.audio_count is None and base.gdpr_counts == {}
    assert any("realtime_audio" in e for e in base.errors)


def test_sample_audio_skips_when_the_baseline_audio_leg_failed():
    import asyncio
    base = snapshot.Baseline(captured=True)          # audio_count None = the leg could not be reached
    c = asyncio.run(checks.check_sample_audio(settings.load_endpoints({"PG_HOST": "h"}), base))
    assert not c.configured and not c.passed


def test_sample_audio_skips_without_a_seaweedfs_master_url():
    # a count match alone is not the retrieval proof AC2 asks for
    import asyncio
    base = snapshot.Baseline(captured=True, audio_count=3)
    c = asyncio.run(checks.check_sample_audio(settings.load_endpoints({"PG_HOST": "h"}), base))
    assert not c.configured and not c.passed


def test_privacy_audit_names_the_tables_absent_from_the_source(monkeypatch):
    import asyncio

    async def counts(_ep):
        return {"gdpr_access_log": 5}

    monkeypatch.setattr(probes, "_gdpr_counts", counts)
    base = snapshot.Baseline(gdpr_counts={"gdpr_access_log": 5})
    c = asyncio.run(checks.check_privacy_audit(settings.load_endpoints({"PG_HOST": "h"}), base))
    assert c.passed and "absent from the source" in c.detail


def test_sample_audio_skips_when_neither_side_holds_a_permitted_sample(monkeypatch):
    import asyncio

    async def zero(_ep, _as_of):
        return 0

    monkeypatch.setattr(probes, "_audio_sample_count", zero)
    base = snapshot.Baseline(captured=True, audio_count=0)
    ep = settings.load_endpoints({"PG_HOST": "h", "SEAWEEDFS_MASTER_URL": "http://m:7777"})
    c = asyncio.run(checks.check_sample_audio(ep, base))
    assert not c.configured and not c.passed


def test_privacy_audit_does_not_fail_on_a_table_only_the_restore_created(monkeypatch):
    import asyncio

    async def counts(_ep):
        return {"gdpr_access_log": 5, "ccpa_request_log": 2}   # ccpa was not in the source

    monkeypatch.setattr(probes, "_gdpr_counts", counts)
    base = snapshot.Baseline(gdpr_counts={"gdpr_access_log": 5})
    c = asyncio.run(checks.check_privacy_audit(settings.load_endpoints({"PG_HOST": "h"}), base))
    assert c.passed and "absent from the source" in c.detail and "ccpa_request_log" in c.detail


def test_privacy_audit_fails_when_the_restore_lacks_a_source_table(monkeypatch):
    import asyncio

    async def counts(_ep):
        return {"gdpr_access_log": 4}          # the restore lost gdpr_erasure_jobs

    monkeypatch.setattr(probes, "_gdpr_counts", counts)
    base = snapshot.Baseline(gdpr_counts={"gdpr_access_log": 5, "gdpr_erasure_jobs": 2})
    c = asyncio.run(checks.check_privacy_audit(settings.load_endpoints({"PG_HOST": "h"}), base))
    assert not c.passed and "gdpr_erasure_jobs" in c.detail


def test_identity_boundaries_skips_when_no_tenant_can_be_sampled(monkeypatch):
    import asyncio

    async def uuid(_ep):
        return "u-1"

    async def iso(_ep):
        return {"checks": 0, "failures": [], "databases": 1}

    monkeypatch.setattr(probes, "_keycloak_realm_uuid", uuid)
    monkeypatch.setattr(probes, "_keycloak_users_digest", _users)
    monkeypatch.setattr(probes, "_tenant_isolation", iso)
    base = snapshot.Baseline(realm_uuid="u-1", keycloak_users="5:abc")
    ep = settings.load_endpoints({"KEYCLOAK_URL": "http://k:1", "ARCADEDB_URL": "http://a:1"})
    c = asyncio.run(checks.check_identity_boundaries(ep, base))
    # one database exists -- the detail must name that, not "no tenant could be sampled"
    assert not c.configured and "only one user database exists" in c.detail


def test_a_baseline_error_alone_can_not_pass_the_report():
    import time
    report = reporting.RunReport(started=time.time())
    report.checks += [reporting.CheckResult("service_health", True, "ok")]
    report.baseline_errors = ["privacy_compliance: RuntimeError: x"]
    j = report.to_json()
    assert not j["all_passed"] and j["baseline_errors"] == ["privacy_compliance: RuntimeError: x"]


def test_phase_verify_refuses_a_verdict_while_a_baseline_leg_errored(monkeypatch):
    import asyncio
    import time

    async def ok_check(_ep, _baseline):
        return reporting.CheckResult(name="service_health", passed=True, detail="ok")

    for name in settings.CHECK_NAMES:
        monkeypatch.setattr(checks, f"check_{name}", ok_check)
    report = reporting.RunReport(started=time.time())
    errored = snapshot.Baseline(captured=True, errors=["privacy_compliance: RuntimeError: x"])
    assert not asyncio.run(checks.phase_verify(settings.load_endpoints({}), errored, report))


def test_privacy_audit_names_a_failed_baseline_leg_not_a_missing_variable():
    import asyncio
    base = snapshot.Baseline(gdpr_counts={}, errors=["privacy_compliance: RuntimeError: x"])
    c = asyncio.run(checks.check_privacy_audit(settings.load_endpoints({"PG_HOST": "h"}), base))
    assert not c.configured and "baseline leg failed" in c.detail


def test_indexes_detail_names_a_redis_spot_check_the_baseline_could_not_run(monkeypatch):
    import asyncio

    async def digests(_ep):
        return {"user_a:Chunk": "d"}

    monkeypatch.setattr(probes, "_arcade_type_digests", digests)
    base = snapshot.Baseline(arcade_type_digests={"user_a:Chunk": "d"})
    ep = settings.load_endpoints({"ARCADEDB_URL": "http://a:1", "REDIS_URL": "redis://h:1"})
    c = asyncio.run(checks.check_indexes(ep, base))
    assert c.passed and "redis spot-check unavailable" in c.detail


def test_phase_verify_refuses_a_pass_when_no_baseline_was_captured(monkeypatch):
    import asyncio
    import time

    async def ok_health(_ep, _baseline):
        return reporting.CheckResult(name="service_health", passed=True, detail="ok")

    async def skip(_ep, _baseline):
        return reporting.CheckResult(name="x", passed=False, configured=False, detail="skipped")

    monkeypatch.setattr(checks, "check_service_health", ok_health)
    for name in ("identity_boundaries", "indexes", "privacy_audit", "sample_audio"):
        monkeypatch.setattr(checks, f"check_{name}", skip)
    ep = settings.load_endpoints({"GATEWAY_URL": "http://g:1"})
    # service health alone passes -- with no baseline captured the verdict must refuse
    assert not asyncio.run(checks.phase_verify(ep, snapshot.Baseline(), reporting.RunReport(started=time.time())))
    # with a baseline but every data check skipped (nothing restored), health alone is still no pass
    assert not asyncio.run(checks.phase_verify(ep, snapshot.Baseline(captured=True), reporting.RunReport(started=time.time())))

    async def ok_privacy(_ep, _baseline):
        return reporting.CheckResult(name="privacy_audit", passed=True, detail="ok")
    monkeypatch.setattr(checks, "check_privacy_audit", ok_privacy)
    rep = reporting.RunReport(started=time.time(), modules=["03"])
    assert asyncio.run(checks.phase_verify(ep, snapshot.Baseline(captured=True), rep))


def test_capture_baseline_records_a_missing_keycloak_admin_user():
    import asyncio
    base = asyncio.run(snapshot.capture_baseline(settings.load_endpoints({"KEYCLOAK_URL": "http://k:1"})))
    # a configured Keycloak without admin credentials is recorded, not silently absent
    assert base.captured and base.realm_uuid is None
    assert any("KEYCLOAK_ADMIN_USER" in e for e in base.errors)


def test_identity_boundaries_detail_names_the_real_reason_for_zero_cross_checks(monkeypatch):
    import asyncio

    async def uuid(_ep):
        return "u-1"

    async def iso(_ep):
        # three databases, but no type held a sampleable key -- the count is not the cause
        return {"checks": 0, "failures": [], "databases": 3, "sampleable": False}

    monkeypatch.setattr(probes, "_keycloak_realm_uuid", uuid)
    monkeypatch.setattr(probes, "_keycloak_users_digest", _users)
    monkeypatch.setattr(probes, "_tenant_isolation", iso)
    base = snapshot.Baseline(realm_uuid="u-1", keycloak_users="5:abc")
    ep = settings.load_endpoints({"KEYCLOAK_URL": "http://k:1", "ARCADEDB_URL": "http://a:1"})
    c = asyncio.run(checks.check_identity_boundaries(ep, base))
    assert not c.configured and "no type held a sampleable key" in c.detail



def test_indexes_names_a_source_with_nothing_to_digest():
    import asyncio
    base = snapshot.Baseline(captured=True)      # the leg ran, succeeded, found nothing
    ep = settings.load_endpoints({"ARCADEDB_URL": "http://a:1"})
    c = asyncio.run(checks.check_indexes(ep, base))
    assert not c.configured and "no user databases with records to digest" in c.detail


def test_privacy_audit_names_a_source_with_none_of_the_legal_tables():
    import asyncio
    # the leg ran and succeeded -- the source simply holds none of the legal tables
    base = snapshot.Baseline(captured=True, gdpr_counts={})
    c = asyncio.run(checks.check_privacy_audit(settings.load_endpoints({"PG_HOST": "h"}), base))
    assert not c.configured and "none of the GDPR legal tables" in c.detail


def test_identity_boundaries_names_a_missing_admin_user_not_a_failed_leg():
    import asyncio
    base = snapshot.Baseline(captured=True,
                       errors=["keycloak: KEYCLOAK_ADMIN_USER not set -- realm UUID not captured"])
    c = asyncio.run(checks.check_identity_boundaries(settings.load_endpoints({"KEYCLOAK_URL": "http://k:1"}), base))
    assert not c.configured and "KEYCLOAK_ADMIN_USER is not set" in c.detail


def test_backfill_props_cover_the_full_v05_era_set():
    # the reversibility matrix records ref_terms (TMP-17) as part of the v0.5-era set
    assert "ref_terms" in hashing._BACKFILL_PROPS and "links" in hashing._BACKFILL_PROPS


def test_a_hung_build_is_a_phase_failure_not_a_hang(monkeypatch):
    import subprocess

    class _Proc:
        pid = 4242
        returncode = None

        def wait(self, timeout=None):
            return 0

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(["build.py"], 1)
            return "", ""

    def boom(cmd, **kw):
        assert kw.get("start_new_session"), "the build must run in its own process group"
        return _Proc()

    monkeypatch.setattr(build_steps.subprocess, "Popen", boom)
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: None)
    log: list[str] = []
    assert build_steps._run_build(["--backup"], log) is False
    assert any("timed out" in line for line in log)


def test_a_malformed_build_timeout_fails_the_phase_not_the_import(monkeypatch):
    monkeypatch.setenv("RESTORE_VERIFY_BUILD_TIMEOUT", "4h")
    log: list[str] = []
    assert build_steps._run_build(["--backup"], log) is False
    assert any("not a number" in line for line in log)


def test_indexes_names_the_redis_half_it_did_not_check(monkeypatch):
    import asyncio

    async def digests(_ep):
        return {"user_a:Chunk": "d"}

    monkeypatch.setattr(probes, "_arcade_type_digests", digests)
    base = snapshot.Baseline(arcade_type_digests={"user_a:Chunk": "d"})
    ep = settings.load_endpoints({"ARCADEDB_URL": "http://a:1"})     # no REDIS_URL
    c = asyncio.run(checks.check_indexes(ep, base))
    assert c.passed and "REDIS_URL not set" in c.detail


def test_a_blank_env_variable_falls_back_to_the_default():
    ep = settings.load_endpoints({"KEYCLOAK_REALM": "", "PG_PORT": "", "ARCADEDB_USER": "", "PG_USER": ""})
    assert ep.keycloak_realm == "dhtsolution" and ep.pg_port == 5432
    assert ep.arcade_user == "root" and ep.pg_user == "raptor"


def test_every_documented_invocation_parses_and_passes_the_guard():
    lines = [l.strip() for l in rv.__doc__.splitlines() if l.strip().startswith("python restore_verify.py")]
    assert len(lines) >= 2, "the docstring should document invocations"
    for line in lines:
        args = rv.parse_args(line.split()[2:])
        # main() feeds the raw flag to _assert_isolated; the documented examples must carry it
        settings._assert_isolated("--i-am-on-an-isolated-host" if args.i_am_on_an_isolated_host else None)


def test_a_malformed_pg_port_names_the_variable():
    try:
        settings.load_endpoints({"PG_HOST": "h", "PG_PORT": "abc"})
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "PG_PORT" in str(exc)


def test_a_baseline_phase_that_captured_nothing_exits_nonzero(monkeypatch, tmp_path):
    import asyncio

    async def failing(_ep):
        return snapshot.Baseline(captured=True, errors=["privacy_compliance: RuntimeError: x"])

    monkeypatch.setattr(snapshot, "capture_baseline", failing)
    args = rv.parse_args(["baseline", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    assert asyncio.run(rv.run_async(args)) == 1


def test_a_trailing_comma_is_dropped_not_a_bogus_module():
    args = rv.parse_args(["all", "-m", "03,", "--i-am-on-an-isolated-host"])
    assert rv._selected_modules(args) == ["03"]


def test_an_unknown_module_is_refused_up_front():
    args = rv.parse_args(["all", "-m", "99", "--i-am-on-an-isolated-host"])
    try:
        rv._selected_modules(args)
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "99" in str(exc)


def test_digest_counts_a_duplicated_record():
    # the per-type digest is a list of per-record hashes: a restore that duplicated every
    # record must not hash equal -- the set form collapsed them into a false PASS
    from app.hashing import digest
    assert digest(["same"]) != digest(["same", "same"])


def test_the_verify_phase_records_its_own_timing(monkeypatch):
    import asyncio
    import time

    async def ok_check(_ep, _baseline):
        return reporting.CheckResult(name="service_health", passed=True, detail="ok")

    for name in settings.CHECK_NAMES:
        monkeypatch.setattr(checks, f"check_{name}", ok_check)
    report = reporting.RunReport(started=time.time())
    asyncio.run(checks.phase_verify(settings.load_endpoints({}), snapshot.Baseline(captured=True), report))
    assert "verify" in report.phases


def test_a_baseline_survives_as_a_file_between_invocations(tmp_path):
    import time
    base = snapshot.Baseline(captured=True, captured_at=time.time() - 100, gdpr_counts={"gdpr_access_log": 3})
    snapshot._save_baseline(base, tmp_path)
    loaded = snapshot._load_baseline(tmp_path)
    assert loaded.captured and loaded.gdpr_counts == {"gdpr_access_log": 3}
    assert abs(loaded.captured_at - base.captured_at) < 1
    assert not snapshot._load_baseline(tmp_path / "nowhere").captured


def test_a_standalone_verify_with_a_persisted_baseline_can_pass(monkeypatch, tmp_path):
    import asyncio
    import json
    import time
    snapshot._save_baseline(snapshot.Baseline(captured=True, captured_at=time.time() - 60), tmp_path)

    def ok_check(name):
        async def check(_ep, _baseline):
            return reporting.CheckResult(name=name, passed=True, detail="ok")
        return check

    for name in settings.CHECK_NAMES:
        monkeypatch.setattr(checks, f"check_{name}", ok_check(name))
    args = rv.parse_args(["verify", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    # regression: with no restore record every data check skipped and health alone passed
    assert asyncio.run(rv.run_async(args)) == 1
    (tmp_path / "restored-modules.json").write_text(
        json.dumps({"modules": ["01", "02", "03", "06", "24"], "restore_started_at": time.time() - 30,
                    "backups_used": [{"file": "03-x", "written_at": time.time() - 40}]}), encoding="utf-8")
    assert asyncio.run(rv.run_async(args)) == 0


def test_a_baseline_from_another_cycle_fails_the_pairing():
    import time
    now = time.time()
    base = snapshot.Baseline(captured=True, captured_at=now - 4 * 86400)       # Monday's, Friday's restore
    c = checks.baseline_pairing(base, [{"file": "03-x", "written_at": now - 600}])
    assert c is not None and not c.passed and "take a new baseline" in c.detail
    c = checks.baseline_pairing(snapshot.Baseline(captured=True, captured_at=now), [{"written_at": now - 600}])
    assert not c.passed and "predates" in c.detail
    c = checks.baseline_pairing(snapshot.Baseline(captured=True, captured_at=now - 900), [{"written_at": now - 600}])
    assert c.passed
    assert checks.baseline_pairing(base, [{"written_at": None}]) is None      # nothing to judge
    c = checks.baseline_pairing(base, [{"written_at": None}], restored=True)  # a restore, archive unknown
    assert c is not None and not c.passed
    rep = reporting.RunReport(started=now, checks=[reporting.CheckResult("privacy_audit", True, "ok"),
                                                   reporting.CheckResult("baseline_pairing", False, "x")])
    assert rep.to_json()["all_passed"] is False


def test_an_unkillable_group_still_lets_the_report_exist(monkeypatch):
    import subprocess

    class _Proc:
        pid = 4242
        returncode = None

        def wait(self, timeout=None):
            return 0

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired(["build.py"], 1)

    monkeypatch.setattr(build_steps.subprocess, "Popen", lambda cmd, **kw: _Proc())
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: None)
    log: list[str] = []
    assert build_steps._run_build(["--restore"], log) is False
    assert any("did not release its pipes" in line for line in log)


def test_a_run_that_never_verified_reports_no_rto():
    # AC3's input must not be fabricated: a number here would describe a restore
    # that did not happen
    rep = reporting.RunReport(started=0.0)
    rep.phases["backup_set"] = 10.0
    assert rep.to_json()["rto_seconds"] is None


def test_a_malformed_isolation_budget_is_refused_before_any_phase(monkeypatch, tmp_path):
    import asyncio
    monkeypatch.setenv("RESTORE_VERIFY_ISOLATION_TIMEOUT", "abc")
    args = rv.parse_args(["baseline", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    try:
        asyncio.run(rv.run_async(args))
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "RESTORE_VERIFY_ISOLATION_TIMEOUT" in str(exc)


def test_an_unreadable_baseline_json_falls_back_without_a_crash(tmp_path):
    (tmp_path / "baseline.json").write_text('{"realm_uuid": "abc", "arcade_type', encoding="utf-8")
    base = snapshot._load_baseline(tmp_path)
    assert not base.captured and base.errors and "could not be read" in base.errors[0]


def test_identity_runs_the_isolation_half_when_only_arcade_is_configured(monkeypatch):
    # an ArcadeDB-only environment: the isolation half needs no Keycloak -- a leak it finds
    # fails the run; a clean result alone is not a pass (the realm half is unverified)
    import asyncio

    ep = settings.load_endpoints({"ARCADEDB_URL": "http://a:1"})
    base = snapshot.Baseline()

    async def leaks(_ep):
        return {"checks": 3, "failures": ["Source s1 is also in user_b"], "databases": 2}

    async def clean(_ep):
        return {"checks": 3, "failures": [], "databases": 2}

    monkeypatch.setattr(probes, "_tenant_isolation", leaks)
    c = asyncio.run(checks.check_identity_boundaries(ep, base))
    assert not c.passed and c.configured and "is also in user_b" in c.detail

    monkeypatch.setattr(probes, "_tenant_isolation", clean)
    c = asyncio.run(checks.check_identity_boundaries(ep, base))
    assert not c.passed and not c.configured and "realm half is unverified" in c.detail


_V04_TEMPORAL_FACT = {"fact_id", "entity", "relation", "value", "status", "entity_id",
                      "confidence", "source_version_id", "time_start", "time_end", "created_at"}


def test_backfill_props_cover_every_v05_temporal_fact_prop():
    services = Path(__file__).resolve().parents[5] / "deployment/modules/25-personal-db-service/app/services"
    declared = {m for f in services.glob("*.py")
                for m in re.findall(r"PROPERTY TemporalFact\.(\w+)", f.read_text())}
    assert declared, "no TemporalFact properties found -- schema moved?"
    assert sorted(declared - _V04_TEMPORAL_FACT - set(hashing._BACKFILL_PROPS)) == []


def test_the_audio_count_is_pinned_to_the_baseline_capture_time(monkeypatch):
    # regression: both sides filtered on now(), hours apart, so a sample expiring during the
    # backup/restore failed a faithful restore
    import asyncio
    seen = []

    async def count(_ep, as_of):
        seen.append(as_of)
        return 2

    async def fid(_ep, as_of):
        seen.append(as_of)

    monkeypatch.setattr(probes, "_audio_sample_count", count)
    monkeypatch.setattr(probes, "_audio_sample_fid", fid)
    base = snapshot.Baseline(captured=True, audio_count=2, captured_at=1_700_000_000.0)
    ep = settings.load_endpoints({"PG_HOST": "h", "SEAWEEDFS_MASTER_URL": "http://m:7777"})
    asyncio.run(checks.check_sample_audio(ep, base))
    assert seen and all(a == 1_700_000_000.0 for a in seen)


def test_persistent_keys_leave_out_keys_with_a_ttl():
    keyspace = {"db0": {"keys": 120, "expires": 20, "avg_ttl": 5000}, "db1": {"keys": 9, "expires": 0}}
    assert hashing.persistent_keys(keyspace, "db0") == 100
    assert hashing.persistent_keys(keyspace, "db1") == 9
    assert hashing.persistent_keys(keyspace, "db3") == 0      # an empty db is absent from INFO keyspace


def test_the_wav_is_fetched_inside_module_34s_container_when_named(monkeypatch):
    # the master returns docker-network volume urls a host run cannot reach
    import asyncio
    import subprocess
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="48044\n", stderr="")

    monkeypatch.setattr(build_steps.subprocess, "run", fake_run)
    ep = settings.load_endpoints({"SEAWEEDFS_FETCH_CONTAINER": "raptor-realtime-audio-0.5"})
    assert asyncio.run(probes._seaweedfs_fetch_size(ep, "7,01ab")) == 48044
    assert calls[0][:3] == ["docker", "exec", "raptor-realtime-audio-0.5"] and "7,01ab" in calls[0]


def test_a_failed_in_container_fetch_raises_with_its_stderr(monkeypatch):
    import asyncio
    import subprocess

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="volume not found")

    monkeypatch.setattr(build_steps.subprocess, "run", fake_run)
    ep = settings.load_endpoints({"SEAWEEDFS_FETCH_CONTAINER": "c"})
    with pytest.raises(RuntimeError, match="volume not found"):
        asyncio.run(probes._seaweedfs_fetch_size(ep, "7,01ab"))


def test_sample_audio_runs_with_only_the_fetch_container(monkeypatch):
    import asyncio

    async def count(_ep, _as_of):
        return 1

    async def fid(_ep, _as_of):
        return "7,01ab"

    async def size(_ep, _fid):
        return 10

    monkeypatch.setattr(probes, "_audio_sample_count", count)
    monkeypatch.setattr(probes, "_audio_sample_fid", fid)
    monkeypatch.setattr(probes, "_seaweedfs_fetch_size", size)
    ep = settings.load_endpoints({"PG_HOST": "h", "SEAWEEDFS_FETCH_CONTAINER": "c"})
    c = asyncio.run(checks.check_sample_audio(ep, snapshot.Baseline(captured=True, audio_count=1)))
    assert c.configured and c.passed and "10 bytes" in c.detail


def test_content_hash_keeps_a_derived_facts_own_dates():
    from app.hashing import _content_hash
    a = {"fact_id": "tf-der-1", "derived": True, "migration_version": 1, "time_start": "2020", "time_end": None}
    b = {**a, "time_start": "2021"}
    assert _content_hash("TemporalFact", a) != _content_hash("TemporalFact", b)


def test_started_utc_carries_the_month():
    # regression: "%Y-%dT..." dropped the month from every report
    r = reporting.RunReport(started=0.0)
    assert r.to_json()["started_utc"] == "1970-01-01T00:00:00Z"


def test_all_freezes_through_baseline_and_backup_only_when_configured():
    import asyncio

    ep = settings.load_endpoints({"NFS_BACKUP_GATEWAY_URL": "http://gw:8013/", "NFS_BACKUP_GATEWAY_INTERNAL_TOKEN": "t"})
    assert ep.freeze_url == "http://gw:8013" and ep.freeze_ttl == 600
    assert asyncio.run(build_steps._freeze(settings.load_endpoints({}), True)) is False


def test_a_failed_freeze_renewal_marks_the_baseline_unfrozen(monkeypatch):
    # regression: one 600 s TTL, never renewed, while the report claimed the freeze held
    import asyncio

    ep = settings.load_endpoints({"NFS_BACKUP_GATEWAY_URL": "http://gw", "NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS": "2"})
    report = reporting.RunReport(started=0.0)
    report.baseline_frozen = True

    async def refuse(_ep, _on):
        return False

    monkeypatch.setattr(build_steps, "_freeze", refuse)

    async def go():
        t = asyncio.create_task(build_steps._keep_frozen(ep, report))
        await asyncio.sleep(1.2)
        t.cancel()

    asyncio.run(go())
    assert report.baseline_frozen is False


def test_audio_count_keeps_rows_the_restored_sweeper_erased_after_the_baseline(monkeypatch):
    # regression: module 34's sweeper stamps erased_at = now() on the restored stack, and the
    # erased_at IS NULL filter then dropped a sample that was live at the baseline
    import asyncio

    import asyncpg
    seen = []

    class _Conn:
        async def fetchval(self, sql, *args):
            seen.append(sql)
            return 1

        async def close(self):
            pass

    async def connect(**kw):
        return _Conn()

    monkeypatch.setattr(asyncpg, "connect", connect)
    asyncio.run(probes._audio_sample_count(settings.load_endpoints({"PG_HOST": "h"}), 100.0))
    assert "erased_at >= to_timestamp($1)" in seen[0]
    assert "created_at <= to_timestamp($1)" in seen[0]      # a recording made after the baseline is not its


def test_tenant_isolation_does_not_sample_name_keyed_entities():
    # regression: two users' identical plain Entity records read as a cross-tenant leak
    assert "Entity" in settings._SHARED_KEY_TYPES and "Chunk" not in settings._SHARED_KEY_TYPES


def test_sample_audio_with_every_sample_swept_is_inconclusive(monkeypatch):
    # regression: count matched, no fid left, check passed with no byte fetched
    import asyncio


    async def count(ep, as_of):
        return 2

    async def nofid(ep, as_of):
        return None

    monkeypatch.setattr(probes, "_audio_sample_count", count)
    monkeypatch.setattr(probes, "_audio_sample_fid", nofid)
    b = snapshot.Baseline()
    b.audio_count, b.captured_at = 2, 1.0
    r = asyncio.run(checks.check_sample_audio(settings.load_endpoints({}), b))
    assert r.passed is False and r.configured is False


def test_sample_audio_with_lost_recordings_fails_even_with_no_sample_to_fetch(monkeypatch):
    # regression: baseline 5, restored 1 and swept since -- the count mismatch was reported SKIP
    import asyncio

    async def count(ep, as_of):
        return 1

    async def nofid(ep, as_of):
        return None

    monkeypatch.setattr(probes, "_audio_sample_count", count)
    monkeypatch.setattr(probes, "_audio_sample_fid", nofid)
    b = snapshot.Baseline(captured=True, audio_count=5, captured_at=1.0)
    ep = settings.load_endpoints({"PG_HOST": "pg", "SEAWEEDFS_MASTER_URL": "http://sw:9333"})
    r = asyncio.run(checks.check_sample_audio(ep, b))
    assert r.configured and not r.passed and "baseline=5 restored=1" in r.detail


def test_a_failed_restore_in_all_skips_verify(monkeypatch, tmp_path):
    # regression: verify ran on the untouched stores and the report recorded a pass and an RTO
    import asyncio

    async def base(_ep):
        return snapshot.Baseline(captured=True)

    called = []

    async def phase_verify(*a, **k):
        called.append(1)

    monkeypatch.setattr(snapshot, "capture_baseline", base)
    monkeypatch.setattr(build_steps, "phase_backup_set", lambda *a: True)
    monkeypatch.setattr(build_steps, "phase_restore", lambda *a: False)
    monkeypatch.setattr(checks, "phase_verify", phase_verify)
    args = rv.parse_args(["all", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    assert asyncio.run(rv.run_async(args)) == 1
    assert called == []


def test_a_check_whose_modules_were_not_restored_is_skipped(monkeypatch):
    # regression: `all -m 06` passed indexes/privacy_audit/sample_audio against untouched stores
    import asyncio

    async def ok(ep, b):
        return reporting.CheckResult(name="x", passed=True)

    for n in ("check_service_health", "check_identity_boundaries", "check_indexes",
              "check_privacy_audit", "check_sample_audio", "check_asset_files"):
        monkeypatch.setattr(checks, n, ok)
    report = reporting.RunReport(started=0.0)
    report.modules = ["06"]
    asyncio.run(checks.phase_verify(settings.load_endpoints({}), snapshot.Baseline(captured=True), report))
    skipped = {c.name for c in report.checks if not c.configured}
    # identity_boundaries runs on its realm half (06); the 24 isolation half is dropped
    assert skipped == {"indexes", "privacy_audit", "sample_audio", "asset_files"}


def test_indexes_runs_on_24_alone_without_its_redis_half(monkeypatch):
    # regression: indexes needed 02 too, so `-m 24` never compared the ArcadeDB digests
    import asyncio
    seen = []

    async def ok(ep, b):
        return reporting.CheckResult(name="x", passed=True, detail="ok")

    async def idx(ep, b):
        seen.append(ep.redis_url)
        return reporting.CheckResult(name="indexes", passed=True, detail="ok")

    for n in ("check_service_health", "check_identity_boundaries", "check_privacy_audit", "check_sample_audio"):
        monkeypatch.setattr(checks, n, ok)
    monkeypatch.setattr(checks, "check_indexes", idx)
    report = reporting.RunReport(started=0.0)
    report.modules = ["24"]
    asyncio.run(checks.phase_verify(settings.load_endpoints({"REDIS_URL": "redis://r"}),
                                    snapshot.Baseline(captured=True), report))
    c = next(c for c in report.checks if c.name == "indexes")
    assert c.configured and seen == [""] and "module 02 not restored" in c.detail


def test_a_standalone_verify_gates_on_what_the_restore_recorded(monkeypatch, tmp_path):
    import asyncio
    import json
    seen = []

    async def pv(ep, b, report):
        seen.append(list(report.modules))
        return True

    monkeypatch.setattr(checks, "phase_verify", pv)
    (tmp_path / "restored-modules.json").write_text(json.dumps({"modules": ["03"], "backups_used": []}))
    args = rv.parse_args(["verify", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    asyncio.run(rv.run_async(args))
    assert seen == [["03"]]


def test_a_failed_restore_clears_an_older_restored_record(monkeypatch, tmp_path):
    # regression: day 1's restored-modules.json let a day-2 verify pass after a failed restore
    import asyncio
    (tmp_path / "restored-modules.json").write_text('["03"]')
    monkeypatch.setattr(build_steps, "phase_restore", lambda *a: False)
    args = rv.parse_args(["restore", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    asyncio.run(rv.run_async(args))
    assert not (tmp_path / "restored-modules.json").exists()


def test_identity_boundaries_drops_its_isolation_half_without_24(monkeypatch):
    import asyncio
    seen = []

    async def ok(ep, b):
        return reporting.CheckResult(name="x", passed=True)

    async def ident(ep, b):
        seen.append(ep.arcade_url)
        return reporting.CheckResult(name="identity_boundaries", passed=True)

    for n in ("check_service_health", "check_indexes", "check_privacy_audit", "check_sample_audio"):
        monkeypatch.setattr(checks, n, ok)
    monkeypatch.setattr(checks, "check_identity_boundaries", ident)
    report = reporting.RunReport(started=0.0)
    report.modules = ["06"]
    asyncio.run(checks.phase_verify(settings.load_endpoints({"ARCADEDB_URL": "http://a"}), snapshot.Baseline(captured=True), report))
    assert seen == [""]


def test_a_new_baseline_clears_the_previous_cycles_restore_record(monkeypatch, tmp_path):
    import asyncio
    (tmp_path / "restored-modules.json").write_text('["03"]')

    async def base(ep, report):
        return snapshot.Baseline(captured=True)

    monkeypatch.setattr(snapshot, "phase_baseline", base)
    args = rv.parse_args(["baseline", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    asyncio.run(rv.run_async(args))
    assert not (tmp_path / "restored-modules.json").exists()


def test_a_blank_only_module_list_is_refused():
    import pytest
    with pytest.raises(SystemExit):
        rv._selected_modules(rv.parse_args(["all", "-m", ",", "--i-am-on-an-isolated-host"]))


def test_the_rto_starts_at_the_restore_not_the_baseline():
    # in a real recovery the backup already exists: baseline and backup are not part of the RTO
    import time
    now = time.time()
    rep = reporting.RunReport(started=now - 1000, baseline_start=now - 1000, restore_start=now - 100)
    rep.phases["verify"] = 5.0
    j = rep.to_json()
    assert 99 <= j["rto_seconds"] <= 102 and 999 <= j["total_seconds"] <= 1002
    rep.restore_start = None       # a verify with no recorded restore: no RTO, the total still is
    j = rep.to_json()
    assert j["rto_seconds"] is None and j["total_seconds"] is not None


def test_a_standalone_verify_takes_the_restore_time_from_the_record(monkeypatch, tmp_path):
    import asyncio
    import json
    seen = []

    async def pv(ep, b, report):
        seen.append((list(report.modules), report.restore_start))
        return True

    monkeypatch.setattr(checks, "phase_verify", pv)
    args = rv.parse_args(["verify", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    (tmp_path / "restored-modules.json").write_text(json.dumps({"modules": ["03"], "restore_started_at": 123.0}))
    asyncio.run(rv.run_async(args))
    (tmp_path / "restored-modules.json").write_text(json.dumps(["03"]))     # an older record
    asyncio.run(rv.run_async(args))
    assert seen == [(["03"], 123.0), ([], None)]       # an older list record is not trusted


def test_a_restore_records_its_start_for_a_later_verify(monkeypatch, tmp_path):
    import asyncio
    import json
    monkeypatch.setattr(build_steps, "phase_restore", lambda *a: True)
    args = rv.parse_args(["restore", "-m", "03", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    asyncio.run(rv.run_async(args))
    rec = json.loads((tmp_path / "restored-modules.json").read_text())
    assert rec["modules"] == ["03"] and rec["restore_started_at"] > 0


def test_an_edge_compares_by_its_ends_keys_not_their_rids():
    # a restore may reassign rids: the same edge must hash the same; a moved end must not
    keys = settings.ISOLATION_KEYS
    a = {"@rid": "#9:1", "@out": "#3:0", "@in": "#4:7", "weight": 2, "_ot": "Source", "_it": "Chunk",
         "_o_version_id": "v1", "_i_chunk_id": "c1", "_o_chunk_id": None, "_i_version_id": "v1"}
    b = {**a, "@rid": "#9:5", "@out": "#3:2", "@in": "#4:1"}
    assert hashing.record_hash(hashing.edge_record(a, keys)) == hashing.record_hash(hashing.edge_record(b, keys))
    moved = {**a, "_i_chunk_id": "c2"}
    assert hashing.record_hash(hashing.edge_record(a, keys)) != hashing.record_hash(hashing.edge_record(moved, keys))
    assert hashing.edge_record(a, keys) == {"weight": 2, "_out": ["Source", "v1"], "_in": ["Chunk", "c1"]}


def test_edge_types_are_digested_beside_the_vertex_types(monkeypatch):
    import asyncio
    pages = {"Source": [{"@rid": "#1:0", "version_id": "v1"}],
             "HAS_CHUNK": [{"@rid": "#9:0", "_ot": "Source", "_it": "Chunk", "_o_version_id": "v1",
                            "_i_chunk_id": "c1"}]}

    class _Resp:
        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            pass

        def json(self):
            return self.body

    class _Http:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def get(self, url):
            return _Resp({"result": ["user_u1", "other"]})

        async def post(self, url, json):
            sql = json["command"]
            if "schema:types" in sql:
                return _Resp({"result": [{"name": "Source"}, {"name": "HAS_CHUNK"}]})
            t = sql.split("FROM `")[1].split("`")[0]
            return _Resp({"result": [] if json["params"] else pages[t]})

    import httpx
    monkeypatch.setattr(httpx, "AsyncClient", _Http)
    ep = settings.load_endpoints({"ARCADEDB_URL": "http://a", "ARCADEDB_PASSWORD": "x"})
    got = asyncio.run(probes._arcade_type_digests(ep))
    assert set(got) == {"user_u1:Source", "user_u1:HAS_CHUNK"}


def test_the_backups_a_restore_used_give_the_rpo(tmp_path):
    # RPO: the oldest archive restored, aged at the restore start; named by build.py's own log line
    import os
    a = tmp_path / "03-postgres-2026-12-24T03-00-00.tar.gz.age"
    b = tmp_path / "06-keycloak-db-2026-12-25T03-00-00.tar.gz.age"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    os.utime(a, (1000.0, 1000.0))
    os.utime(b, (4000.0, 4000.0))
    out = f"[03]\n  → Using backup: {a}\n...\n  → Using backup: {b}\n  → Using backup: {b}\n"
    used = build_steps.backups_used(["other", out], as_of=5000.0)
    assert [u["file"] for u in used] == [a.name, b.name]
    assert [u["age_seconds"] for u in used] == [4000.0, 1000.0]
    rep = reporting.RunReport(started=0.0, backups_used=used)
    assert rep.rpo_seconds == 4000.0 and rep.to_json()["rpo_seconds"] == 4000.0
    gone = build_steps.backups_used([f"Using backup: {tmp_path / 'missing.tar.gz'}"], as_of=5000.0)
    assert gone[0]["age_seconds"] is None and reporting.RunReport(started=0.0, backups_used=gone).rpo_seconds is None


def test_a_failed_archive_check_restores_nothing(monkeypatch, tmp_path, capsys):
    # build.py --check-first checks every archive before restoring any; a failure restores nothing
    import asyncio

    def restore(modules, key, report, log):
        log.append(f"  {build_steps.NOTHING_RESTORED}\n")
        return False
    monkeypatch.setattr(build_steps, "phase_restore", restore)
    args = rv.parse_args(["restore", "-m", "03", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    assert asyncio.run(rv.run_async(args)) == 1
    assert not (tmp_path / "restored-modules.json").exists()
    assert "the stores are untouched" in capsys.readouterr().out


def test_the_restore_checks_and_restores_the_same_archives_in_one_build_py_call(monkeypatch, tmp_path):
    # regression: a separate --check-backups and --restore each picked "the newest" again
    seen = []
    monkeypatch.setattr(build_steps, "_run_build", lambda argv, log: seen.append(argv) or True)
    assert build_steps.phase_restore(["03"], "/k", reporting.RunReport(started=0.0), []) is True
    assert seen == [["--restore", "--check-first", "-m", "03", "--restore-key", "/k"]]


def test_backups_used_reads_a_path_with_a_space(tmp_path):
    import os
    d = tmp_path / "backup archive"
    d.mkdir()
    a = d / "03-postgres-x.tar.gz"
    a.write_bytes(b"x")
    os.utime(a, (1000.0, 1000.0))
    out = f"  → Using backup: {a}\n  → next line\n"
    assert build_steps.backups_used([out], as_of=5000.0)[0]["age_seconds"] == 4000.0


def test_backups_used_reads_a_coloured_using_backup_line(tmp_path):
    # regression: build.py colours its lines even into a pipe; the path kept the reset code
    import os
    a = tmp_path / "03-postgres-x.tar.gz"
    a.write_bytes(b"x")
    os.utime(a, (1000.0, 1000.0))
    used = build_steps.backups_used([f"\x1b[96m  → Using backup: {a}\x1b[0m\n"], as_of=5000.0)
    assert used == [{"file": a.name, "written_at": 1000.0, "age_seconds": 4000.0}]


def test_check_archive_asks_build_py_for_the_selected_modules(monkeypatch):
    seen = []
    monkeypatch.setattr(build_steps, "_run_build", lambda argv, log: seen.append(argv) or True)
    rep = reporting.RunReport(started=0.0)
    monkeypatch.undo()          # the autouse stub
    monkeypatch.setattr(build_steps, "_run_build", lambda argv, log: seen.append(argv) or True)
    assert build_steps.phase_check_archive(["03", "06"], "/k", rep, []) is True
    assert seen == [["--check-backups", "-m", "03,06", "--restore-key", "/k"]]
    assert "check_archive" in rep.phases


def test_the_freeze_is_renewed_while_the_backup_runs(monkeypatch, tmp_path):
    # regression: the renewal stopped before build.py --backup, whose one TTL a long 01 archive outlasts
    import asyncio
    import time

    async def base(_ep):
        return snapshot.Baseline(captured=True)

    calls = []

    async def freeze(ep, on):
        calls.append(("on" if on else "off", time.monotonic()))
        return True

    def backup(*a):
        time.sleep(1.4)               # in a thread: the event loop keeps renewing meanwhile
        return True

    monkeypatch.setattr(snapshot, "capture_baseline", base)
    monkeypatch.setattr(build_steps, "_freeze", freeze)
    monkeypatch.setattr(build_steps, "phase_backup_set", backup)
    monkeypatch.setattr(build_steps, "phase_restore", lambda *a: False)
    monkeypatch.setenv("NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS", "1")
    monkeypatch.setenv("NFS_BACKUP_GATEWAY_URL", "http://g:1")
    args = rv.parse_args(["all", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    asyncio.run(rv.run_async(args))
    ons = [c for c in calls if c[0] == "on"]
    assert len(ons) >= 2 and calls[-1][0] == "off"     # renewed during the backup, then released


def test_pairing_fails_when_one_restored_archive_has_no_write_time():
    import time
    now = time.time()
    base = snapshot.Baseline(captured=True, captured_at=now - 900)
    c = checks.baseline_pairing(base, [{"file": "03-x", "written_at": now - 600}, {"file": "01-y", "written_at": None}],
                                restored=True)
    assert not c.passed and "01-y" in c.detail


def test_a_split_runs_rto_is_restore_plus_verify_not_the_wait_between():
    # regression: rto = now - restore_start counted a day of idle time between restore and verify
    import time
    rep = reporting.RunReport(started=time.time(), restore_start=time.time() - 86400, restore_seconds=1200.0)
    rep.phases["verify"] = 300.0
    assert rep.rto_seconds == 1500.0


def test_a_failed_backup_in_all_skips_restore_and_verify(monkeypatch, tmp_path):
    # regression: round 3 moved backup_failed under an elif `all` never takes; an older archive was restored
    import asyncio

    async def base(_ep):
        return snapshot.Baseline(captured=True)

    calls = []
    monkeypatch.setattr(snapshot, "capture_baseline", base)
    monkeypatch.setattr(build_steps, "phase_backup_set", lambda *a: False)
    monkeypatch.setattr(build_steps, "phase_restore", lambda *a: calls.append("restore") or True)

    async def verify(*a, **k):
        calls.append("verify")
        return True
    monkeypatch.setattr(checks, "phase_verify", verify)
    args = rv.parse_args(["all", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    assert asyncio.run(rv.run_async(args)) == 1
    assert calls == []


def test_a_timed_out_build_keeps_what_it_printed(monkeypatch, tmp_path):
    # regression: the second communicate()'s output was dropped, so the log hid which leg hung
    script = tmp_path / "build.py"
    script.write_text("import sys, time\nprint('\\x1b[96m  → Using backup: /a/03-x.tar.gz\\x1b[0m', flush=True)\n"
                      "time.sleep(30)\n", encoding="utf-8")
    monkeypatch.setattr(settings, "_BUILD_PY", script)
    monkeypatch.setenv("RESTORE_VERIFY_BUILD_TIMEOUT", "1")
    log: list[str] = []
    assert build_steps._run_build(["--restore"], log) is False
    assert any("timed out" in line for line in log)
    assert any("Using backup: /a/03-x.tar.gz" in line and "\x1b" not in line for line in log)


def test_non_utf8_build_output_does_not_kill_the_run(monkeypatch, tmp_path):
    # regression: strict decoding raised UnicodeDecodeError and no report was written
    script = tmp_path / "build.py"
    script.write_text("import sys\nsys.stdout.buffer.write(b'tar: caf\\xe9.bin: error\\n')\n", encoding="utf-8")
    monkeypatch.setattr(settings, "_BUILD_PY", script)
    log: list[str] = []
    assert build_steps._run_build(["--restore"], log) is True
    assert any("caf" in line for line in log)


def test_a_build_that_exits_as_the_timeout_fires_is_not_a_crash(monkeypatch):
    import subprocess

    class _Proc:
        pid = 4242
        returncode = None

        def wait(self, timeout=None):
            return 0
        calls = 0

        def communicate(self, timeout=None):
            _Proc.calls += 1
            if _Proc.calls == 1:
                raise subprocess.TimeoutExpired(["build.py"], 1)
            return "", ""

    def gone(pid, sig):
        raise ProcessLookupError(pid)
    monkeypatch.setattr(build_steps.subprocess, "Popen", lambda cmd, **kw: _Proc())
    monkeypatch.setattr(build_steps.os, "killpg", gone)
    log: list[str] = []
    assert build_steps._run_build(["--backup"], log) is False


def test_a_failure_after_the_freeze_still_lifts_it(monkeypatch, tmp_path):
    # regression: baseline.json failing to write left module 13 refusing writes until the TTL ran out
    import asyncio

    import pytest

    async def base(_ep):
        return snapshot.Baseline(captured=True)

    calls = []

    async def freeze(ep, on):
        calls.append(on)
        return True

    def full_disk(*a):
        raise OSError("No space left on device")

    monkeypatch.setattr(snapshot, "capture_baseline", base)
    monkeypatch.setattr(snapshot, "_save_baseline", full_disk)
    monkeypatch.setattr(build_steps, "_freeze", freeze)
    monkeypatch.setenv("NFS_BACKUP_GATEWAY_URL", "http://g:1")
    args = rv.parse_args(["all", "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
    with pytest.raises(OSError):
        asyncio.run(rv.run_async(args))
    assert calls[0] is True and calls[-1] is False


def test_a_malformed_gateway_url_is_a_refused_freeze_not_a_crash():
    import asyncio
    ep = settings.load_endpoints({"NFS_BACKUP_GATEWAY_URL": "http://gw:80a"})
    assert asyncio.run(build_steps._freeze(ep, True)) is False


def test_a_restore_of_02_lifts_the_freeze_its_snapshot_holds(monkeypatch, tmp_path):
    # regression: 02's RDB held maintenance:write_freeze; the restored gateway refused writes
    import asyncio
    calls = []

    async def freeze(ep, on):
        calls.append(on)
        return True

    used = {"02": "02-redis-standalone-x.tar.gz", "03": "03-postgres-x.tar.gz"}

    def restore(modules, key, report, log):
        report.backups_used = [{"file": used[modules[0]], "written_at": None, "age_seconds": None}]
        return True

    monkeypatch.setattr(build_steps, "_freeze", freeze)
    monkeypatch.setattr(build_steps, "phase_restore", restore)
    monkeypatch.setenv("NFS_BACKUP_GATEWAY_URL", "http://g:1")
    # only a real 02 restore: the disable would otherwise clear a live freeze of another backup
    for m, want in (("02", [False]), ("03", [])):
        calls.clear()
        args = rv.parse_args(["restore", "-m", m, "--i-am-on-an-isolated-host", "--report-dir", str(tmp_path)])
        asyncio.run(rv.run_async(args))
        assert calls == want


def test_an_interrupted_build_is_killed_not_left_running(monkeypatch, tmp_path):
    # regression: build.py runs in its own session, so Ctrl-C never reached it
    import os
    import time
    script = tmp_path / "build.py"
    pidfile = tmp_path / "pid"
    script.write_text(f"import os, time\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\ntime.sleep(30)\n",
                      encoding="utf-8")
    monkeypatch.setattr(settings, "_BUILD_PY", script)
    real = build_steps._wait_build

    def interrupted(proc, timeout, log):
        while not pidfile.exists():
            time.sleep(0.05)
        raise KeyboardInterrupt
    monkeypatch.setattr(build_steps, "_wait_build", interrupted)
    import pytest
    with pytest.raises(KeyboardInterrupt):
        build_steps._run_build(["--restore"], [])
    pid = int(pidfile.read_text())
    for _ in range(40):
        try:
            os.kill(pid, 0)
            if Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z":
                break
        except (ProcessLookupError, FileNotFoundError):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("build.py still running after the interrupt")
    assert not build_steps._RUNNING and real


def test_a_restore_of_01_is_refused_without_tty_less_sudo(monkeypatch):
    # regression: build.py's sudo retry of init-nfs.sh had no tty to prompt on, after the rsync
    from types import SimpleNamespace
    ran = []
    monkeypatch.setattr(build_steps.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(build_steps.subprocess, "run",
                        lambda cmd, **kw: (ran.append((cmd, kw.get("start_new_session"))), SimpleNamespace(returncode=1))[1])
    monkeypatch.setattr(build_steps, "_run_build", lambda *a: (_ for _ in ()).throw(AssertionError("build ran")))
    log: list[str] = []
    rep = reporting.RunReport(started=0.0)
    assert build_steps.phase_restore(["01"], None, rep, log) is False
    assert ran == [(["sudo", "-n", "true"], True)] and any("run as root" in line for line in log)
    monkeypatch.setattr(build_steps, "_run_build", lambda *a: True)
    assert build_steps.phase_restore(["03"], None, rep, []) is True      # 03 alone needs no sudo


def test_sigterm_and_sighup_become_an_interrupt(monkeypatch):
    # regression: a dropped SSH session killed the tool without its finally blocks; build.py ran on
    import signal
    set_ = {}
    monkeypatch.setattr(rv.signal, "signal", lambda sig, h: set_.__setitem__(sig, h))
    rv._interrupt_on_hangup()
    assert set(set_) == {signal.SIGTERM, signal.SIGHUP}
    with pytest.raises(KeyboardInterrupt):
        set_[signal.SIGTERM](signal.SIGTERM, None)


def test_the_renewal_follows_build_pys_shorter_ttl(monkeypatch, tmp_path):
    # regression: build.py re-enabled with a 60 s TTL; the tool renewed every 300 s and writes landed
    (tmp_path / ".env").write_text("X=1\nNFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS=60  # short\n", encoding="utf-8")
    monkeypatch.setattr(settings, "_BUILD_PY", tmp_path / "build.py")
    assert build_steps._build_freeze_ttl() == 60
    (tmp_path / ".env").write_text("NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS=\n", encoding="utf-8")
    assert build_steps._build_freeze_ttl() == 600             # blank: build.py's default, not ours
    (tmp_path / ".env").write_text("# NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS=5\nNFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS=\n"
                                   "NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS=120\n", encoding="utf-8")
    assert build_steps._build_freeze_ttl() == 120             # build.py skips comments and blanks
    (tmp_path / ".env").unlink()
    assert build_steps._build_freeze_ttl() == 600


def test_a_host_without_sudo_refuses_the_01_restore_instead_of_crashing(monkeypatch):
    # regression: FileNotFoundError escaped and the run died with no report
    monkeypatch.setattr(build_steps.os, "geteuid", lambda: 1000)

    def run(*a, **k):
        raise FileNotFoundError("sudo")
    monkeypatch.setattr(build_steps.subprocess, "run", run)
    log: list[str] = []
    assert build_steps._can_sudo_without_a_tty(log) is False
    assert "restore not run" in log[0]


def test_build_py_does_not_inherit_the_tools_endpoints(monkeypatch, tmp_path):
    # regression: KEYCLOAK_URL=http://127.0.0.1:8080 reached keycloak-init through compose; 06 failed
    import subprocess as sp
    script = tmp_path / "build.py"
    script.write_text("import os\nprint(os.environ.get('KEYCLOAK_URL', '-'), os.environ.get('KEEP', '-'))\n")
    monkeypatch.setattr(settings, "_BUILD_PY", script)
    monkeypatch.setenv("KEYCLOAK_URL", "http://127.0.0.1:8080")
    monkeypatch.setenv("KEEP", "yes")
    seen = {}
    real = sp.Popen

    def popen(cmd, **k):
        seen.update(k["env"])
        return real(cmd, **k)
    monkeypatch.setattr(build_steps.subprocess, "Popen", popen)
    log: list[str] = []
    assert build_steps._run_build([], log)
    assert "KEYCLOAK_URL" not in seen and seen["KEEP"] == "yes"


async def _users(_ep):
    return "5:abc"


def test_a_freshly_bootstrapped_realm_fails_identity_boundaries(monkeypatch):
    # regression: the realm UUID is fixed by the realm-import file, so a bootstrap matched it
    import asyncio

    async def uuid(_ep):
        return "u-1"

    async def fresh(_ep):
        return "1:def"
    monkeypatch.setattr(probes, "_keycloak_realm_uuid", uuid)
    monkeypatch.setattr(probes, "_keycloak_users_digest", fresh)
    ep = settings.load_endpoints({"KEYCLOAK_URL": "http://k:1"})
    c = asyncio.run(checks.check_identity_boundaries(ep, snapshot.Baseline(realm_uuid="u-1", keycloak_users="5:abc")))
    assert not c.passed and "users DIFFER (baseline 5, restored 1)" in c.detail
    c = asyncio.run(checks.check_identity_boundaries(ep, snapshot.Baseline(realm_uuid="u-1")))
    assert not c.passed and "unverified" in c.detail


def _asset_ep(**kw):
    return settings.load_endpoints({"PG_HOST": "p", "LAKEFS_URL": "http://l:1", **kw})


def test_asset_files_reads_every_active_asset_back_against_its_checksum(monkeypatch):
    import asyncio
    rows = [("video/a", "c1", "a.mp4", "m1"), ("video/b", "c2", "b.mp4", "m2")]

    async def active(_ep):
        return rows
    seen = []

    async def md5s(_ep, picked):
        seen.append(len(picked))
        return {"ok": len(picked) - 1, "differs": 1, "unreadable": 0, "no_checksum": 0, "no_file": 0, "bytes": 10,
                "failures": ["md5 differs video/b/b.mp4@c2"]}
    monkeypatch.setattr(probes, "_active_assets", active)
    monkeypatch.setattr(probes, "_asset_md5s", md5s)
    base = snapshot.Baseline(assets=probes._assets_key(rows))
    c = asyncio.run(checks.check_asset_files(_asset_ep(), base))
    assert not c.passed and "differs=1" in c.detail and seen == [2]
    c = asyncio.run(checks.check_asset_files(_asset_ep(RESTORE_VERIFY_ASSET_FILES_MAX="1"), base))
    assert seen[-1] == 1 and "(sample)" in c.detail


def test_asset_files_fails_when_the_active_rows_changed(monkeypatch):
    import asyncio

    async def active(_ep):
        return [("video/a", "c1", "a.mp4", "m1")]
    monkeypatch.setattr(probes, "_active_assets", active)
    base = snapshot.Baseline(assets=probes._assets_key([("video/a", "c1", "a.mp4", "m1"), ("x", "c", "x", "m")]))
    c = asyncio.run(checks.check_asset_files(_asset_ep(), base))
    assert not c.passed and "DIFFER (baseline 2, restored 1)" in c.detail


def test_asset_files_skips_without_lakefs():
    import asyncio
    c = asyncio.run(checks.check_asset_files(settings.load_endpoints({"PG_HOST": "p"}), snapshot.Baseline(assets="1:x")))
    assert not c.configured and "LAKEFS_URL not set" in c.detail


def test_a_stopped_build_gets_sigterm_and_a_grace_period_before_sigkill(monkeypatch):
    # regression: an immediate SIGKILL left 01's NFS clients stopped mid-restore
    import signal
    import subprocess
    sent = []

    class _Proc:
        pid = 4242
        interrupt = False

        def communicate(self, timeout=None):
            if self.interrupt:
                raise KeyboardInterrupt
            raise subprocess.TimeoutExpired(["build.py"], timeout)
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: sent.append(sig))
    build_steps._stop_group(_Proc())
    assert sent == [signal.SIGTERM, signal.SIGKILL]
    # a second Ctrl-C during the grace still kills the group, then propagates
    sent.clear()
    p = _Proc()
    p.interrupt = True
    import pytest
    with pytest.raises(KeyboardInterrupt):
        build_steps._stop_group(p)
    assert sent == [signal.SIGTERM, signal.SIGKILL]


def test_a_build_stopped_once_is_not_stopped_again_by_kill_running(monkeypatch):
    # regression: a Ctrl-C in the grace re-raised into kill_running(), which began a second grace
    sent = []

    class _Proc:
        pid = 4242

        def communicate(self, timeout=None):
            raise KeyboardInterrupt
    p = _Proc()
    build_steps._RUNNING.add(p)
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: sent.append(sig))
    import pytest
    with pytest.raises(KeyboardInterrupt):
        build_steps._stop_group(p)
    n = len(sent)
    build_steps.kill_running()
    assert len(sent) == n and p not in build_steps._RUNNING


def test_no_asset_baseline_without_lakefs(monkeypatch):
    import asyncio

    async def boom(_ep):
        raise RuntimeError("relation commit_history does not exist")
    async def no_tables(_ep):
        return {}

    async def no_audio(*_a):
        return 0
    monkeypatch.setattr(probes, "_gdpr_counts", no_tables)
    monkeypatch.setattr(probes, "_audio_sample_count", no_audio)
    monkeypatch.setattr(probes, "_assets_digest", boom)
    base = asyncio.run(snapshot.capture_baseline(settings.load_endpoints({"PG_HOST": "p"})))
    assert base.assets is None and not any("asset_management" in e for e in base.errors)


def test_kill_running_only_signals_while_the_worker_reads_the_pipes(monkeypatch):
    # regression: kill_running's communicate() raced the worker thread's on the same pipes
    import signal
    sent = []

    class _Proc:
        pid = 4242
        polls = 0

        def communicate(self, timeout=None):
            raise AssertionError("the main thread must not read the pipes")

        def poll(self):
            _Proc.polls += 1
            return None if _Proc.polls < 2 else 0
    p = _Proc()
    build_steps._RUNNING.add(p)
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: sent.append(sig))
    monkeypatch.setattr(build_steps.time, "sleep", lambda _s: None)
    build_steps.kill_running()
    assert sent == [signal.SIGTERM] and p not in build_steps._RUNNING


def test_an_interrupted_01_restore_prints_the_stopped_clients(monkeypatch, tmp_path, capsys):
    (tmp_path / ".restore-01-stopped-clients").write_text("raptor-a\nraptor-b\n")
    monkeypatch.setattr(settings, "_BUILD_PY", tmp_path / "build.py")

    class _Proc:
        pid = 1

        def poll(self):
            return 0
    p = _Proc()
    build_steps._RUNNING.add(p)
    build_steps._STARTED[p] = 0.0
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: None)
    build_steps.kill_running()
    assert "docker start raptor-a raptor-b" in capsys.readouterr().out


def test_a_second_ctrl_c_in_kill_running_kills_the_rest_and_still_prints(monkeypatch, tmp_path, capsys):
    import signal
    (tmp_path / ".restore-01-stopped-clients").write_text("raptor-a\n")
    monkeypatch.setattr(settings, "_BUILD_PY", tmp_path / "build.py")
    sent = []

    class _Proc:
        def __init__(self, pid):
            self.pid = pid

        def poll(self):
            raise KeyboardInterrupt
    a, b = _Proc(1), _Proc(2)
    build_steps._RUNNING.update({a, b})
    build_steps._STARTED.update({a: 0.0, b: 0.0})
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: sent.append((pid, sig)))
    import pytest
    with pytest.raises(KeyboardInterrupt):
        build_steps.kill_running()
    assert not build_steps._RUNNING
    assert {p for p, sig in sent if sig == signal.SIGKILL} == {1, 2}
    assert "docker start raptor-a" in capsys.readouterr().out


def test_asset_files_notes_rows_without_a_checksum_or_file_without_failing(monkeypatch):
    import asyncio
    rows = [("a", "v1", "f.mp4", None), ("b", "v2", None, "x")]

    async def active(_ep):
        return rows

    async def md5s(_ep, picked):
        assert ("b", "v2", None, "x") in picked
        return {"ok": 0, "differs": 0, "unreadable": 0, "no_checksum": 1, "no_file": 1, "bytes": 5, "failures": []}
    monkeypatch.setattr(probes, "_active_assets", active)
    monkeypatch.setattr(probes, "_asset_md5s", md5s)
    ep = settings.load_endpoints({"PG_HOST": "p", "LAKEFS_URL": "http://l"})
    base = snapshot.Baseline(assets=probes._assets_key(rows))
    r = asyncio.run(checks.check_asset_files(ep, base))
    assert r.passed and "no_checksum=1 no_file=1" in r.detail


def test_a_stopped_clients_file_older_than_the_build_is_not_reported(monkeypatch, tmp_path, capsys):
    import os
    f = tmp_path / ".restore-01-stopped-clients"
    f.write_text("raptor-old\n")
    os.utime(f, (1000, 1000))
    monkeypatch.setattr(settings, "_BUILD_PY", tmp_path / "build.py")

    class _Proc:
        pid = 1

        def poll(self):
            return 0
    p = _Proc()
    build_steps._RUNNING.add(p)
    build_steps._STARTED[p] = 2000.0
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: None)
    build_steps.kill_running()
    assert "raptor-old" not in capsys.readouterr().out


def test_the_stale_file_check_holds_when_the_worker_reaps_the_build_mid_grace(monkeypatch, tmp_path, capsys):
    # regression: the worker popped the start time first, and a missing one read as 0.0
    import os
    f = tmp_path / ".restore-01-stopped-clients"
    f.write_text("raptor-old\n")
    os.utime(f, (1000, 1000))
    monkeypatch.setattr(settings, "_BUILD_PY", tmp_path / "build.py")

    class _Proc:
        pid = 1

        def poll(self):
            build_steps._STARTED.pop(self, None)    # the worker's finally, racing the grace
            return 0
    p = _Proc()
    build_steps._RUNNING.add(p)
    build_steps._STARTED[p] = 2000.0
    monkeypatch.setattr(build_steps.os, "killpg", lambda pid, sig: None)
    build_steps.kill_running()
    assert "raptor-old" not in capsys.readouterr().out


def test_asset_reads_retry_a_5xx_but_not_a_404(monkeypatch):
    # regression: right after 01's restore SeaweedFS was still loading and lakeFS gave 500s
    import asyncio
    import hashlib

    import httpx
    calls = {"ok.bin": 0, "gone.bin": 0}

    def handler(req):
        name = req.url.params["path"].split("/")[-1]
        calls[name] += 1
        if name == "gone.bin":
            return httpx.Response(404)
        return httpx.Response(500) if calls[name] < 3 else httpx.Response(200, content=b"data")
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def no_sleep(_s):
        return None
    monkeypatch.setattr(probes.asyncio, "sleep", no_sleep)
    ep = settings.load_endpoints({"LAKEFS_URL": "http://l"})
    rows = [("a", "v1", "ok.bin", hashlib.md5(b"data").hexdigest()), ("b", "v2", "gone.bin", "x")]
    res = asyncio.run(probes._asset_md5s(ep, rows))
    assert res["ok"] == 1 and res["unreadable"] == 1 and res["retried"] == 2
    assert calls == {"ok.bin": 3, "gone.bin": 1}


def test_asset_retries_stop_after_files_in_a_row_fail_every_retry(monkeypatch):
    # a broken restore (every read a 500) must not cost ~90 s per asset for every asset
    import asyncio

    import httpx
    calls = []

    def handler(req):
        calls.append(req.url.params["path"])
        return httpx.Response(500)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def no_sleep(_s):
        return None
    monkeypatch.setattr(probes.asyncio, "sleep", no_sleep)
    ep = settings.load_endpoints({"LAKEFS_URL": "http://l"})
    rows = [(f"p{i}", "v", "f.bin", "x") for i in range(10)]
    res = asyncio.run(probes._asset_md5s(ep, rows))
    tries = 1 + len(probes._ASSET_RETRY_DELAYS)
    assert res["unreadable"] == 10
    assert len(calls) == probes._ASSET_RETRY_GIVE_UP * tries + (10 - probes._ASSET_RETRY_GIVE_UP)


def test_asset_reads_stop_at_the_time_budget(monkeypatch):
    # a hung server must not turn the check into a days-long run
    import asyncio
    import hashlib

    import httpx
    clock = [0.0]

    def handler(req):
        clock[0] += 400.0               # each read takes 400 s of the budget
        return httpx.Response(200, content=b"d")
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(probes.time, "monotonic", lambda: clock[0])
    ep = settings.load_endpoints({"LAKEFS_URL": "http://l", "RESTORE_VERIFY_ASSET_FILES_BUDGET": "1000"})
    rows = [(f"p{i}", "v", "f.bin", hashlib.md5(b"d").hexdigest()) for i in range(10)]
    res = asyncio.run(probes._asset_md5s(ep, rows))
    assert res["ok"] == 3 and res["unreadable"] == 0 and res["not_read"] == 7


def test_asset_budget_cuts_a_read_that_trickles_and_keeps_no_file_rows(monkeypatch):
    import asyncio

    import httpx

    async def trickle():
        while True:
            await asyncio.sleep(0.05)
            yield b"x"

    def handler(req):
        return httpx.Response(200, content=trickle())
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    ep = settings.load_endpoints({"LAKEFS_URL": "http://l", "RESTORE_VERIFY_ASSET_FILES_BUDGET": "1"})
    rows = [("p0", "v", "f.bin", "x"), ("p1", "v", "", None), ("p2", "v", "f.bin", "x")]
    res = asyncio.run(asyncio.wait_for(probes._asset_md5s(ep, rows), 10))
    assert res["not_read"] == 2 and res["no_file"] == 1 and res["unreadable"] == 0


def test_asset_retry_skipped_by_the_budget_counts_as_not_read(monkeypatch):
    import asyncio

    import httpx
    clock = [0.0]

    def handler(req):
        clock[0] += 999.0               # the first 500 lands 1 s before the budget ends
        return httpx.Response(500)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(probes.time, "monotonic", lambda: clock[0])
    ep = settings.load_endpoints({"LAKEFS_URL": "http://l", "RESTORE_VERIFY_ASSET_FILES_BUDGET": "1000"})
    res = asyncio.run(probes._asset_md5s(ep, [("p0", "v", "f.bin", "x"), ("p1", "v", "f.bin", "x")]))
    assert res["unreadable"] == 0 and res["not_read"] == 2
