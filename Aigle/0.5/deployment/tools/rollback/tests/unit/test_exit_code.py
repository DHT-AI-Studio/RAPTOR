import rollback
from rollback import _had_failures


def test_no_failures_when_every_entry_is_a_normal_status():
    report = {"arcadedb_personal": {"users": [{"status": "done"}, {"status": "prohibited"},
                                              {"status": "no_data"}]},
              "postgres": {"tables": [{"status": "dry_run"}]}}
    assert not _had_failures(report)


def test_a_failed_user_entry_counts_as_a_failure():
    assert _had_failures({"arcadedb_personal": {"users": [{"status": "done"},
                                                          {"status": "failed", "reason": "x"}]}})


def test_a_stopped_table_counts_as_a_failure():
    assert _had_failures({"postgres": {"tables": [{"status": "stopped"}]}})


def test_a_leg_that_raised_counts_as_a_failure():
    assert _had_failures({"lakefs_objects": {"status": "failed", "reason": "RuntimeError: x"}})


def test_skipped_and_gdpr_statuses_alone_are_not_failures():
    assert not _had_failures({"keycloak_users": {"status": "skipped", "reason": "not set"},
                              "memvid": {"users": [{"status": "blocked"}, {"status": "unresolved"}]}})


def test_a_selection_outside_the_phase_is_refused_not_silently_empty():
    import argparse

    from rollback import _selected
    try:
        _selected(argparse.Namespace(phase="reverse", modules="06"))
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "06" in str(exc) and "reverse" in str(exc)


def test_every_documented_invocation_parses():
    # every usage example must be runnable as written -- the required flags included
    import rollback
    lines = [l.strip() for l in rollback.__doc__.splitlines() if l.strip().startswith("python rollback.py")]
    assert len(lines) >= 2, "the docstring should document invocations"
    for line in lines:
        args = rollback.parse_args(line.split()[2:])
        assert args.mapping and args.i_am_on_an_isolated_host


def test_a_selected_leg_skipped_for_a_missing_variable_is_named():
    # the runbook's own data-step command had no --keycloak-export: 06 skipped, exit 0
    from rollback import STORE_OF, _unconfigured
    report = {STORE_OF["06"]: {"status": "skipped", "reason": "--keycloak-export not given"},
              STORE_OF["04"]: {"status": "no_data"}, STORE_OF["24"]: {"status": "done"}}
    assert _unconfigured(report, {"06", "04", "24"}) == ["06"]


def test_a_memvid_conflict_fails_the_run():
    # regression: a conflicted file left the plan, the check passed and the run exited 0
    from rollback import _had_failures
    assert _had_failures({"memvid": {"users": [{"store": "memvid", "status": "done", "conflicts": ["x"]}]}})
    assert not _had_failures({"memvid": {"users": [{"store": "memvid", "status": "done", "conflicts": []}]}})


def test_a_dry_run_with_a_selected_store_unconfigured_exits_1(monkeypatch, tmp_path):
    # regression: the dry run went green without --keycloak-export; the real run then wrote
    # 24/03/04 into v0.4 and only afterwards exited 1 on the skipped store
    import asyncio

    import rollback
    from app import verify
    from app.mapping import Mapping
    from app.subjects import Subjects

    async def inputs(args):
        return object(), Mapping({}, "x"), Subjects()

    async def legs(args, settings, mapping, subjects, selected, report, report_dir, run_id):
        report[rollback.STORE_OF["06"]] = {"status": "skipped", "reason": "--keycloak-export is not set"}
        report[rollback.STORE_OF["24"]] = {"status": "dry_run"}
        return verify.VerifyReport([verify.StoreCheck("arcadedb_personal", False, "dry run", configured=False)])

    monkeypatch.setattr(rollback, "_load_inputs", inputs)
    monkeypatch.setattr(rollback, "_run_legs", legs)
    monkeypatch.setattr(rollback, "_selected", lambda args: {"06", "24"})
    args = rollback.parse_args(["all", "--dry-run", "--mapping", "m.csv", "--i-am-on-an-isolated-host",
                                "--report-dir", str(tmp_path)])
    assert asyncio.run(rollback.run_async(args)) == 1


def test_mapping_and_identity_mapping_are_one_required_choice():
    import pytest
    import rollback
    for argv in (["all", "--i-am-on-an-isolated-host"],
                 ["all", "--mapping", "m.csv", "--identity-mapping", "--i-am-on-an-isolated-host"]):
        with pytest.raises(SystemExit):
            rollback.parse_args(argv)
    assert rollback.parse_args(["all", "--identity-mapping", "--i-am-on-an-isolated-host"]).identity_mapping


def _identity_env(monkeypatch, tmp_path, v04_accounts):
    import json

    import rollback
    from app import config as config_mod
    (tmp_path / "dhtsolution-users-0.json").write_text(json.dumps({"realm": "dhtsolution", "users": [
        {"id": "u1"}, {"id": "u2"}, {"id": "svc", "serviceAccountClientId": "x"}]}))
    settings = config_mod.load({"DST_KEYCLOAK_URL": "http://kc04"})

    class FakeRealm:
        def __init__(self, *a, **k):
            pass

        async def list_accounts(self):
            return v04_accounts

        async def close(self):
            pass
    monkeypatch.setattr(rollback.replay_keycloak, "Realm", FakeRealm)
    args = rollback.parse_args(["all", "--identity-mapping", "--keycloak-export", str(tmp_path),
                                "--i-am-on-an-isolated-host"])
    return rollback, args, settings


def _subjects(**kw):
    from app.subjects import Subjects
    return Subjects(**kw)


def test_identity_mapping_maps_each_exported_user_onto_itself(monkeypatch, tmp_path):
    import asyncio
    rollback, args, settings = _identity_env(monkeypatch, tmp_path, [
        {"id": "u1"}, {"id": "svc04", "serviceAccountClientId": "y"}])
    m = asyncio.run(rollback._identity_mapping(args, settings, _subjects()))
    assert m.pairs == {"u1": "u1", "u2": "u2"} and m.source_for_target("u2") == "u2"
    assert m.sha256.startswith("identity:")


def test_identity_mapping_refuses_a_v04_account_v05_does_not_have(monkeypatch, tmp_path):
    import asyncio

    import pytest
    rollback, args, settings = _identity_env(monkeypatch, tmp_path, [{"id": "u1"}, {"id": "other"}])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(rollback._identity_mapping(args, settings, _subjects()))
    assert "--mapping" in str(exc.value)


def test_identity_mapping_needs_the_export_and_the_v04_realm(monkeypatch, tmp_path):
    import asyncio

    import pytest
    rollback, args, settings = _identity_env(monkeypatch, tmp_path, [])
    args.keycloak_export = None
    with pytest.raises(SystemExit, match="--keycloak-export"):
        asyncio.run(rollback._identity_mapping(args, settings, _subjects()))
    from app import config as config_mod
    args.keycloak_export = str(tmp_path)
    with pytest.raises(SystemExit, match="DST_KEYCLOAK_URL"):
        asyncio.run(rollback._identity_mapping(args, config_mod.load({}), _subjects()))


def test_identity_mapping_also_maps_gdpr_subjects_gone_from_the_export(monkeypatch, tmp_path):
    import asyncio
    rollback, args, settings = _identity_env(monkeypatch, tmp_path, [])
    m = asyncio.run(rollback._identity_mapping(args, settings, _subjects(erased=frozenset({"gone"}))))
    assert m.source_for_target("gone") == "gone"


def test_identity_mapping_refuses_an_unreadable_or_missing_export(monkeypatch, tmp_path):
    import asyncio

    import pytest
    rollback, args, settings = _identity_env(monkeypatch, tmp_path, [])
    args.keycloak_export = str(tmp_path / "nope.json")
    with pytest.raises(SystemExit, match="cannot read the export"):
        asyncio.run(rollback._identity_mapping(args, settings, _subjects()))


def test_identity_mapping_refuses_a_v04_arcadedb_user_database_of_nobody_on_v05(monkeypatch, tmp_path):
    import asyncio

    import pytest
    from app import config as config_mod
    rollback, args, _ = _identity_env(monkeypatch, tmp_path, [])
    settings = config_mod.load({"DST_KEYCLOAK_URL": "http://kc04", "DST_ARCADEDB_URL": "http://a04:2480"})

    class FakeArcade:
        def __init__(self, *a, **k):
            pass

        async def list_databases(self):
            return ["user_u1", "user_old04", "system"]

        async def close(self):
            pass
    monkeypatch.setattr(rollback, "Arcade", FakeArcade)
    with pytest.raises(SystemExit, match="ArcadeDB"):
        asyncio.run(rollback._identity_mapping(args, settings, _subjects()))


def test_identity_mapping_refuses_a_v05_user_database_nobody_maps(monkeypatch, tmp_path):
    import asyncio

    import pytest
    from app import config as config_mod
    rollback, args, _ = _identity_env(monkeypatch, tmp_path, [])
    settings = config_mod.load({"DST_KEYCLOAK_URL": "http://kc04", "SRC_ARCADEDB_URL": "http://a05:2480"})

    class FakeArcade:
        def __init__(self, *a, **k):
            pass

        async def list_databases(self):
            return ["user_u1", "user_u2", "user_deleted_by_admin"]

        async def close(self):
            pass
    monkeypatch.setattr(rollback, "Arcade", FakeArcade)
    with pytest.raises(SystemExit, match="v0.5's ArcadeDB"):
        asyncio.run(rollback._identity_mapping(args, settings, _subjects()))


def test_identity_mapping_maps_objection_and_ccpa_subjects(monkeypatch, tmp_path):
    import asyncio
    rollback, args, settings = _identity_env(monkeypatch, tmp_path, [])
    m = asyncio.run(rollback._identity_mapping(args, settings, _subjects(
        objections=frozenset({("obj", "marketing")}), ccpa=frozenset({("cc", "opt_out")}))))
    assert m.source_for_target("obj") == "obj" and m.source_for_target("cc") == "cc"


def test_run_ids_in_the_same_second_and_pid_differ(monkeypatch):
    # regression: in a container the pid is always 1, so a dry run and the real run could share a report
    monkeypatch.setattr(rollback.os, "getpid", lambda: 1)
    frozen = rollback.time.gmtime(0)
    monkeypatch.setattr(rollback.time, "gmtime", lambda: frozen)
    assert len({rollback._run_id() for _ in range(20)}) > 1
