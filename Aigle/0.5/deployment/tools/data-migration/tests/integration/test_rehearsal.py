"""The migration, end to end, on the scrubbed rehearsal dataset (see conftest.py and app/rehearsal.py)."""
from __future__ import annotations

import asyncio
import io
import json
import os

import asyncpg
import pytest
from app import __main__ as cli
from app.arcade import Arcade
from app.logs import Log
from app.mapping import db_name_for
from app.personal_db import UserMigration, id_hash, m25_provisioner
from app.postgres import _event_id
from app.rehearsal import HOSTILE

pytestmark = pytest.mark.asyncio


async def run(*argv: str) -> int:
    ns = cli.parser().parse_args(list(argv))
    return await (cli.cmd_run if ns.command == "run" else cli.cmd_reconcile)(ns)


def report(ds, mode: str) -> dict:
    newest = max(ds.reports.glob(f"*.{mode}.json"), key=lambda p: p.stat().st_mtime_ns)
    return json.loads(newest.read_text(encoding="utf-8"))


def users(rep: dict) -> dict[str, dict]:
    return {u["source_user"].split("-src-")[1]: u for u in rep["personal_db"]["users"]}


def tables(rep: dict) -> dict[str, dict]:
    return {t["store"].split(".")[1]: t for t in rep["postgres"]}


async def pg_rows(endpoint, database: str, sql: str, *args) -> list[dict]:
    conn = await asyncpg.connect(host=endpoint.host, port=endpoint.port, user=endpoint.user,
                                 password=endpoint.password, database=endpoint.database(database))
    try:
        return [dict(r) for r in await conn.fetch(sql, *args)]
    finally:
        await conn.close()


async def test_dry_run_plans_every_case_and_writes_nothing(dataset):
    ds = dataset
    assert await run(*ds.args("run", "--dry-run")) == 2        # erin is unresolved
    rep = report(ds, "dry_run")
    assert rep["personal_db"]["unresolved_databases"] == [db_name_for(ds.users.src("erin"))]
    u = users(rep)
    assert (u["carol"]["status"], u["dave"]["status"]) == ("prohibited", "blocked")
    alice = u["alice"]["types"]
    assert alice["Chunk"]["excluded"] == {"expired": 2, "no_key": 1} and alice["Chunk"]["migrated"] == 4
    assert alice["Entity"]["excluded"] == {"expired": 1}                 # e2: only the expired source mentions it
    assert alice["TemporalJob"]["excluded"] == {"expired": 1, "foreign_owner": 1}
    assert alice["TemporalJobSegment"]["excluded"] == {"expired": 1, "foreign_owner": 1}   # with their jobs
    assert alice["RELATION"]["migrated"] == 2 and alice["RELATION"]["excluded"] == {"expired": 1}
    assert alice["CO_OCCURS_WITH"]["excluded"] == {"duplicate": 1}
    assert alice["GROUP_OF_IDENTITY"]["excluded"] == {"endpoint_not_migrated": 1}
    t = tables(rep)
    assert t["gdpr_access_log"]["excluded"] == {"expired": 1}
    assert t["gdpr_consent_history"]["stopped_users"] == {ds.users.src("erin"): 1}
    assert t["personal_index_events"]["excluded"] == {"erased": 1, "restricted": 1}
    assert (t["benchmark_schemas"]["migrated"], t["benchmark_schemas"]["excluded"]) == (2, {"erased": 1})
    assert t["benchmark_schemas"]["stopped_users"] == {ds.users.src("erin"): 1}
    assert t["benchmark_runs"]["migrated"] == 4          # alice x2, bob's on alice's schema, the unowned run
    assert t["benchmark_runs"]["excluded"] == {"parent_not_migrated": 2, "expired": 1, "erased": 1, "restricted": 1}
    assert (t["gdpr_legal_holds"]["migrated"], t["gdpr_legal_holds"]["excluded"]) == (2, {})
    assert t["moderation_flags"]["migrated"] == 2       # alice's flagged, bob's removed (1000 days < 1095)
    assert t["moderation_flags"]["excluded"] == {"expired": 1, "erased": 1, "restricted": 1}
    # nothing written
    client = Arcade(ds.arcade)
    try:
        assert not [d for d in await client.list_databases() if d.startswith(f"user_rh{ds.tag}_dst_")]
    finally:
        await client.close()
    assert await pg_rows(ds.dst_pg, "privacy_compliance", "SELECT to_regclass('raptor_migration.ledger') AS t") \
        == [{"t": None}]


async def test_run_then_reconcile_matches_and_rewrites_owners(dataset):
    ds = dataset
    assert await run(*ds.args("run")) == 2                     # unresolved erin and her held-back rows
    u = users(report(ds, "run"))
    assert u["alice"]["status"] == u["bob"]["status"] == "done"
    assert await run(*ds.args("reconcile")) == 0
    rec = report(ds, "reconcile")
    assert all(x["match"] for x in rec["personal_db"]) and all(x["match"] for x in rec["postgres"])
    assert all(not x["access"]["failures"] and x["access"]["checks"] for x in rec["personal_db"])

    client = Arcade(ds.arcade)
    dst = db_name_for(ds.users.dst("alice"))
    try:
        jobs = await client.query(dst, "SELECT job_key, branch_id FROM TemporalJob")
        assert jobs == [{"job_key": "j1", "branch_id": ds.users.dst("alice")}]
        claim = await client.query(dst, "SELECT FROM MigrationLedger WHERE ledger_key = 'claim'")
        assert claim[0]["source_user_hash"] == id_hash(ds.users.src("alice")) and claim[0]["completed_at"]
        assert ds.users.src("alice") not in json.dumps(claim) and ds.users.dst("alice") not in json.dumps(claim)
        rel = await client.query(dst, "SELECT relation FROM RELATION ORDER BY relation")
        assert [r["relation"] for r in rel] == ["knows", "works_with"]
        ident = await client.query(dst, "SELECT name, identity_status, out('HAS_PROFILE_FACE').face_id AS avatar "
                                        "FROM Identity WHERE identity_id = 'i1'")
        assert ident == [{"name": "男主角", "identity_status": "active", "avatar": ["kt1"]}]
    finally:
        await client.close()

    a, c = ds.users.src("alice"), ds.users.src("carol")
    jobs = await pg_rows(ds.dst_pg, "privacy_compliance", "SELECT user_id, type, download_urls FROM gdpr_erasure_jobs")
    assert {(j["user_id"], j["type"], j["download_urls"]) for j in jobs} == {(c, "erasure", None),
                                                                             (ds.users.dst("alice"), "export", None)}
    access = await pg_rows(ds.dst_pg, "privacy_compliance", "SELECT user_id, accessor_id FROM gdpr_access_log")
    assert {"user_id": c, "accessor_id": c} in access          # erased: original id, never mapped
    events = await pg_rows(ds.dst_pg, "personal_db", "SELECT event_id, user_id, asset_path, version_id "
                                                     "FROM personal_index_events")
    assert {e["user_id"] for e in events} == {ds.users.dst("alice"), ds.users.dst("bob")}
    assert all(e["event_id"] == _event_id(e, e["user_id"]) for e in events)
    audit = await pg_rows(ds.dst_pg, "personal_db", "SELECT user_id, database FROM personal_db_audit WHERE user_id = $1",
                          ds.users.dst("alice"))
    assert audit == [{"user_id": ds.users.dst("alice"), "database": db_name_for(ds.users.dst("alice"))}]
    assert a not in {e["user_id"] for e in events}
    runs = await pg_rows(ds.dst_pg, "benchmark", "SELECT r.branch_id, s.name, s.owner_id FROM benchmark_runs r "
                                                 "JOIN benchmark_schemas s ON s.id = r.schema_id")
    assert sorted((r["branch_id"] or "", r["name"]) for r in runs) == sorted(
        [(ds.users.dst("alice"), "schema alice"), (ds.users.dst("alice"), "schema shared"),
         (ds.users.dst("bob"), "schema alice"), ("", "schema shared")])
    assert {r["owner_id"] for r in runs} == {ds.users.dst("alice"), None}
    holds = await pg_rows(ds.dst_pg, "privacy_compliance",
                          "SELECT user_id, reason, released_at IS NULL AS open FROM gdpr_legal_holds ORDER BY id")
    assert {(h["user_id"], h["open"]) for h in holds} == {(ds.users.dst("alice"), True), (ds.users.dst("bob"), False)}
    assert next(h["reason"] for h in holds if h["open"]) == HOSTILE
    flags = await pg_rows(ds.dst_pg, "guardrails", "SELECT branch_id, status, event_id FROM moderation_flags")
    assert sorted((f["branch_id"], f["status"]) for f in flags) == [(ds.users.dst("alice"), "flagged"),
                                                                    (ds.users.dst("bob"), "removed")]
    assert all(f["event_id"] is None for f in flags)    # the v0.4 audit event is not in the target


async def test_rerun_duplicates_nothing(dataset):
    ds = dataset
    await run(*ds.args("run"))
    await run(*ds.args("run"))
    u = users(report(ds, "run"))
    assert u["alice"]["status"] == "already_completed"
    assert all(t["migrated"] == 0 and not t["conflicts"] for t in report(ds, "run")["postgres"])
    await run(*ds.args("run", "--resync"))
    rep = report(ds, "run")
    alice = users(rep)["alice"]
    assert alice["status"] == "done"
    assert sum(t["migrated"] for t in alice["types"].values()) == 0
    assert sum(t["unchanged"] for t in alice["types"].values()) == 43
    assert await run(*ds.args("reconcile")) == 0


async def test_the_v05_backfill_survives_a_resync_and_reconciles(dataset):
    """TMP-3's temporal_backfill runs on v0.5 after the migration and rewrites a fact's dates (keeping the
    originals in time_*_raw). A later `run --resync` must not write the v0.4 strings back over it, and
    reconcile must still match.

    With MIGRATION_IT_BACKFILL (a Module 25 checkout's python and directory, "python:dir") the real
    backfill runs on the target database; otherwise an UPDATE writes what it writes for "2011" / "null"."""
    ds = dataset
    assert await run(*ds.args("run", "--users", ds.users.src("alice"))) == 0
    client = Arcade(ds.arcade)
    dst = db_name_for(ds.users.dst("alice"))
    try:
        if os.environ.get("MIGRATION_IT_BACKFILL"):
            python, m25 = os.environ["MIGRATION_IT_BACKFILL"].split(":", 1)
            proc = await asyncio.create_subprocess_exec(
                python, "-m", "app.services.temporal_backfill", "--branch", ds.users.dst("alice"), cwd=m25,
                env={**os.environ, "PD_ARCADEDB_URL": ds.arcade.url, "PD_ARCADEDB_USER": ds.arcade.user,
                     "PD_ARCADEDB_PASSWORD": ds.arcade.password},
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            out, _ = await proc.communicate()
            assert proc.returncode == 0, out.decode()[-2000:]
        else:
            await client.command(dst, "UPDATE TemporalFact SET time_start_raw = time_start, time_end_raw = time_end, "
                                      "time_start = '2011-01-01T00:00:00+00:00', time_end = NULL, s_state = 'range', "
                                      "s_lo = 1293840000000, s_hi = 1325375999999, precision = 'year', "
                                      "migration_version = 'rehearsal', normalizer_version = 'rehearsal' "
                                      "WHERE fact_id = 'f1'")
        before = (await client.query(dst, "SELECT time_start, time_start_raw, migration_version FROM TemporalFact "
                                          "WHERE fact_id = 'f1'"))[0]
        assert before["time_start_raw"] == "2011" and before["migration_version"]       # backfilled
        assert before["time_start"] != "2011"
        assert await run(*ds.args("reconcile", "--users", ds.users.src("alice"))) == 0
        assert await run(*ds.args("run", "--resync", "--users", ds.users.src("alice"))) == 0
        facts = users(report(ds, "run"))["alice"]["types"]["TemporalFact"]
        assert (facts["migrated"], facts["unchanged"]) == (0, 1)      # f1 only: f2's source has expired
        after = (await client.query(dst, "SELECT time_start, time_start_raw, migration_version FROM TemporalFact "
                                         "WHERE fact_id = 'f1'"))[0]
        assert after == before                                       # not written back to "2011"
        assert await run(*ds.args("reconcile", "--users", ds.users.src("alice"))) == 0
        # a change outside the dates is still caught
        await client.command(dst, "UPDATE TemporalFact SET status = 'retracted' WHERE fact_id = 'f1'")
        assert await run(*ds.args("reconcile", "--users", ds.users.src("alice"))) != 0
    finally:
        await client.close()


async def test_an_interrupted_run_resumes(dataset, monkeypatch):
    ds = dataset
    calls = {"n": 0}
    real = Arcade.script

    async def flaky(self, db, statements, params):
        calls["n"] += 1
        if calls["n"] == 4:
            raise ConnectionError("simulated network failure")
        return await real(self, db, statements, params)

    monkeypatch.setattr(Arcade, "script", flaky)
    await run(*ds.args("run", "--batch", "2", "--users", ds.users.src("alice")))
    first = users(report(ds, "run"))["alice"]
    assert first["status"] == "failed" and "simulated" in first["reason"]
    monkeypatch.setattr(Arcade, "script", real)
    assert await run(*ds.args("run", "--batch", "2", "--users", ds.users.src("alice"))) == 0
    second = users(report(ds, "run"))["alice"]
    assert second["status"] == "done"
    assert sum(t["unchanged"] for t in second["types"].values()) > 0       # the pages before the failure
    assert await run(*ds.args("reconcile", "--users", ds.users.src("alice"))) == 0


async def test_a_partial_run_finds_parents_an_earlier_run_migrated(dataset):
    ds = dataset
    # a pilot leaves the other users' rows for later: that is not a failure
    assert await run(*ds.args("run", "--stores", "postgres", "--users", ds.users.src("alice"))) == 0
    assert await run(*ds.args("run", "--stores", "postgres", "--users", ds.users.src("bob"))) == 0
    runs = tables(report(ds, "run"))["benchmark_runs"]
    # bob's run on alice's schema: the schema is not in bob's run, but the ledger says it was migrated
    assert runs["excluded"] == {"parent_not_migrated": 1}          # bob's run on carol's (erased) schema
    rows = await pg_rows(ds.dst_pg, "benchmark", "SELECT s.name FROM benchmark_runs r JOIN benchmark_schemas s "
                                                 "ON s.id = r.schema_id WHERE r.branch_id = $1", ds.users.dst("bob"))
    assert rows == [{"name": "schema alice"}]


async def test_reconcile_catches_a_changed_target(dataset):
    ds = dataset
    await run(*ds.args("run"))
    client = Arcade(ds.arcade)
    dst = db_name_for(ds.users.dst("alice"))
    try:
        await client.command(dst, "UPDATE Chunk SET text = 'edited' WHERE chunk_id = 'ca1'")
        await client.command(dst, "DELETE FROM RELATION WHERE relation = 'knows'")
    finally:
        await client.close()
    assert await run(*ds.args("reconcile")) == 2
    alice = next(u for u in report(ds, "reconcile")["personal_db"] if u["source_user"] == ds.users.src("alice"))
    assert alice["types"]["Chunk"]["missing_in_target"] == 1 and alice["types"]["Chunk"]["unexpected_in_target"] == 1
    assert alice["types"]["Chunk"]["unexpected_examples"] == ["ca1"]
    assert alice["types"]["RELATION"]["missing_in_target"] == 1
    # --resync puts the record back; an edge removed after migration is not re-created (see README)
    await run(*ds.args("run", "--resync", "--users", ds.users.src("alice")))
    await run(*ds.args("reconcile", "--users", ds.users.src("alice")))
    alice = report(ds, "reconcile")["personal_db"][0]
    assert alice["types"]["Chunk"]["missing_in_target"] == 0
    assert alice["types"]["RELATION"]["missing_in_target"] == 1


async def test_a_target_holding_other_data_is_refused(dataset):
    ds = dataset
    client = Arcade(ds.arcade)
    await m25_provisioner(os.environ["DST_PERSONAL_DB_URL"])(ds.users.dst("alice"))
    dst = db_name_for(ds.users.dst("alice"))
    try:
        await client.command(dst, "INSERT INTO Chunk SET chunk_id = 'already-on-v05', text = 'new'")
    finally:
        await client.close()
    job = (await pg_rows(ds.src_pg, "privacy_compliance", "SELECT * FROM gdpr_erasure_jobs WHERE type = 'erasure'"))[0]
    conn = await asyncpg.connect(host=ds.dst_pg.host, port=ds.dst_pg.port, user=ds.dst_pg.user,
                                 password=ds.dst_pg.password, database=ds.dst_pg.database("privacy_compliance"))
    try:
        await conn.execute("INSERT INTO gdpr_erasure_jobs (job_id, user_id, requested_by, status, notes) "
                           "VALUES ($1, 'someone', 'x', 'pending', 'v0.5 row')", job["job_id"])
    finally:
        await conn.close()
    await run(*ds.args("run"))
    rep = report(ds, "run")
    alice = users(rep)["alice"]
    assert alice["status"] == "stopped" and "did not write" in alice["reason"]
    assert users(rep)["bob"]["status"] == "done"
    jobs = tables(rep)["gdpr_erasure_jobs"]
    assert len(jobs["conflicts"]) == 1 and "not written by the migration" in jobs["conflicts"][0]
    kept = await pg_rows(ds.dst_pg, "privacy_compliance", "SELECT notes FROM gdpr_erasure_jobs WHERE job_id = $1",
                         job["job_id"])
    assert kept == [{"notes": "v0.5 row"}]                    # never overwritten


async def test_logs_hold_no_content_secrets_or_user_ids(dataset):
    ds = dataset
    await run(*ds.args("run", "--dry-run"))
    await run(*ds.args("run"))
    await run(*ds.args("reconcile"))
    logs = "".join(p.read_text(encoding="utf-8") for p in ds.reports.glob("*.log.jsonl"))
    assert logs.count("\n") > 10
    for needle in (ds.arcade.password or "\0", ds.src_pg.password or "\0", ds.users.src("alice"), ds.users.dst("alice"),
                   "男主角", "COMMIT; --", "X-Amz-Signature", "a chunk without its id"):
        assert needle not in logs, needle
    for line in logs.splitlines():
        json.loads(line)


async def test_a_source_without_the_later_gdpr_tables_still_migrates(dataset):
    """The v0.4 host (2026-10-29) never applied 006/008: no consent history, restriction or objection
    log, and here also no retention policies and an erasure-jobs table from before exports."""
    ds = dataset
    conn = await asyncpg.connect(host=ds.src_pg.host, port=ds.src_pg.port, user=ds.src_pg.user,
                                 password=ds.src_pg.password, database=ds.src_pg.database("privacy_compliance"))
    try:
        for table in ("gdpr_consent_history", "gdpr_restriction_log", "gdpr_objection_log", "gdpr_retention_policies"):
            await conn.execute(f'DROP TABLE "{table}" CASCADE')
        await conn.execute("DELETE FROM gdpr_erasure_jobs WHERE type <> 'erasure'")
        await conn.execute("ALTER TABLE gdpr_erasure_jobs DROP COLUMN type")
    finally:
        await conn.close()
    assert await run(*ds.args("run", "--dry-run")) == 2                  # erin is still unmapped
    rep = report(ds, "dry_run")
    assert rep["gdpr_tables_missing_in_source"] == ["gdpr_erasure_jobs.type", "gdpr_restriction_log"]
    u = users(rep)
    assert (u["carol"]["status"], u["dave"]["status"]) == ("prohibited", "dry_run")   # nobody restricted now
    t = tables(rep)
    assert t["gdpr_consent_history"]["status"] == "no_data"
    assert t["gdpr_access_log"]["excluded"] == {}                       # no retention policy to apply
    assert all(x["status"] in ("dry_run", "no_data") for x in rep["postgres"])


async def test_a_user_left_out_by_decision_lets_the_run_succeed(dataset):
    """erin is unresolved in the dataset. Listed with no target and a note, every store leaves her data out
    as `by_decision` and nothing is unresolved any more. (The run still exits 2 here: the dataset also maps an
    erased user and a restricted one on purpose. On the copy of the v0.4 host, with no such users, the dry
    run was ok.)"""
    ds = dataset
    left_out = ds.mapping.parent / "mapping_left_out.csv"
    body = ds.users.mapping_csv().replace("source_user_id,target_user_id", "source_user_id,target_user_id,note")
    body = "\n".join(line + "," if line and not line.startswith("source_user_id") else line for line in body.split("\n"))
    left_out.write_text(body + f"{ds.users.src('erin')},,test data\n")
    args = [a if a != str(ds.mapping) else str(left_out) for a in ds.args("run", "--dry-run")]
    await run(*args)
    rep = report(ds, "dry_run")
    u = users(rep)
    assert "erin" not in u and (u["carol"]["status"], u["dave"]["status"]) == ("prohibited", "blocked")
    assert rep["excluded_by_decision"] == {ds.users.src("erin"): "test data"}
    assert rep["personal_db"]["unresolved_databases"] == []
    assert rep["personal_db"]["excluded_databases"] == {db_name_for(ds.users.src("erin")): "test data"}
    t = tables(rep)
    assert t["gdpr_consent_history"]["stopped_users"] == {} and t["gdpr_consent_history"]["excluded"] == {"by_decision": 1}
    assert t["benchmark_schemas"]["excluded"] == {"erased": 1, "by_decision": 1}


async def test_the_gd3_access_log_placeholder_is_skipped_only_while_empty(dataset):
    """The v0.4 host still has GD-3's gdpr_access_log placeholder (id, user_id, action, timestamp), which
    007_gdpr_access_log.sql replaces on v0.5 -- found in the dry run on a copy of the host."""
    ds = dataset
    conn = await asyncpg.connect(host=ds.src_pg.host, port=ds.src_pg.port, user=ds.src_pg.user,
                                 password=ds.src_pg.password, database=ds.src_pg.database("privacy_compliance"))
    try:
        await conn.execute("DROP TABLE gdpr_access_log")
        await conn.execute("CREATE TABLE gdpr_access_log (id BIGSERIAL PRIMARY KEY, user_id VARCHAR(255), "
                           "action VARCHAR(100), timestamp TIMESTAMPTZ DEFAULT now())")
        await run(*ds.args("run", "--dry-run", "--stores", "postgres"))
        log = tables(report(ds, "dry_run"))["gdpr_access_log"]
        assert (log["status"], log["reason"]) == ("no_data", "empty placeholder in the source (never written)")
        await conn.execute("INSERT INTO gdpr_access_log (user_id, action) VALUES ($1, 'read')", ds.users.src("alice"))
        await run(*ds.args("run", "--dry-run", "--stores", "postgres"))
        log = tables(report(ds, "dry_run"))["gdpr_access_log"]
        assert log["status"] == "stopped" and "placeholder" in log["reason"]
    finally:
        await conn.close()


async def test_without_the_erasure_jobs_table_nothing_is_migrated(dataset):
    ds = dataset
    conn = await asyncpg.connect(host=ds.src_pg.host, port=ds.src_pg.port, user=ds.src_pg.user,
                                 password=ds.src_pg.password, database=ds.src_pg.database("privacy_compliance"))
    try:
        await conn.execute("DROP TABLE gdpr_erasure_jobs")
    finally:
        await conn.close()
    with pytest.raises(RuntimeError, match="cannot tell who asked to be erased"):
        await run(*ds.args("run", "--dry-run"))


class _Racer(UserMigration):
    """Holds the first claim until every racer has passed the target's checks, so the race is not left to timing."""
    def __init__(self, *args, arrived, racers, **kw):
        super().__init__(*args, **kw)
        self.arrived, self.racers = arrived, racers

    async def _take_claim(self):
        self.arrived.append(self.run_id)
        while len(self.arrived) < self.racers:
            await asyncio.sleep(0.01)
        await super()._take_claim()


async def test_two_runs_racing_for_one_target_database_only_one_fills_it(dataset):
    ds = dataset
    src, dst = Arcade(ds.arcade), Arcade(ds.arcade)
    target = ds.users.dst("alice")
    provision = m25_provisioner(os.environ["MIGRATION_IT_PERSONAL_DB_URL"])
    await provision(target)
    arrived: list[str] = []
    try:
        racers = [_Racer(src, dst, ds.users.src(u), target, log=Log(f"r-{u}", stream=io.StringIO()), run_id=f"r-{u}",
                         dry_run=False, arrived=arrived, racers=2) for u in ("alice", "bob")]
        results = await asyncio.gather(*(m.run() for m in racers))
        assert len(arrived) == 2                                  # both passed the checks: a real race
        assert sorted(r.status for r in results) == ["done", "stopped"]
        winner = next(r for r in results if r.status == "done")
        loser = next(r for r in results if r.status == "stopped")
        assert "another run claimed" in loser.reason
        assert sum(t.migrated for t in winner.types.values()) > 0
        assert not any(t.migrated for t in loser.types.values())
        db = db_name_for(target)
        claim = await dst.query(db, "SELECT source_user_hash, completed_at FROM MigrationLedger WHERE ledger_key = 'claim'")
        assert len(claim) == 1 and claim[0]["source_user_hash"] == id_hash(winner.source_user) and claim[0]["completed_at"]
    finally:
        await src.close()
        await dst.close()
