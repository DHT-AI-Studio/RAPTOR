import io
from types import SimpleNamespace

import pytest
from app import __main__ as cli
from app import rehearsal
from app.config import PgEndpoint, load
from app.logs import Log
from app.mapping import Mapping
from app.subjects import Subjects


def test_inventory_command_passes_on_the_shipped_file(capsys):
    assert cli.main(["inventory"]) == 0
    assert "migrate" in capsys.readouterr().out


def test_run_requires_a_mapping():
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["run", "--dry-run"])


def test_a_bad_mapping_exits_1_and_says_why(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SRC_PG_HOST", "127.0.0.1")
    f = tmp_path / "m.csv"
    f.write_text("source_user_id,target_user_id\na,x\nb,x\n")
    assert cli.main(["run", "--mapping", str(f), "--dry-run"]) == 1
    assert "share one tenant" in capsys.readouterr().err


def test_settings_come_from_the_environment_only():
    s = load({"SRC_ARCADEDB_URL": "http://a:2480/", "SRC_ARCADEDB_PASSWORD": "p", "DST_PG_HOST": "db",
              "DST_PG_DB_SUFFIX": "_rh1"})
    assert s.src_arcade.url == "http://a:2480" and s.dst_arcade is None and s.src_pg is None
    assert s.dst_pg.database("personal_db") == "personal_db_rh1"


def test_init_sql_sections_are_split_by_database():
    sql = "CREATE DATABASE a;\n\\connect a\nCREATE TABLE t1 (x int);\n\\connect b\nCREATE TABLE t2 (x int);\n"
    assert rehearsal.init_sections(sql, "a").strip() == "CREATE TABLE t1 (x int);"
    assert rehearsal.init_sections(sql, "c") == ""


async def test_a_rehearsal_never_touches_unsuffixed_databases():
    with pytest.raises(ValueError):
        await rehearsal.create_pg_databases(PgEndpoint("h", 5432, "u", "p", ""))
    with pytest.raises(ValueError):
        await rehearsal.drop_pg_databases(PgEndpoint("h", 5432, "u", "p", ""))


def test_a_second_run_on_the_same_report_directory_is_refused(tmp_path):
    first = cli._hold_run_lock(tmp_path)
    try:
        with pytest.raises(SystemExit, match="another run is in progress"):
            cli._hold_run_lock(tmp_path)
    finally:
        first.close()
    cli._hold_run_lock(tmp_path).close()                   # released with the first run


class _Seen(Exception):
    pass


async def test_reconcile_reads_arcadedb_with_the_configured_timeout(monkeypatch):
    seen = []

    class FakeArcade:
        def __init__(self, _endpoint, timeout=120.0):
            seen.append(timeout)

        async def list_databases(self):
            raise _Seen

        async def close(self):
            pass

    settings = SimpleNamespace(src_arcade="s", dst_arcade="d", http_timeout=7.0)

    async def prologue(_args):
        return settings, Mapping({}, "x"), Subjects(erased=frozenset(), restricted=frozenset()), "r", Log("r", stream=io.StringIO())
    monkeypatch.setattr(cli, "_prologue", prologue)
    monkeypatch.setattr(cli, "Arcade", FakeArcade)
    with pytest.raises(_Seen):
        await cli.cmd_reconcile(cli.parser().parse_args(["reconcile", "--mapping", "m", "--stores", "personal_db"]))
    assert seen == [7.0, 7.0]


def test_lakefs_and_s3_clients_take_the_timeout():
    cfg = {"url": "http://l", "access_key": "a", "secret_key": "b", "repository": "r",
           "s3_url": "http://s", "s3_access_key": "a", "s3_secret_key": "b"}
    lf, s3 = cli._lakefs_clients(cfg, 7.0)
    assert lf._http.timeout.read == 7.0
    assert (s3._s3.meta.config.read_timeout, s3._s3.meta.config.connect_timeout) == (7.0, 7.0)


async def test_the_objects_store_passes_the_configured_timeout_to_both_sides(monkeypatch):
    seen = []

    class Conn:
        async def fetch(self, _sql):
            return []

        async def close(self):
            pass

    async def connect(*_):
        return Conn()

    def clients(cfg, timeout=120.0, task_timeout=1800.0):
        seen.append((cfg, timeout, task_timeout))
        if len(seen) == 2:
            raise _Seen
        return None, None
    monkeypatch.setattr(cli.postgres, "connect", connect)
    monkeypatch.setattr(cli, "_lakefs_clients", clients)
    settings = SimpleNamespace(src_lakefs="src", dst_lakefs="dst", src_pg=None, http_timeout=7.0,
                               lakefs_task_timeout=60.0)
    args = SimpleNamespace(allow_restricted=False, users=None)
    with pytest.raises(_Seen):
        await cli._objects(args, settings, Mapping({}, "x"), Subjects(erased=frozenset(), restricted=frozenset()),
                           Log("r", stream=io.StringIO()), "r", dry_run=False)
    assert seen == [("src", 7.0, 60.0), ("dst", 7.0, 60.0)]


def test_the_rehearsal_guardrails_schema_is_module_23s_own():
    ddl = rehearsal.guardrails_ddl()
    for part in ("CREATE TABLE IF NOT EXISTS moderation_flags", "CREATE TABLE IF NOT EXISTS audit_events",
                 "fk_moderation_flags_event_id"):
        assert part in ddl
