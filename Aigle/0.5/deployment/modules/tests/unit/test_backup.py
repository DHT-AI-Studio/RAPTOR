"""Check build.py's VIE01-369 write-freeze-coordinated --backup command,
without invoking Docker or a real module 13/gateway."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch, tmp_path):
    source = Path(__file__).resolve().parents[2] / "build.py"
    path = tmp_path / "build.py"
    path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / ".env").write_text("RAPTOR_VERSION=unit-test\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("raptor_test_builder_backup", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_backup_module_01_clears_the_gateway_url_for_its_own_call(builder, monkeypatch):
    """01's own nfs-freeze-archive.sh has its own built-in maintenance-mode toggle (for its
    independent, cron-scheduled use) -- backup_module() must clear NFS_BACKUP_GATEWAY_URL for
    just this one exec so 01's script takes its own no-op branch instead of double-toggling
    the freeze backup_all() is already holding."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)

        class Result:
            returncode = 0
            stderr = stdout = ""

        return Result()

    monkeypatch.setattr(builder.subprocess, "run", fake_run)
    assert builder.backup_module(builder.MODULE_BY_ID["01"], builder.Logger(None)) is True
    assert calls == [[
        "docker", "exec", "-e", "NFS_BACKUP_GATEWAY_URL=",
        "raptor-nfs-backup-unit-test", "/scripts/nfs-freeze-archive.sh",
    ]]


def test_backup_module_triggers_the_right_sidecar(builder, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)

        class Result:
            returncode = 0
            stderr = stdout = ""

        return Result()

    monkeypatch.setattr(builder.subprocess, "run", fake_run)
    assert builder.backup_module(builder.MODULE_BY_ID["24"], builder.Logger(None)) is True
    assert calls == [["docker", "exec", "raptor-arcadedb-backup-unit-test", "backup"]]


def test_backup_module_reports_a_clear_error_for_an_unconfigured_module(builder):
    logged = []
    log = builder.Logger(None)
    log.error = lambda msg: logged.append(msg)
    assert builder.backup_module(builder.MODULE_BY_ID["09"], log) is False
    assert logged and "no backup mechanism" in logged[0]


def test_backup_module_surfaces_a_failed_trigger(builder, monkeypatch):
    def fake_run(cmd, **kwargs):
        class Result:
            returncode = 1
            stderr = "boom"
            stdout = ""

        return Result()

    monkeypatch.setattr(builder.subprocess, "run", fake_run)
    assert builder.backup_module(builder.MODULE_BY_ID["02"], builder.Logger(None)) is False


@pytest.mark.parametrize("module_ids, expect_freeze", [
    (["02"], False), (["06"], False), (["02", "06"], False),
    (["03"], True), (["24"], True), (["01"], True), (["02", "24"], True),
])
def test_backup_all_holds_the_write_freeze_only_for_triangle_members(builder, monkeypatch, module_ids, expect_freeze):
    maintenance_calls = []

    def fake_maintenance(path, _log, **kwargs):
        maintenance_calls.append(path)
        return True

    monkeypatch.setattr(builder, "_maintenance_request", fake_maintenance)
    monkeypatch.setattr(builder, "backup_module", lambda _m, _log: True)

    modules = [builder.MODULE_BY_ID[i] for i in module_ids]
    assert builder.backup_all(modules, builder.Logger(None)) is True
    if expect_freeze:
        assert maintenance_calls == ["/admin/maintenance/enable", "/admin/maintenance/disable"]
    else:
        assert maintenance_calls == []


def test_backup_all_still_restores_writes_after_a_failed_trigger(builder, monkeypatch):
    """The write-freeze teardown (disable maintenance) must run even when a backup trigger
    fails partway through -- it's in a finally block for exactly this reason."""
    maintenance_calls = []
    monkeypatch.setattr(builder, "_maintenance_request", lambda path, _log, **kw: maintenance_calls.append(path) or True)
    monkeypatch.setattr(builder, "backup_module", lambda _m, _log: False)   # every trigger "fails"

    ok = builder.backup_all([builder.MODULE_BY_ID["03"], builder.MODULE_BY_ID["24"]], builder.Logger(None))
    assert ok is False
    assert maintenance_calls == ["/admin/maintenance/enable", "/admin/maintenance/disable"]


def test_maintenance_request_is_a_noop_when_gateway_url_is_unset(builder):
    """No NFS_BACKUP_GATEWAY_URL in the env file this fixture writes -- must warn and return
    False without ever attempting a network call."""
    assert builder._maintenance_request("/admin/maintenance/enable", builder.Logger(None)) is False


def test_the_freeze_uses_the_published_port_when_01s_gateway_name_does_not_resolve(builder, tmp_path):
    # regression: the host could not resolve raptor-api-gateway; every --backup ran unfrozen
    (tmp_path / ".env").write_text("PORT_API_GATEWAY=18012\nGATEWAY_BIND_ADDR=\n", encoding="utf-8")
    assert builder._host_reachable_gateway("http://no-such-host.invalid:8012") == "http://127.0.0.1:18012"
    assert builder._host_reachable_gateway("http://localhost:8012") == "http://localhost:8012"
    # the docker name never goes to host DNS: a wildcard record would take the token elsewhere
    assert builder._host_reachable_gateway("http://raptor-api-gateway:8012") == "http://127.0.0.1:18012"
    (tmp_path / ".env").write_text("PORT_API_GATEWAY=8012\nGATEWAY_BIND_ADDR=fd00::5\n", encoding="utf-8")
    assert builder._host_reachable_gateway("http://raptor-api-gateway:8012") == "http://[fd00::5]:8012"
    (tmp_path / ".env").write_text("PORT_API_GATEWAY=8012\nGATEWAY_BIND_ADDR=[::1]\n", encoding="utf-8")
    assert builder._host_reachable_gateway("http://raptor-api-gateway:8012") == "http://[::1]:8012"
    (tmp_path / ".env").write_text("PORT_API_GATEWAY=8012\nGATEWAY_BIND_ADDR=[::]\n", encoding="utf-8")
    assert builder._host_reachable_gateway("http://raptor-api-gateway:8012") == "http://127.0.0.1:8012"


class _FakePg:
    """Databases as a set; _psql statements applied to it, so a test sees the end state."""

    def __init__(self, builder, monkeypatch, dbs, *, restore_rc=0, fail_rename_to=None):
        self.dbs, self.log, self.vias = set(dbs), [], []
        self.restore_rc, self.fail_rename_to = restore_rc, fail_rename_to

        def psql(container, *sql, db="postgres"):
            self.vias.append(db)
            for q in sql:
                self.log.append(q)
                if m := re.match(r'ALTER DATABASE "(.+)" RENAME TO "(.+)"', q):
                    if m.group(2) == self.fail_rename_to or m.group(1) not in self.dbs:
                        return False
                    self.dbs.discard(m.group(1))
                    self.dbs.add(m.group(2))
                elif m := re.match(r'DROP DATABASE IF EXISTS "(.+)" WITH', q):
                    self.dbs.discard(m.group(1))
                elif m := re.match(r'CREATE DATABASE "(.+)" TEMPLATE', q):
                    self.dbs.add(m.group(1))
            return True

        def run(cmd, **k):
            self.log.append("pg_restore " + cmd[-1] if "pg_restore" in " ".join(cmd) else " ".join(cmd))
            return type("R", (), {"returncode": self.restore_rc if "pg_restore" in " ".join(cmd) else 0,
                                  "stdout": "", "stderr": ""})()
        monkeypatch.setattr(builder, "_psql", psql)
        monkeypatch.setattr(builder, "_pg_has_db", lambda c, d: d in self.dbs)
        monkeypatch.setattr(builder.subprocess, "run", run)
        monkeypatch.setattr(builder.time, "sleep", lambda s: None)


class _Log:
    def __init__(self):
        self.errors = []

    def step(self, m): pass
    def ok(self, m): pass
    def warning(self, m): self.errors.append(m)
    def error(self, m): self.errors.append(m)


_LOG = _Log()


def test_each_postgres_database_is_restored_into_a_recreated_one(builder, monkeypatch, tmp_path):
    # regression: --clean could not drop lakeFS's partitioned kv table; 03's restore failed
    (tmp_path / "dumps").mkdir()
    (tmp_path / "dumps" / "asset_management.dump").write_bytes(b"x")
    pg = _FakePg(builder, monkeypatch, {"asset_management"})
    assert builder._restore_postgres_multi("pg", tmp_path / "dumps", _LOG)
    restore = pg.log.index("pg_restore asset_management__restoring")
    aside = pg.log.index('ALTER DATABASE "asset_management" RENAME TO "asset_management__old"')
    assert restore < aside and pg.dbs == {"asset_management"}    # the live one moves only after a good restore


def test_a_failed_pg_restore_leaves_the_live_database(builder, monkeypatch):
    pg = _FakePg(builder, monkeypatch, {"mlflow"}, restore_rc=1)
    assert not builder._restore_db("pg", "mlflow", _LOG)
    assert pg.dbs == {"mlflow"} and not any("RENAME" in q for q in pg.log)
    assert not builder._restore_db("pg", "x';id;'", _LOG)


def test_a_swap_that_cannot_rename_the_restored_copy_in_puts_the_live_one_back(builder, monkeypatch):
    # regression: the live database was dropped first; a failed rename left it missing
    pg = _FakePg(builder, monkeypatch, {"gateway"}, fail_rename_to="gateway")
    pg.fail_rename_to = None
    real = builder._psql

    def once(container, *sql, db="postgres"):          # the restored copy's rename in fails
        if any('"gateway__restoring" RENAME TO "gateway"' in q for q in sql):
            return False
        return real(container, *sql, db=db)
    monkeypatch.setattr(builder, "_psql", once)
    assert not builder._restore_db("pg", "gateway", _LOG)
    assert pg.dbs == {"gateway"}


def test_a_leftover_old_copy_stops_the_restore(builder, monkeypatch):
    pg = _FakePg(builder, monkeypatch, {"mlflow", "mlflow__old"})
    assert not builder._restore_db("pg", "mlflow", _LOG)
    assert pg.dbs == {"mlflow", "mlflow__old"}


def test_the_postgres_database_is_swapped_from_template1(builder, monkeypatch):
    # regression: a session connected to postgres could not drop it; the swap always failed
    pg = _FakePg(builder, monkeypatch, {"postgres"})
    assert builder._restore_db("pg", "postgres", _LOG)
    assert set(pg.vias) == {"template1"} and pg.dbs == {"postgres"}
    pg = _FakePg(builder, monkeypatch, {"keycloak-db"})
    assert builder._restore_db("pg", "keycloak-db", _LOG)    # a hyphen is a valid name


def test_the_rollback_follows_what_was_moved_not_a_failing_lookup(builder, monkeypatch):
    # regression: _pg_has_db(old) failed with the rename, so the restored copy was dropped and
    # the live data sat only in __old
    pg = _FakePg(builder, monkeypatch, {"asset_management"})
    real = builder._psql
    calls = {"n": 0}

    def flaky(container, *sql, db="postgres"):
        if any('"asset_management__restoring" RENAME TO "asset_management"' in q for q in sql):
            return False
        return real(container, *sql, db=db)
    monkeypatch.setattr(builder, "_psql", flaky)

    def has(c, d):
        calls["n"] += 1
        return d in pg.dbs and calls["n"] <= 2           # every lookup after the move fails
    monkeypatch.setattr(builder, "_pg_has_db", has)
    assert not builder._restore_db("pg", "asset_management", _LOG)
    assert pg.dbs == {"asset_management"}
    assert any("ALLOW_CONNECTIONS true" in q for q in pg.log)


def test_a_restored_database_left_refusing_connections_fails_the_restore(builder, monkeypatch):
    # regression: the closing ALLOW_CONNECTIONS true was ignored; clients met a closed database
    _FakePg(builder, monkeypatch, {"gateway"})
    real = builder._psql
    monkeypatch.setattr(builder, "_psql", lambda c, *sql, db="postgres": False
                        if any('"gateway" WITH ALLOW_CONNECTIONS true' in q for q in sql) else real(c, *sql, db=db))
    log = _Log()
    assert not builder._restore_db("pg", "gateway", log)
    assert "REFUSES connections" in log.errors[-1]


def _fake_docker(calls):
    import subprocess as sp

    def run(cmd, **kw):
        calls.append(cmd)
        out = ""
        if cmd[:2] == ["docker", "ps"]:
            out = "a\nb\n"
        elif cmd[:2] == ["docker", "inspect"]:
            out = "/seaweed nfsvol other\n/plain localvol\n/elsewhere farvol\n"
        elif cmd[:3] == ["docker", "volume", "inspect"]:
            out = ("localvol <no value> <no value>\nnfsvol nfs addr=10.0.0.1,nfsvers=4,port=2049\n"
                   "other <no value> <no value>\nfarvol nfs addr=10.0.0.9,nfsvers=4,port=2049\n")
        return sp.CompletedProcess(cmd, 0, stdout=out, stderr="")
    return run


def test_nfs_clients_are_the_running_containers_with_an_nfs_volume(builder, monkeypatch):
    calls = []
    monkeypatch.setattr(builder.subprocess, "run", _fake_docker(calls))
    # another stack's NFS server is not ours to stop
    assert builder._nfs_client_containers("10.0.0.1", "2049") == ["seaweed"]


def test_restoring_01_stops_its_nfs_clients_first_and_starts_them_last(builder, monkeypatch, tmp_path):
    # regression: only 01 was stopped; SeaweedFS kept serving its old needle index over the new tree
    order = []
    monkeypatch.setattr(builder.shutil, "which", lambda _n: "/usr/bin/rsync")
    monkeypatch.setattr(builder, "_read_env_var", lambda *_a: str(tmp_path / "nfs"))
    monkeypatch.setattr(builder, "_read_env_var_resolved",
                        lambda k, d="": {"NFS_SERVER": "10.0.0.1", "PORT_NFS": "2049"}.get(k, d))
    monkeypatch.setattr(builder, "stop_module", lambda *a, **k: order.append("stop 01") or True)
    monkeypatch.setattr(builder, "run_module", lambda *a, **k: order.append("start 01") or True)
    (tmp_path / "x" / "seaweedfs").mkdir(parents=True)
    spec = builder.RestoreSpec(kind="host_path", backup_prefix="01-nfs-", host_dest_env_var="NFS_BASE_PATH")

    class _Log:
        def __getattr__(self, _n):
            return lambda *a, **k: None

    def track(cmd):
        if cmd[:2] in (["docker", "stop"], ["docker", "start"]):
            order.append(f"{cmd[1]} clients")
    monkeypatch.setattr(builder.subprocess, "run",
                        lambda cmd, **kw: (track(cmd), _fake_docker([])(cmd, **kw))[1])
    from types import SimpleNamespace
    assert builder._restore_host_path(SimpleNamespace(id="01", name="01-nfs-server"), spec, tmp_path / "x", _Log())
    assert order == ["stop clients", "stop 01", "start 01", "start clients"]


def test_an_interrupted_01_restore_restarts_nothing_and_names_the_recovery(builder, monkeypatch, tmp_path):
    # a client started on a 01 that is not back hangs in NFS I/O: the operator gets the order
    from types import SimpleNamespace
    order = []

    def run(cmd, **kw):
        if cmd[:1] == ["rsync"]:
            raise KeyboardInterrupt
        if cmd[:2] in (["docker", "stop"], ["docker", "start"]):
            order.append(f"{cmd[1]} clients")
        return _fake_docker([])(cmd, **kw)
    monkeypatch.setattr(builder.subprocess, "run", run)
    monkeypatch.setattr(builder.shutil, "which", lambda _n: "/usr/bin/rsync")
    monkeypatch.setattr(builder, "_read_env_var", lambda *_a: str(tmp_path / "nfs"))
    monkeypatch.setattr(builder, "_read_env_var_resolved",
                        lambda k, d="": {"NFS_SERVER": "10.0.0.1", "PORT_NFS": "2049"}.get(k, d))
    monkeypatch.setattr(builder, "stop_module", lambda *a, **k: order.append("stop 01") or True)
    monkeypatch.setattr(builder, "run_module", lambda *a, **k: order.append("start 01") or True)
    (tmp_path / "x" / "seaweedfs").mkdir(parents=True)
    spec = builder.RestoreSpec(kind="host_path", backup_prefix="01-nfs-", host_dest_env_var="NFS_BASE_PATH")

    errors = []

    class _Log:
        def error(self, m):
            errors.append(m)

        def __getattr__(self, _n):
            return lambda *a, **k: None
    with pytest.raises(KeyboardInterrupt):
        builder._restore_host_path(SimpleNamespace(id="01", name="01-nfs-server"), spec, tmp_path / "x", _Log())
    assert order == ["stop clients", "stop 01"]
    assert any("build.py -m 01" in e and "docker start seaweed" in e for e in errors)


def _host_path_setup(builder, monkeypatch, tmp_path, run):
    from types import SimpleNamespace
    monkeypatch.setattr(builder.subprocess, "run", run)
    monkeypatch.setattr(builder.shutil, "which", lambda _n: "/usr/bin/rsync")
    monkeypatch.setattr(builder, "_read_env_var", lambda *_a: str(tmp_path / "nfs"))
    monkeypatch.setattr(builder, "_read_env_var_resolved",
                        lambda k, d="": {"NFS_SERVER": "10.0.0.1", "PORT_NFS": "2049"}.get(k, d))
    monkeypatch.setattr(builder, "stop_module", lambda *a, **k: True)
    monkeypatch.setattr(builder, "run_module", lambda *a, **k: True)
    monkeypatch.setattr(builder.time, "sleep", lambda _s: None)
    (tmp_path / "x" / "seaweedfs").mkdir(parents=True)
    spec = builder.RestoreSpec(kind="host_path", backup_prefix="01-nfs-", host_dest_env_var="NFS_BASE_PATH")

    class _Log:
        def __getattr__(self, _n):
            return lambda *a, **k: None
    return SimpleNamespace(id="01", name="01-nfs-server"), spec, _Log()


def test_an_interrupt_while_stopping_the_nfs_clients_names_them(builder, monkeypatch, tmp_path):
    starts = []

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "stop"]:
            raise SystemExit(143)
        if cmd[:2] == ["docker", "start"]:
            starts.append(cmd)
        return _fake_docker([])(cmd, **kw)
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, run)
    with pytest.raises(SystemExit):
        builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert not starts


def test_a_client_start_that_races_nfsd_is_retried(builder, monkeypatch, tmp_path):
    import subprocess as sp
    tries = []

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "start"]:
            tries.append(cmd)
            return sp.CompletedProcess(cmd, 1 if len(tries) < 3 else 0, stdout="", stderr="")
        return _fake_docker([])(cmd, **kw)
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, run)
    assert builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert len(tries) == 3


def test_clients_stay_stopped_when_01_is_not_healthy(builder, monkeypatch, tmp_path):
    starts = []

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "start"]:
            starts.append(cmd)
        return _fake_docker([])(cmd, **kw)
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, run)
    module.health_containers = ["raptor-nfs-server"]
    monkeypatch.setattr(builder, "_wait_for_healthy", lambda *a, **k: False)
    assert not builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert not starts


def test_the_stopped_clients_are_recorded_until_they_run_again(builder, monkeypatch, tmp_path):
    def run(cmd, **kw):
        if cmd[:1] == ["rsync"]:
            raise KeyboardInterrupt
        return _fake_docker([])(cmd, **kw)
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, run)
    with pytest.raises(KeyboardInterrupt):
        builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert builder.STOPPED_CLIENTS_FILE.read_text().split() == ["seaweed"]
    monkeypatch.setattr(builder.subprocess, "run", _fake_docker([]))
    assert builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert not builder.STOPPED_CLIENTS_FILE.exists()


def _leftover_docker(starts, state):
    import subprocess as sp
    base = _fake_docker([])

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "ps"]:
            return sp.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["docker", "inspect"] and "{{.State.Running}}" in cmd[3]:
            out = "".join(f"/{n} {state[n]}\n" for n in cmd[4:] if n in state)
            return sp.CompletedProcess(cmd, 0 if all(n in state for n in cmd[4:]) else 1, stdout=out, stderr="")
        if cmd[:2] == ["docker", "inspect"]:
            return base(cmd, **kw) if "seaweed" in cmd or "plain" in cmd else sp.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["docker", "start"]:
            starts.append(cmd[2:])
        return base(cmd, **kw)
    return run


def test_a_rerun_after_an_interrupted_restore_restarts_the_clients_it_left_stopped(builder, monkeypatch, tmp_path):
    # regression: the retry found no running NFS clients and reported success with them stopped;
    # only names still stopped and still on this 01 are taken from the file
    starts = []
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path,
                                         _leftover_docker(starts, {"seaweed": "false", "plain": "false",
                                                                   "up": "true"}))
    builder.STOPPED_CLIENTS_FILE.write_text("seaweed\nplain\nup\ngone\n")
    assert builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert starts == [["seaweed"]] and not builder.STOPPED_CLIENTS_FILE.exists()


def test_a_stale_stopped_clients_file_is_dropped_and_starts_nothing(builder, monkeypatch, tmp_path):
    # recovered by hand: every name runs again -- a container stopped on purpose later is not ours
    starts = []
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path,
                                         _leftover_docker(starts, {"up": "true"}))
    builder.STOPPED_CLIENTS_FILE.write_text("up\ngone\n")
    assert builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert not starts and not builder.STOPPED_CLIENTS_FILE.exists()


def test_an_unresolved_nfs_server_refuses_the_01_restore_before_stopping_anything(builder, monkeypatch, tmp_path):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return _fake_docker([])(cmd, **kw)
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, run)
    monkeypatch.setattr(builder, "_read_env_var_resolved", lambda k, d="": "${HOST_IP}" if k == "NFS_SERVER" else d)
    assert not builder._restore_host_path(module, spec, tmp_path / "x", log)
    assert not any(c[:2] == ["docker", "stop"] for c in calls)


def test_tar_through_streams_age_into_tar_and_needs_both_to_succeed(builder, tmp_path):
    # regression: a restore wrote the whole decrypted tar.gz first -- twice 01's size on disk
    import shutil as sh
    import subprocess as sp
    if not (sh.which("age") and sh.which("age-keygen")):
        pytest.skip("age not installed")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    (src / "f.txt").write_text("hello")
    sp.run(["tar", "-czf", str(tmp_path / "t.tar.gz"), "-C", str(src), "."], check=True)
    sp.run(["age-keygen", "-o", str(tmp_path / "k.txt")], check=True, capture_output=True)
    pub = next(ln.split()[-1] for ln in (tmp_path / "k.txt").read_text().splitlines() if "public key" in ln)
    sp.run(["age", "-r", pub, "-o", str(tmp_path / "t.age"), str(tmp_path / "t.tar.gz")], check=True)
    assert builder._tar_through(tmp_path / "t.age", tmp_path / "k.txt", ["-xz", "-C", str(out), "-f"]) == (True, "")
    assert (out / "f.txt").read_text() == "hello"
    assert not any(p.name.endswith(".tar.gz") for p in out.rglob("*"))
    (tmp_path / "cut.age").write_bytes((tmp_path / "t.age").read_bytes()[:-20])
    ok, err = builder._tar_through(tmp_path / "cut.age", tmp_path / "k.txt", ["-tz", "-f"])
    assert not ok and err.startswith("age:")


def test_01_is_extracted_only_after_its_nfs_clients_are_stopped(builder, monkeypatch, tmp_path):
    # regression: an extract's page-cache burst while the clients wrote over loopback NFS
    # deadlocked nfsd in reclaim (seen live)
    order = []

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "stop"]:
            order.append("stop clients")
        return _fake_docker([])(cmd, **kw)
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, run)
    x = tmp_path / "late"
    x.mkdir()

    def extract():
        order.append("extract")
        (x / "seaweedfs").mkdir()
        return True
    monkeypatch.setattr(builder, "stop_module", lambda *a, **k: order.append("stop 01") or True)
    assert builder._restore_host_path(module, spec, x, log, extract=extract)
    assert order[:2] == ["stop clients", "extract"] and order.index("stop 01") > 1


def test_a_failed_01_extract_starts_the_clients_again_and_leaves_01_up(builder, monkeypatch, tmp_path):
    starts, stopped01 = [], []

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "start"]:
            starts.append(cmd[2:])
        return _fake_docker([])(cmd, **kw)
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, run)
    monkeypatch.setattr(builder, "stop_module", lambda *a, **k: stopped01.append(1) or True)
    assert not builder._restore_host_path(module, spec, tmp_path / "empty", log, extract=lambda: False)
    assert starts == [["seaweed"]] and not stopped01 and not builder.STOPPED_CLIENTS_FILE.exists()


def test_a_client_started_during_the_01_extract_is_stopped_and_started_with_the_rest(builder, monkeypatch, tmp_path):
    stops, starts = [], []
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, _fake_docker([]))
    found = iter([["seaweed"], ["seaweed", "late-gw"]])
    monkeypatch.setattr(builder, "_nfs_client_containers", lambda *a, **k: next(found))
    base = builder.subprocess.run

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "stop"]:
            stops.append(cmd[2:])
        if cmd[:2] == ["docker", "start"]:
            starts.append(cmd[2:])
        return base(cmd, **kw)
    monkeypatch.setattr(builder.subprocess, "run", run)
    x = tmp_path / "late"
    x.mkdir()
    assert builder._restore_host_path(module, spec, x, log,
                                      extract=lambda: (x / "seaweedfs").mkdir() or True)
    assert stops == [["seaweed"], ["seaweed", "late-gw"]] and starts == [["late-gw", "seaweed"]]


def test_a_client_restarted_during_the_01_extract_is_stopped_again(builder, monkeypatch, tmp_path):
    # regression: the re-scan skipped names already listed, so a restarted one ran under the rsync
    stops = []
    module, spec, log = _host_path_setup(builder, monkeypatch, tmp_path, _fake_docker([]))
    found = iter([["seaweed"], ["seaweed"]])
    monkeypatch.setattr(builder, "_nfs_client_containers", lambda *a, **k: next(found))
    base = builder.subprocess.run

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "stop"]:
            stops.append(cmd[2:])
        return base(cmd, **kw)
    monkeypatch.setattr(builder.subprocess, "run", run)
    x = tmp_path / "late"
    x.mkdir()
    assert builder._restore_host_path(module, spec, x, log, extract=lambda: (x / "seaweedfs").mkdir() or True)
    assert stops == [["seaweed"], ["seaweed"]]

