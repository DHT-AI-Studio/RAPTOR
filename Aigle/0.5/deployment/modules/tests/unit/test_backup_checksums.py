"""build.py's backup checksums (SHA256SUMS-<prefix>) and --check-backups, without Docker."""

import importlib.util
import os
import sys
import tarfile
import time
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch, tmp_path):
    source = Path(__file__).resolve().parents[2] / "build.py"
    path = tmp_path / "build.py"
    path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / ".env").write_text("RAPTOR_VERSION=unit-test\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("raptor_test_builder_sums", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


class _Log:
    def __init__(self):
        self.lines = []

    def __getattr__(self, level):
        return lambda msg: self.lines.append((level, msg))


def _archive(d: Path, name: str, age: float = 3600) -> Path:
    src = d / "payload.txt"
    src.write_text("data")
    f = d / name
    with tarfile.open(f, "w:gz") as t:
        t.add(src, arcname="payload.txt")
    src.unlink()
    os.utime(f, (time.time() - age, time.time() - age))
    return f


def test_seal_records_settled_archives_per_sidecar_and_drops_gone_ones(builder, tmp_path):
    d = tmp_path / "archive"
    d.mkdir()
    old = _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    fresh = _archive(d, "03-postgres-2026-12-25T03-00-00.tar.gz", age=10)    # may still be being written
    other = _archive(d, "06-keycloak-db-2026-12-24T03-00-00.tar.gz")
    (d / "notes.txt").write_text("x")
    assert builder.seal_backups(d, ["03-postgres-"], _Log()) == 1
    assert set(builder.read_sums(d)) == {old.name}            # 06 is not in the prefixes asked for
    assert (d / "SHA256SUMS-03-postgres").exists() and not (d / "SHA256SUMS-06-keycloak-db").exists()
    assert builder.seal_backups(d, ["03-postgres-", "06-keycloak-db-"], _Log(), settle=0) == 2
    assert set(builder.read_sums(d)) == {old.name, fresh.name, other.name}     # merged across files
    old.unlink()
    builder.seal_backups(d, ["03-postgres-"], _Log())
    assert old.name not in builder.read_sums(d)
    # never picked up as an archive itself
    assert builder._find_latest_backup(d, "03-postgres-") == fresh


def test_the_sidecar_script_writes_what_build_py_reads(builder, tmp_path):
    # common/backup/backup-seal.sh runs in offen's busybox and 01's bash; build.py must read its output
    import shutil
    import subprocess
    if not (shutil.which("sh") and shutil.which("flock") and shutil.which("sha256sum")):
        pytest.skip("sh / flock / sha256sum not on this host")
    script = Path(__file__).resolve().parents[2] / "common" / "backup" / "backup-seal.sh"
    d = tmp_path / "archive"
    d.mkdir()
    a = _archive(d, "24-arcadedb-2026-12-24T03-00-00.tar.gz")
    _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")      # another sidecar's: not this one's to record
    env = {**os.environ, "BACKUP_LOCAL_ARCHIVE_PATH": str(d), "BACKUP_PRUNING_PREFIX": "24-arcadedb-"}
    for _ in range(2):                                          # a re-run adds nothing
        subprocess.run(["sh", str(script)], env=env, check=True, capture_output=True)
    assert builder.read_sums(d) == {a.name: builder._sha256(a)}
    assert (d / "SHA256SUMS-24-arcadedb").read_text().count("\n") == 1
    assert builder.checksum_status(a) == "ok"


def test_every_offen_sidecar_runs_the_seal_hook_on_itself(builder):
    # without its own exec-label, offen silently skips a hook on the backup container itself
    import yaml
    root = Path(__file__).resolve().parents[2]
    found = 0
    for compose in sorted(root.glob("*/docker-compose.yml")):
        for name, svc in (yaml.safe_load(compose.read_text()) or {}).get("services", {}).items():
            if "docker-volume-backup" not in str(svc.get("image", "")):
                continue
            found += 1
            env, labels = svc.get("environment") or {}, svc.get("labels") or []
            assert f"docker-volume-backup.exec-label={env.get('EXEC_LABEL')}" in labels, (compose, name)
            assert ("docker-volume-backup.copy-post=sh -c 'sh /scripts/backup-seal.sh || echo backup-seal: "
                    "checksum not recorded >&2'") in labels, (compose, name)
            assert any(v.startswith("../common/backup/backup-seal.sh:/scripts/backup-seal.sh")
                       for v in svc.get("volumes") or []), (compose, name)
            assert env.get("BACKUP_PRUNING_PREFIX", "").rstrip("-") == env.get("EXEC_LABEL"), (compose, name)
    assert found >= 4


def test_checksum_status_and_a_restore_refuses_a_changed_archive(builder, tmp_path, monkeypatch):
    d = tmp_path / "archive"
    d.mkdir()
    a = _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    assert builder.checksum_status(a) == "unrecorded"
    builder.seal_backups(d, ["03-postgres-"], _Log())
    assert builder.checksum_status(a) == "ok"
    with a.open("ab") as f:
        f.write(b"bit rot")
    assert builder.checksum_status(a) == "mismatch"
    module = next(m for m in builder.MODULES if m.id == "03")
    monkeypatch.setattr(builder, "_backup_dest", lambda m: d)
    log = _Log()
    assert builder.restore_module(module, None, None, log) is False
    assert any(level == "error" and "Checksum does not match" in msg for level, msg in log.lines)


def test_check_backups_reads_the_whole_archive(builder, tmp_path, monkeypatch):
    d = tmp_path / "archive"
    d.mkdir()
    module = next(m for m in builder.MODULES if m.id == "03")
    monkeypatch.setattr(builder, "_backup_dest", lambda m: d)
    a = _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    log = _Log()
    assert builder.check_backup(module, None, log) is True           # unrecorded: readable is enough
    assert any("no checksum recorded" in msg for _, msg in log.lines)
    builder.seal_backups(d, ["03-postgres-"], _Log())
    assert builder.check_backup(module, None, _Log()) is True
    a.write_bytes(a.read_bytes()[:20])                               # truncated, its line dropped
    os.utime(a, (time.time() - 3600, time.time() - 3600))
    (d / "SHA256SUMS-03-postgres").unlink()
    log = _Log()
    assert builder.check_backup(module, None, log) is False
    assert any(level == "error" and "unreadable" in msg for level, msg in log.lines)


def test_an_unrecorded_archive_still_being_written_is_refused(builder, tmp_path, monkeypatch):
    # 01 writes its tar under the final name; an offen archive is unrecorded until copy-post runs
    d = tmp_path / "archive"
    d.mkdir()
    module = next(m for m in builder.MODULES if m.id == "03")
    monkeypatch.setattr(builder, "_backup_dest", lambda m: d)
    _archive(d, "03-postgres-2026-12-25T03-00-00.tar.gz", age=10)
    log = _Log()
    assert builder.check_backup(module, None, log) is False
    assert builder.restore_module(module, None, None, log) is False
    assert sum("seal hook did not run" in msg for _, msg in log.lines) == 2


def test_check_first_restores_exactly_the_archives_it_checked(builder, tmp_path, monkeypatch):
    d = tmp_path / "archive"
    d.mkdir()
    mods = [m for m in builder.MODULES if m.id in ("03", "06")]
    monkeypatch.setattr(builder, "_backup_dest", lambda m: d)
    a3 = _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    a6 = _archive(d, "06-keycloak-db-2026-12-24T03-00-00.tar.gz")
    restored = []

    def fake_restore(module, key, archive, log, checked=False):
        assert checked                                  # the check already hashed it
        # a newer backup lands after the check: the restore must still use the checked one
        _archive(d, "03-postgres-2026-12-25T03-00-00.tar.gz")
        restored.append(archive)
        return True
    monkeypatch.setattr(builder, "restore_module", fake_restore)
    assert builder.restore_all(mods, None, None, _Log(), check_first=True) is True
    assert restored == [a3, a6]


def test_check_first_restores_nothing_when_one_archive_fails(builder, tmp_path, monkeypatch):
    d = tmp_path / "archive"
    d.mkdir()
    mods = [m for m in builder.MODULES if m.id in ("03", "06")]
    monkeypatch.setattr(builder, "_backup_dest", lambda m: d)
    _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    bad = d / "06-keycloak-db-2026-12-24T03-00-00.tar.gz"
    bad.write_bytes(b"not a tar")
    os.utime(bad, (time.time() - 3600, time.time() - 3600))
    calls = []
    monkeypatch.setattr(builder, "restore_module", lambda *a, **k: calls.append(a) or True)
    log = _Log()
    assert builder.restore_all(mods, None, None, log, check_first=True) is False
    assert calls == []
    assert any("nothing restored" in msg for _, msg in log.lines)


def test_check_first_restores_nothing_when_an_archive_is_missing_at_pick_time(builder, tmp_path, monkeypatch):
    # regression: None was re-globbed by the check and again by the restore -- two different files
    d = tmp_path / "archive"
    d.mkdir()
    mods = [m for m in builder.MODULES if m.id in ("03", "06")]
    monkeypatch.setattr(builder, "_backup_dest", lambda m: d)
    _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    calls = []
    monkeypatch.setattr(builder, "check_backup", lambda *a, **k: calls.append("check") or True)
    monkeypatch.setattr(builder, "restore_module", lambda *a, **k: calls.append("restore") or True)
    log = _Log()
    assert builder.restore_all(mods, None, None, log, check_first=True) is False
    assert calls == [] and any("No backup found for 06" in msg for _, msg in log.lines)


def test_seal_reports_a_root_owned_list_instead_of_crashing(builder, tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root can write any file")
    d = tmp_path / "archive"
    d.mkdir()
    _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    _archive(d, "06-keycloak-db-2026-12-24T03-00-00.tar.gz")
    lock = d / "SHA256SUMS-03-postgres.lock"
    lock.touch()
    lock.chmod(0o444)                                   # as the root sidecar leaves it, to this user
    log = _Log()
    with pytest.raises(PermissionError, match="SHA256SUMS-03-postgres"):
        builder.seal_backups(d, ["03-postgres-", "06-keycloak-db-"], log)
    assert any(level == "error" and "run as root" in msg for level, msg in log.lines)
    assert "06-keycloak-db-2026-12-24T03-00-00.tar.gz" in builder.read_sums(d)   # the others still sealed


def test_a_non_utf8_member_name_reads_fine(builder, tmp_path):
    # the listing is discarded, not buffered and decoded (GNU tar escapes such names; others may not)
    import io
    f = tmp_path / "01-nfs-2026-12-24T03-00-00.tar.gz"
    with tarfile.open(f, "w:gz", encoding="latin-1") as t:
        info = tarfile.TarInfo("caf\xe9.bin")
        info.size = 3
        t.addfile(info, io.BytesIO(b"abc"))
    ok, why = builder._tar_readable(f, None)
    assert ok, why


def test_check_first_hashes_each_archive_once(builder, tmp_path, monkeypatch):
    # regression: _still_being_written, check_backup and restore_module each hashed the whole file
    d = tmp_path / "archive"
    d.mkdir()
    module = next(m for m in builder.MODULES if m.id == "03")
    monkeypatch.setattr(builder, "_backup_dest", lambda m: d)
    _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    builder.seal_backups(d, ["03-postgres-"], _Log())
    hashed = []
    real = builder._sha256
    monkeypatch.setattr(builder, "_sha256", lambda p: hashed.append(p.name) or real(p))
    monkeypatch.setattr(builder, "_RESTORE_KINDS", {module.restore.kind: lambda *a, **k: False})
    builder.restore_all([module], None, None, _Log(), check_first=True)
    assert hashed == ["03-postgres-2026-12-24T03-00-00.tar.gz"]


def test_the_sidecar_script_seals_only_the_newest_archive(builder, tmp_path):
    # a first run must not hash 30 days of unrecorded archives under the lock; those are --seal-backups'
    import shutil
    import subprocess
    if not (shutil.which("sh") and shutil.which("flock") and shutil.which("sha256sum")):
        pytest.skip("sh / flock / sha256sum not on this host")
    script = Path(__file__).resolve().parents[2] / "common" / "backup" / "backup-seal.sh"
    d = tmp_path / "archive"
    d.mkdir()
    _archive(d, "03-postgres-2026-12-20T03-00-00.tar.gz")
    new = _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    env = {**os.environ, "BACKUP_LOCAL_ARCHIVE_PATH": str(d), "BACKUP_PRUNING_PREFIX": "03-postgres-"}
    subprocess.run(["sh", str(script)], env=env, check=True, capture_output=True)
    assert set(builder.read_sums(d)) == {new.name}


def test_seal_skips_an_archive_pruned_while_it_hashes(builder, tmp_path, monkeypatch):
    d = tmp_path / "archive"
    d.mkdir()
    gone = _archive(d, "03-postgres-2026-12-20T03-00-00.tar.gz")
    kept = _archive(d, "03-postgres-2026-12-24T03-00-00.tar.gz")
    real = builder._sha256

    def sha(p):
        if p.name == gone.name:
            gone.unlink()
            raise FileNotFoundError(p)
        return real(p)
    monkeypatch.setattr(builder, "_sha256", sha)
    assert builder.seal_backups(d, ["03-postgres-"], _Log()) == 1
    assert set(builder.read_sums(d)) == {kept.name}
