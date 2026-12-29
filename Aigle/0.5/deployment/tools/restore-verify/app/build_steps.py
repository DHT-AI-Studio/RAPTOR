"""Everything restore-verify asks build.py to do (backup, restore), and module 13's write freeze.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import subprocess
import sys
import time
from typing import Any

from app import reporting, settings


async def _freeze(ep: settings.Endpoints, on: bool) -> bool:
    """Module 13's /admin/maintenance toggle. Covers /asset and /memory writes only; workers and
    module 33's retention engine keep running (README: run on an idle host)."""
    if not ep.freeze_url:
        return False
    import httpx
    path = "/admin/maintenance/enable" if on else "/admin/maintenance/disable"
    params = {"ttl_seconds": ep.freeze_ttl} if on else {}
    try:
        async with httpx.AsyncClient(timeout=10) as http:
            r = await http.post(ep.freeze_url + path, params=params,
                                headers={"X-Internal-Token": ep.freeze_token})
        return 200 <= r.status_code < 300
    except (httpx.HTTPError, httpx.InvalidURL):    # InvalidURL is not an HTTPError
        return False

_BUILD_FREEZE_TTL_DEFAULT = 600     # build.py's own default when .env does not set it


def _build_freeze_ttl() -> int:
    """NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS as build.py reads it (deployment/modules/.env, blank or
    absent -> its default)."""
    try:
        lines = (settings._BUILD_PY.parent / ".env").read_text(encoding="utf-8").splitlines()
    except OSError:
        return _BUILD_FREEZE_TTL_DEFAULT
    for line in lines:
        line = line.strip()
        if line.startswith("#"):
            continue
        key, _, val = line.partition("=")
        raw = val.split("#", 1)[0].strip().strip("'\"")
        if key.strip() == "NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS" and raw:
            # build.py's _read_env_var rule: the first non-blank value wins
            try:
                return int(raw)
            except ValueError:
                return _BUILD_FREEZE_TTL_DEFAULT
    return _BUILD_FREEZE_TTL_DEFAULT


async def _keep_frozen(ep: settings.Endpoints, report: reporting.RunReport) -> None:
    """Renew the freeze at half its TTL from the baseline through the backup -- either can outlast
    one TTL. A renewal that fails means writes may have landed: baseline_frozen turns false."""
    # build.py --backup re-enables with root .env's TTL, which replaces ours: renew at half the shorter
    ttl = min(ep.freeze_ttl, _build_freeze_ttl())
    while True:
        await asyncio.sleep(max(ttl / 2, 1))
        try:
            renewed = await _freeze(ep, True)
        except Exception:                 # noqa: BLE001 -- a dead renewal must still mark the baseline
            renewed = False
        if not renewed:
            report.baseline_frozen = False

_BUILD_TIMEOUT_DEFAULT = 14400.0
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

def _build_timeout(log: list[str]) -> float | None:
    """Parsed per call, not at import: a malformed value must fail the phase, not the module."""
    raw = os.environ.get("RESTORE_VERIFY_BUILD_TIMEOUT", "")
    if not raw:
        return _BUILD_TIMEOUT_DEFAULT
    try:
        return float(raw)
    except ValueError:
        log.append(f"RESTORE_VERIFY_BUILD_TIMEOUT={raw!r} is not a number of seconds -- build not run")
        return None

_STARTED: dict[subprocess.Popen, float] = {}     # when each build began: an older stopped-clients file is stale
_RUNNING: set[subprocess.Popen] = set()     # build.py groups not yet reaped, for kill_running()


def _can_sudo_without_a_tty(log: list[str]) -> bool:
    """01's restart retries init-nfs.sh with sudo, and build.py runs in its own session: no tty for
    a password prompt. Checked the same way, before any store is touched."""
    if os.geteuid() == 0:
        return True
    try:
        ok = subprocess.run(["sudo", "-n", "true"], capture_output=True, start_new_session=True,
                            check=False).returncode == 0
    except OSError:      # no sudo on this host
        ok = False
    if not ok:
        log.append("restore not run: restoring 01 restarts it with sudo, which cannot prompt here -- "
                   "run as root (or with NOPASSWD sudo); the stores are untouched")
    return ok


_TERM_GRACE = 120.0     # SIGTERM lets build.py log what it left stopped before it exits


def _stop_group(proc: subprocess.Popen, *, drain: bool = True) -> tuple[str, str]:
    """SIGTERM, a grace period for build.py's cleanup, then SIGKILL; a second Ctrl-C goes straight
    to SIGKILL. drain: this thread owns the pipes and reads them meanwhile (a full one would block
    that cleanup) and returns what it printed; without, another thread is reading them -- only
    signal and wait."""
    _RUNNING.discard(proc)          # stopped once: kill_running() must not start a second grace

    def kill() -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return "", ""
    try:
        if not drain:
            deadline = time.monotonic() + _TERM_GRACE
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired("build.py", _TERM_GRACE)
                time.sleep(0.5)
            return "", ""
        out, err = proc.communicate(timeout=_TERM_GRACE)
        return out or "", err or ""
    except subprocess.TimeoutExpired:
        kill()
    except BaseException:
        kill()
        raise
    return "", ""


def kill_running() -> None:
    """Stop every build.py still running: its own session never gets the terminal's Ctrl-C, so an
    interrupted run would leave it wiping stores or writing an unfrozen backup."""
    procs = list(_RUNNING)
    # read now: the worker thread drops a build's start once it exits, mid-grace
    starts = [_STARTED[p] for p in procs if p in _STARTED]
    try:
        for proc in procs:
            # its worker thread is still in communicate() on these pipes: signal only
            _stop_group(proc, drain=False)
    except BaseException:
        # a second Ctrl-C in a grace: the rest are killed outright, the hint still printed
        for proc in list(_RUNNING):
            _RUNNING.discard(proc)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        raise
    finally:
        stopped = settings._BUILD_PY.parent / ".restore-01-stopped-clients"
        if starts and stopped.exists() and stopped.stat().st_mtime >= min(starts):
            names = " ".join(stopped.read_text(encoding="utf-8").split())
            print("  build.py was interrupted while restoring 01; nothing was restarted. Run "
                  "`sudo bash deploy.sh -m 01` (build.py -m 01), then, once it is healthy: "
                  f"docker start {names} && rm {stopped}")


def _run_build(argv: list[str], log: list[str]) -> bool:
    """Shell out to build.py with the given args; capture output into `log` (build.py's
    own output is already credential-free by convention). A hung build (an age decryption
    prompt, a stalled store leg) is killed -- its whole process group, so the children die
    with it -- and recorded as a phase failure; the report and the RTO number must exist
    even when the backup does not."""
    cmd = [sys.executable, str(settings._BUILD_PY), *argv]
    timeout = _build_timeout(log)
    if timeout is None:
        return False
    # errors="replace": a non-UTF-8 file name echoed by tar must not kill the run before its report
    # the tool's host-side endpoints must not reach the containers build.py recreates
    env = {k: v for k, v in os.environ.items() if k not in settings.TOOL_ENV}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", start_new_session=True, env=env)
    _RUNNING.add(proc)
    _STARTED.setdefault(proc, time.time())
    try:
        return _wait_build(proc, timeout, log)
    except BaseException:                   # Ctrl-C in this thread: build.py would not see it
        kill_running()
        raise
    finally:
        _RUNNING.discard(proc)
        _STARTED.pop(proc, None)


def _wait_build(proc: subprocess.Popen, timeout: float, log: list[str]) -> bool:
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        out, err = _stop_group(proc)
        log.append(f"build.py timed out after {timeout:.0f}s -- process group stopped")
        if out or err:
            log.extend(_ANSI.sub("", x) for x in (out, err) if x)
            return False
        try:
            # what build.py printed before the kill: which leg hung, whether a store was overwritten
            out, err = proc.communicate(timeout=30)
            log.extend(_ANSI.sub("", x) for x in (out, err) if x)
        except subprocess.TimeoutExpired:
            # a D-state process (uninterruptible NFS I/O -- this repo has documented that
            # state) ignores SIGKILL; the report and the RTO number must exist regardless
            log.append("the killed process group did not release its pipes -- continuing without it")
        return False
    log.append(_ANSI.sub("", out))         # build.py colours its output even into a pipe
    if err:
        log.append(_ANSI.sub("", err))
    return proc.returncode == 0

def phase_backup_set(modules: list[str], report: reporting.RunReport, log: list[str]) -> bool:
    """Trigger a fresh, write-freeze-coordinated backup (build.py --backup), so the archive
    we verify against is known-consistent rather than however-old."""
    t0 = time.time()
    argv = ["--backup"]
    if modules:
        argv += ["-m", ",".join(modules)]
    ok = _run_build(argv, log)
    report.phases["backup_set"] = time.time() - t0
    return ok

def phase_check_archive(modules: list[str], restore_key: str | None, report: reporting.RunReport,
                        log: list[str]) -> bool:
    """build.py --check-backups: each newest archive's recorded checksum and a full decrypt +
    read, before anything is restored."""
    t0 = time.time()
    argv = ["--check-backups"]
    if modules:
        argv += ["-m", ",".join(modules)]
    if restore_key:
        argv += ["--restore-key", restore_key]
    ok = _run_build(argv, log)
    report.phases["check_archive"] = time.time() - t0
    return ok


NOTHING_RESTORED = "An archive failed its check -- nothing restored"   # build.py's --check-first line


def phase_restore(modules: list[str], restore_key: str | None, report: reporting.RunReport, log: list[str]) -> bool:
    """Restore from the latest backup (build.py --restore --check-first): every archive is checked
    (checksum + full read) before any is restored, and exactly the checked ones are restored, so
    one bad archive leaves every store untouched (NOTHING_RESTORED in the log). The age key is
    passed only when the archive is encrypted; build.py errors clearly if it is needed and missing."""
    t0 = time.time()
    if (not modules or "01" in modules) and not _can_sudo_without_a_tty(log):
        report.phases["restore"] = 0.0
        return False
    argv = ["--restore", "--check-first"]
    if modules:
        argv += ["-m", ",".join(modules)]
    if restore_key:
        argv += ["--restore-key", restore_key]
    first = len(log)
    ok = _run_build(argv, log)
    report.phases["restore"] = time.time() - t0
    report.backups_used = backups_used(log[first:], t0)
    return ok


_USING = re.compile(r"Using backup: (.+?)\s*$", re.MULTILINE)     # a path may hold spaces


def backups_used(lines: list[str], as_of: float) -> list[dict[str, Any]]:
    """The archives build.py says it restored ("→ Using backup: <path>"), each with its age at
    the restore start -- the data a disaster at that moment would lose. The file's mtime is when
    it was written; the timestamp in its name is in the sidecar's timezone."""
    out = []
    for path in dict.fromkeys(m for line in lines for m in _USING.findall(_ANSI.sub("", line))):
        try:
            written = os.stat(path).st_mtime
        except OSError:
            written = None
        out.append({"file": os.path.basename(path), "written_at": written,
                    "age_seconds": round(as_of - written, 1) if written else None})
    return out
