#!/usr/bin/env python3
"""restore-verify — VIE01-369 AC2: prove a backup restores into a healthy system,
and measure the RTO.

It ORCHESTRATES build.py (never reimplements it): baseline -> backup-set -> restore
-> verify -> timed JSON report. The five verifications map one-to-one to the AC2 text:
service health, identity boundaries, indexes, privacy/audit data, sample audio assets.

Verification is baseline-relative (the migration tool's reconcile compares TWO stores,
source vs target; here there is only the one restored store, and a backup tarball holds
no per-record hashes). So the run records a BASELINE from the live source store first,
then re-queries the restored store and compares — counts, per-type digests, the Keycloak
realm UUID, GDPR legal-record counts, and one retrievable audio sample. The pure
comparison helpers are unit-tested below; the store legs are grounded on the migration
tool's patterns (checksum.py, personal_db.compare/sample_access, keycloak.py, module 34
recordings_db.py, module 13 health.py) and are exercised live on an isolated host.

Runs on an ISOLATED host (a sandbox or throwaway VM where an in-place restore is safe),
never the live v0.4/v0.5 hosts. Like the migration tool's rehearsal.py, it refuses to
touch anything it did not create: the isolation guard stops a run pointed at a live host.

Usage:
    python restore_verify.py all      -m 06 --i-am-on-an-isolated-host
    python restore_verify.py backup-set -m 02,03,24 --i-am-on-an-isolated-host
    python restore_verify.py verify   -m 06 --i-am-on-an-isolated-host
    python restore_verify.py all      --restore-key ~/backup-key.txt --report-dir ./reports --i-am-on-an-isolated-host

Store endpoints come from the environment only (never the command line — passwords would
land in shell history and `ps`), same convention as the migration tool's config.py.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import time
from pathlib import Path

from app import build_steps, checks, probes, reporting, settings, snapshot


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("baseline", "backup-set", "check-archive", "restore", "verify", "all"),
                   help="baseline: record from the live source store and persist it; "
                        "backup-set: trigger a fresh backup; check-archive: checksum + full read of "
                        "the newest archives, nothing restored; restore: check every archive, then restore "
                        "from latest; "
                        "verify: run the five checks, reusing the persisted baseline; "
                        "all: baseline -> backup-set -> restore -> verify")
    p.add_argument("-m", "--modules", metavar="ID[,ID...]", default=None,
                   help=f"comma-separated module ids to act on (default: every configured "
                        f"module {','.join(settings.CONFIGURED_MODULES)})")
    p.add_argument("--restore-key", metavar="PATH", default=None,
                   help="age private key file, when the archive is encrypted")
    p.add_argument("--report-dir", metavar="DIR", default="./reports",
                   help="where to write the JSON report (default ./reports)")
    p.add_argument("--i-am-on-an-isolated-host", action="store_true",
                   help="REQUIRED confirmation that this host is a sandbox/throwaway VM, "
                        "never the live v0.4/v0.5 deployment")
    return p.parse_args(argv)

def _selected_modules(args: argparse.Namespace) -> list[str]:
    """-m parsing: a blank element (a trailing comma) is a typo, not a module, and an
    unknown id is refused up front rather than burned on a build.py cycle."""
    if not args.modules:
        return list(settings.CONFIGURED_MODULES)
    modules: list[str] = []
    for x in args.modules.split(","):
        mid = x.strip()
        if not mid:
            continue
        mid = mid.zfill(2)
        if mid not in modules:
            modules.append(mid)
    unknown = [m for m in modules if m not in settings.CONFIGURED_MODULES]
    if unknown:
        raise SystemExit(f"unknown module id(s): {unknown}; known: {','.join(settings.CONFIGURED_MODULES)}")
    if not modules:
        # build.py with no -m means every module: `-m ,` must not become a full restore
        raise SystemExit(f"-m {args.modules!r} names no module")
    return modules

async def run_async(args: argparse.Namespace) -> int:
    modules = _selected_modules(args)
    ep = settings.load_endpoints()
    probes._iso_budget()   # refuse a malformed isolation budget before any phase runs -- read
                    # mid-verify it would kill the run with no report, against this tool's
                    # own "the report and the RTO number must exist" invariant
    report = reporting.RunReport(started=time.time())
    report.modules = modules
    log: list[str] = []
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    # a standalone verify reuses the baseline an earlier invocation persisted; without one
    # the baseline-relative checks skip and phase_verify refuses a pass
    baseline = snapshot._load_baseline(report_dir) if args.phase == "verify" else snapshot.Baseline()
    for e in baseline.errors:
        log.append(f"baseline: {e}")
        print(f"  baseline: {e} — its check will skip")
    if baseline.captured:
        report.baseline_start = baseline.captured_at
    ok = True
    froze = False
    if args.phase == "all":
        # baseline and backup inside one freeze: a write between them would land in the archive
        # but not in the baseline, and a faithful restore would fail its comparison
        froze = await build_steps._freeze(ep, True)
        report.baseline_frozen = froze
        if not froze:
            log.append("baseline: write-freeze not on (NFS_BACKUP_GATEWAY_URL unset or refused) -- "
                       "writes between baseline and backup will show as count/digest differences")
            print("  baseline: write-freeze not on — run on an idle host, or differences are writes, not loss")
    renew = asyncio.create_task(build_steps._keep_frozen(ep, report)) if froze else None
    backup_failed = False
    try:
        if args.phase in ("baseline", "backup-set", "all"):
            # a new cycle: an older restore record must not let this cycle's verify pass
            (report_dir / "restored-modules.json").unlink(missing_ok=True)
        if args.phase in ("baseline", "all"):
            baseline = await snapshot.phase_baseline(ep, report)
            report.baseline_start = baseline.captured_at
            snapshot._save_baseline(baseline, report_dir)
            for e in baseline.errors:
                log.append(f"baseline: {e}")
                print(f"  baseline: {e} — its check will skip")
            if args.phase == "baseline" and baseline.errors:
                ok = False    # a baseline that could not be captured is incomplete -- never a pass
        if args.phase in ("backup-set", "all"):
            # in a thread, so the renewal keeps the freeze on until the last archive is written:
            # build.py enables it once with one TTL, and 01's archive can outlast that
            ok = await asyncio.to_thread(build_steps.phase_backup_set, modules, report, log) and ok
            backup_failed = not ok
    finally:
        try:
            build_steps.kill_running()  # interrupted mid-backup: build.py is in the to_thread worker
        finally:
            # whatever raised, a second Ctrl-C included: never leave the gateway frozen. The
            # renewal is awaited first, so a POST already in flight cannot re-enable it
            if renew is not None:
                renew.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await renew
            if froze:
                await build_steps._freeze(ep, False)  # build.py disables its own; this covers its failure paths
    if backup_failed and args.phase == "all":
        # restoring now would verify whatever older archive is on disk -- data this run
        # never produced; the RTO number would describe the wrong restore
        log.append("restore+verify skipped: backup-set failed, an older archive would be verified")
        print("  restore+verify skipped: backup-set failed — restoring an older archive "
              "would verify data this run never produced")
    if args.phase == "check-archive":
        try:
            ok = await asyncio.to_thread(build_steps.phase_check_archive, modules, args.restore_key,
                                         report, log) and ok
        finally:
            build_steps.kill_running()      # in a thread, so a Ctrl-C reaches it and the build dies
    restore_failed = False
    if args.phase in ("restore", "all") and not backup_failed:
        # a previous run's record must not survive a restore that fails now
        (report_dir / "restored-modules.json").unlink(missing_ok=True)
        report.restore_start = time.time()      # a real recovery checks the archive too
        first = len(log)
        try:
            restore_failed = not await asyncio.to_thread(build_steps.phase_restore, modules,
                                                         args.restore_key, report, log)
        finally:
            build_steps.kill_running()
        untouched = any(build_steps.NOTHING_RESTORED in line for line in log[first:])
        if ep.freeze_url and not untouched and any(b["file"].startswith("02-") for b in report.backups_used):
            # only after 02 really was restored: otherwise the disable would clear a live freeze
            # 02's snapshot holds module 13's freeze key if it was taken frozen; Redis reloads it
            # with its expiry, so the restored gateway would refuse writes until the TTL ran out
            if not await build_steps._freeze(ep, False):
                log.append("restore: could not lift a write-freeze restored with 02 -- writes may be refused "
                           "until its TTL runs out")
        if restore_failed and any(build_steps.NOTHING_RESTORED in line for line in log[first:]):
            # an in-place restore of a bad archive would replace good data with it
            log.append("restore skipped: an archive failed its check, the stores are untouched")
            print("  restore skipped: an archive failed its check — the stores are untouched")
        ok = ok and not restore_failed
        if not restore_failed:
            # a later standalone `verify` gates on what was restored, not on its own -m
            (report_dir / "restored-modules.json").write_text(
                json.dumps({"modules": modules, "restore_started_at": report.restore_start,
                            "restore_seconds": time.time() - report.restore_start,
                            "backups_used": report.backups_used}), encoding="utf-8")
        if restore_failed and args.phase == "all":
            # the stores were never replaced: verify would match the baseline against the live
            # data and record a pass and an RTO for a restore that did not happen
            log.append("verify skipped: restore failed, the stores still hold the pre-restore data")
            print("  verify skipped: restore failed — the checks would compare the untouched stores")
    if args.phase == "verify":
        restored_file = report_dir / "restored-modules.json"
        try:
            restored = json.loads(restored_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            restored = []           # no record of a restore: every baseline-relative check skips
        if isinstance(restored, dict):
            report.modules = list(restored.get("modules") or [])
            report.restore_start = restored.get("restore_started_at")
            report.restore_seconds = restored.get("restore_seconds")
            report.backups_used = list(restored.get("backups_used") or [])
        else:
            report.modules = []       # no record, or an older list-only one: nothing to pair the baseline with
            if restored:
                log.append("restored-modules.json is an older record without its archives -- re-run restore")
                print("  restored-modules.json has no archive record — re-run restore; data checks skip")
    if args.phase in ("verify", "all") and not backup_failed and not (restore_failed and args.phase == "all"):
        ok = await checks.phase_verify(ep, baseline, report) and ok

    # the pid keeps two runs started in the same second from overwriting each other's report
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(report.started)) + f".{os.getpid()}"
    report.baseline_errors = list(baseline.errors)
    if args.phase in ("verify", "all") and not baseline.captured:
        # the JSON must not read all_passed=true for a run whose baseline-relative checks
        # never ran -- the exit code refuses the pass, and the report says why
        report.baseline_errors.append("no baseline was captured in this run -- the "
                                      "baseline-relative checks could not run")
    j = report.to_json()
    out = report_dir / f"{run_id}.{args.phase.replace('-', '_')}.json"
    out.write_text(json.dumps(j, indent=2), encoding="utf-8")
    # a phase that ran no checks (baseline / backup-set / restore) has no all-passed verdict
    verdict = f" all_passed={j['all_passed']}" if report.checks else ""
    print(f"phase={args.phase} modules={','.join(modules)}{verdict}")
    if "verify" in report.phases:
        rto = report.rto_seconds
        rto_txt = f"{rto:.1f}s" if rto is not None else "unknown (no restore time recorded)"
        print(f"RTO (restore start -> verify done): {rto_txt}; whole rehearsal {report.total_seconds:.1f}s")
    else:
        print("RTO: not measured -- the verify phase did not run")
    for c in report.checks:
        tag = "SKIP" if not c.configured else ("PASS" if c.passed else "FAIL")
        print(f"  [{tag}] {c.name}: {c.detail}")
    print(f"report: {out}")
    (report_dir / f"{run_id}.log.txt").write_text("\n".join(log), encoding="utf-8")
    return 0 if ok else 1

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings._assert_isolated("--i-am-on-an-isolated-host" if args.i_am_on_an_isolated_host else None)
    _interrupt_on_hangup()
    return asyncio.run(run_async(args))


def _interrupt_on_hangup() -> None:
    """SIGTERM / SIGHUP (a kill, a dropped SSH session) exit without running finally blocks, and
    build.py, in its own session, would go on unsupervised: make them a Ctrl-C, so the build is
    killed and the freeze lifted."""
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)



if __name__ == "__main__":
    raise SystemExit(main())
