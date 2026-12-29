#!/usr/bin/env python3
"""rollback — v0.5 -> v0.4 reverse data conversion (VIE01-369).

The inverse of the data-migration tool: it converts v0.5 stores back to v0.4-compatible format so
a failed v0.5 cutover can fall back to v0.4. It does not care whether a v0.4 is still running --
with one it reverses into the live stores, without one it provisions a fresh v0.4 and reverses all
of v0.5's mapped data into it. See README.md for the per-store scope and the hard constraints (the
v0.5 backup is never touched).

Usage (--mapping or --identity-mapping, and the isolated-host flag, are required on every
invocation, dry runs included):
    python rollback.py all      --mapping ids.csv --i-am-on-an-isolated-host
    python rollback.py all      -m 06 --dry-run --mapping ids.csv --i-am-on-an-isolated-host

Store endpoints come from the environment only (never the command line -- passwords would land in
shell history and `ps`), same convention as the data-migration tool. DIRECTION IS REVERSED from
data-migration: SRC_* is the v0.5 host (read), DST_* is the v0.4 host (write). Never share an env
file between the two tools.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

from app import config as config_mod
from app import legs, replay_keycloak, reverse_postgres, rules, verify
from app import mapping as mapping_mod
from app import subjects as subjects_mod
from app.arcade import Arcade

# Which module ids each phase runs; -m narrows further within the phase. Round-trip checks are a
# byproduct of every leg, so there is no standalone "verify" phase.
PHASE_MODULES = {"all": ("24", "03", "06", "04", "26"), "reverse": ("24", "03"),
                 "replay": ("06", "04", "26")}
STORE_OF = {"24": "arcadedb_personal", "03": "postgres", "06": "keycloak_users",
            "04": "lakefs_objects", "26": "memvid"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("all", "reverse", "replay"),
                   help="all: reverse + replay (round-trip checks run as each store lands); "
                        "reverse: 24/03; replay: 06/04/26")
    p.add_argument("-m", "--modules", metavar="ID[,ID...]", default=None,
                   help="comma-separated module ids to act on (default: every configured store)")
    ids = p.add_mutually_exclusive_group(required=True)
    ids.add_argument("--mapping", help="identity mapping CSV (same file the forward migration used and approved)")
    ids.add_argument("--identity-mapping", action="store_true",
                     help="every v0.5 user keeps its id on v0.4 (users from --keycloak-export); refused "
                          "if v0.4 holds an account that is not on v0.5")
    p.add_argument("--keycloak-export", metavar="PATH", default=None,
                   help="kc.sh export of the v0.5 realm, for the 06 keycloak replay")
    p.add_argument("--allow-restricted", action="store_true",
                   help="also roll back personal data of users under a GDPR Art. 18 restriction")
    p.add_argument("--dry-run", action="store_true", help="plan and verify-readiness only; write nothing")
    p.add_argument("--accept-missing-in-source", action="store_true",
                   help="roll back without the files v0.5 itself cannot serve (no lakeFS entry, or no "
                        "object in its storage); they are listed in missing-in-source-on-v05")
    p.add_argument("--report-dir", metavar="DIR", default="./reports",
                   help="where to write the JSON report (default ./reports)")
    p.add_argument("--i-am-on-an-isolated-host", action="store_true",
                   help="REQUIRED confirmation that this host is a sandbox/throwaway VM, never the "
                        "live v0.4/v0.5 deployment")
    return p.parse_args(argv)


def _run_id() -> str:
    # pid + random suffix: two runs in the same second (in a container the pid is always 1) keep separate reports
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f".{os.getpid()}.{secrets.token_hex(2)}"


def _selected(args: argparse.Namespace) -> set[str]:
    phase = set(PHASE_MODULES[args.phase])
    if not args.modules:
        return phase
    wanted = {m.strip() for m in args.modules.split(",") if m.strip()}
    unknown = wanted - set(PHASE_MODULES["all"])
    if unknown:
        raise SystemExit(f"unknown module id(s): {sorted(unknown)}; known: 24 03 06 04 26")
    selected = wanted & phase
    if not selected:
        raise SystemExit(f"module(s) {sorted(wanted)} are not in the '{args.phase}' phase "
                         f"(its modules: {sorted(phase)}); nothing to run")
    return selected


def _write_ids(path: Path, lines: list[str]) -> None:
    """0600 from creation: the lists and the report name erased / withdrawing people."""
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.writelines(f"{line}\n" for line in lines)


def _unconfigured(report: dict[str, Any], selected: set[str] | list[str]) -> list[str]:
    """Selected modules whose leg was skipped for a missing variable (not no_data: a store the
    source never had is legitimately empty)."""
    return [mod for mod in sorted(selected) if report.get(STORE_OF[mod], {}).get("status") == "skipped"]


def _had_failures(report: dict[str, Any]) -> bool:
    """True if any per-user/per-table entry in the report failed or stopped, or a MemVID file
    conflicted. GDPR skips
    (prohibited/blocked/unresolved), no_data, dry_run and skipped are not failures."""
    def walk(x: Any) -> bool:
        if isinstance(x, dict):
            if x.get("status") in ("failed", "stopped"):
                return True
            if x.get("store") == "memvid" and x.get("conflicts"):
                return True         # a file v0.4 changed after a rollback run: kept, so v0.5's turns are not there
            return any(walk(v) for v in x.values())
        if isinstance(x, list):
            return any(walk(v) for v in x)
        return False
    return walk(report)


async def _identity_mapping(args: argparse.Namespace, settings, subjects) -> mapping_mod.Mapping:
    """--identity-mapping: v0.5's users from the export, plus every GDPR subject, each onto itself.
    Refused when v0.4 already holds someone v0.5 does not (an account, or a user_* database):
    then v0.4's ids are not v0.5's, and only the approved file can say whose data is whose."""
    if not args.keycloak_export:
        raise SystemExit("--identity-mapping needs --keycloak-export (the v0.5 users it maps)")
    kc = settings.dst_keycloak
    if kc is None:
        raise SystemExit("--identity-mapping needs DST_KEYCLOAK_URL, to confirm v0.4's accounts are v0.5's")
    export = Path(args.keycloak_export)
    if not os.access(export, os.R_OK | (os.X_OK if export.is_dir() else 0)):
        raise SystemExit(f"--identity-mapping: cannot read the export {export} as uid {os.geteuid()}")
    try:
        users = replay_keycloak.load_export(export, kc.realm)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"--identity-mapping: cannot load the export {export}: {type(exc).__name__}: {exc}")
    v05 = {u["id"] for u in users if u.get("id") and not u.get("serviceAccountClientId")}
    if not v05:
        raise SystemExit(f"--identity-mapping: the export loaded 0 users for realm {kc.realm!r}")
    # erased / restricted users may be gone from Keycloak; mapped, they still reach the GDPR lists
    v05 |= (set(subjects.erased) | set(subjects.restricted) | set(subjects.held) | set(subjects.awaiting)
            | set(subjects.withdrawn) | set(subjects.unfinished)
            | {u for u, _ in subjects.objections} | {u for u, _ in subjects.ccpa})
    realm = replay_keycloak.Realm(kc.url, kc.realm, kc.admin_user, kc.admin_password,
                                  admin_realm=kc.admin_realm, admin_client=kc.admin_client,
                                  timeout=settings.http_timeout)
    try:
        v04 = {a["id"] for a in await realm.list_accounts() if not a.get("serviceAccountClientId")}
    finally:
        await realm.close()
    if stray := v04 - v05:
        raise SystemExit(f"--identity-mapping refused: v0.4 holds {len(stray)} account(s) v0.5 does not "
                         "-- its ids are not v0.5's, or v0.5 erased them; pass the approved --mapping file")
    names = {mapping_mod.db_name_for(u) for u in v05}
    for side, ep in (("v0.5", settings.src_arcade), ("v0.4", settings.dst_arcade)):
        if ep is None:
            continue
        # v0.5: a user database of nobody mapped would be left out without a word; v0.4: not v0.5's ids
        arc = Arcade(ep, settings.http_timeout)
        try:
            dbs = {d for d in await arc.list_databases() if d.startswith("user_")}
        finally:
            await arc.close()
        if stray_db := dbs - names:
            raise SystemExit(f"--identity-mapping refused: {side}'s ArcadeDB holds {len(stray_db)} user "
                             "database(s) of nobody in the export or the GDPR state; pass the approved "
                             "--mapping file")
    try:
        return mapping_mod.identity(sorted(v05))
    except mapping_mod.MappingError as exc:
        raise SystemExit(f"--identity-mapping: {exc}")


async def _load_inputs(args: argparse.Namespace):
    """Guards, endpoints, mapping and v0.5's GDPR state. Exits before anything is written."""
    if not args.i_am_on_an_isolated_host:
        raise SystemExit("refusing to run: pass --i-am-on-an-isolated-host to confirm this host is a "
                         "sandbox/throwaway VM, never the live v0.4/v0.5 deployment")
    settings = config_mod.load()
    if same := config_mod.same_targets(settings):
        raise SystemExit(f"refusing to run: SRC_ and DST_ name the same store for {', '.join(same)} -- "
                         "the v0.4 side would be the live v0.5 one")
    if settings.src_pg is None:
        raise SystemExit("SRC_PG_HOST is not set (the GDPR state of every user is read from v0.5's "
                         "privacy_compliance; fail closed)")
    try:
        subjects = await subjects_mod.load(settings.src_pg)
    except Exception as exc:                                 # noqa: BLE001 -- fail closed: no GDPR state, no rollback
        raise SystemExit(f"cannot read the v0.5 GDPR state from privacy_compliance (fail closed): "
                         f"{type(exc).__name__}: {exc}")
    if args.identity_mapping:
        mapping = await _identity_mapping(args, settings, subjects)
    else:
        mapping = mapping_mod.load(Path(args.mapping))
    return settings, mapping, subjects


def _write_list(report: dict[str, Any], report_dir: Path, run_id: str, name: str, lines: list[str]) -> None:
    """One manual list: a 0600 file beside the report (v0.4 ids, not content), named in it."""
    if lines:
        path = report_dir / f"{run_id}.{name}.txt"
        _write_ids(path, lines)
        report[f"{name.replace('-', '_')}_file"] = str(path)


def _gdpr_lists(report: dict[str, Any], report_dir: Path, run_id: str, mapping, subjects,
                allow_restricted: bool) -> None:
    """The lists that need no store: from v0.5's GDPR state alone. Written on a dry run too --
    the withdrawals must be cleared on v0.4 BEFORE the real run."""
    lists = {
        "erasure-reruns": rules.erasure_reruns(mapping, subjects),
        "erasures-awaiting": [f"{u}\t{st}" for u, st in rules.awaiting_erasures(mapping, subjects)],
        "consent-withdrawals": [f"{u}\t{st}" for u, st in rules.consent_withdrawals(mapping, subjects)],
        "holds-restrictions": [f"{u}\t{st}" for u, st in rules.holds_and_restrictions(mapping, subjects)],
    }
    report["erasure_reruns_on_v04"] = len(lists["erasure-reruns"])
    report["erasures_awaiting_on_v04"] = len(lists["erasures-awaiting"])
    report["consent_withdrawals_on_v04"] = len(lists["consent-withdrawals"])
    report["holds_restrictions_on_v04"] = len(lists["holds-restrictions"])
    report["consent_withdrawals_unfinished"] = len(rules.held_back_withdrawals(mapping, subjects, allow_restricted))
    for name, lines in lists.items():
        _write_list(report, report_dir, run_id, name, lines)


# "_"-prefixed keys a leg returns -> the list file each becomes
LEG_LISTS = {"_gone": "personal-db-gone-on-v05", "_set_aside": "memvid-set-aside",
             "_persons_gone": "persons-gone-on-v05", "_content_gone": "content-gone-on-v05",
             "_disabled": "accounts-disabled",
             "_clients_disabled": "mcp-clients-disabled", "_missing_in_source": "missing-in-source-on-v05"}


async def _run_legs(args, settings, mapping, subjects, selected: set[str], report: dict[str, Any],
                    report_dir: Path, run_id: str) -> verify.VerifyReport:
    """Every selected store in order. A leg that raises is recorded as failed; the rest still run."""
    leg_of = {"24": legs.arcade, "03": legs.postgres, "06": legs.keycloak,
              "04": legs.objects, "26": legs.memvid}
    checks = verify.VerifyReport()
    for mod in PHASE_MODULES["all"]:
        if mod not in selected:
            continue
        store = STORE_OF[mod]
        try:
            report[store], check = await leg_of[mod](args, settings, mapping, subjects)
            checks.checks.append(check)
            for key, name in LEG_LISTS.items():
                _write_list(report, report_dir, run_id, name, sorted(set(report[store].pop(key, None) or [])))
            retire = report[store].pop("_retire", None) or []
            _write_list(report, report_dir, run_id, "retire-on-v04",
                        [f"{u}\t{p}\t{v}" for u, p, v in sorted(set(retire))])
        except Exception as exc:                         # noqa: BLE001 -- a leg must not kill the run: record it, go on
            report[store] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
            checks.checks.append(verify.StoreCheck(store, False, f"leg raised: {type(exc).__name__}: {exc}"))
    return checks


async def run_async(args: argparse.Namespace) -> int:
    rules.start_clock()
    settings, mapping, subjects = await _load_inputs(args)
    selected = _selected(args)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    run_id = _run_id()
    report: dict[str, Any] = {"run_id": run_id, "phase": args.phase, "dry_run": args.dry_run,
                              "mapping_sha256": mapping.sha256, "modules": sorted(selected),
                              "erased_subjects": len(subjects.erased),
                              "restricted_subjects": len(subjects.restricted),
                              "gdpr_tables_missing_in_source": list(subjects.missing),
                              "allow_restricted": args.allow_restricted,
                              "accept_missing_in_source": args.accept_missing_in_source}
    if args.identity_mapping:
        # the 26 leg runs on its own as uid 10026: it takes this file as --mapping
        _write_list(report, report_dir, run_id, "identity-mapping",
                    [",".join(mapping_mod.HEADER), *(f"{u},{u}" for u in sorted(mapping.pairs))])
    _gdpr_lists(report, report_dir, run_id, mapping, subjects, args.allow_restricted)
    try:
        report["orphaned_v05_rows"] = await reverse_postgres.orphan_counts(settings.src_pg)
    except Exception as exc:                                 # noqa: BLE001 -- the accounting must not kill the run
        report["orphaned_v05_rows"] = {"error": f"{type(exc).__name__}: {exc}"}
    checks = await _run_legs(args, settings, mapping, subjects, selected, report, report_dir, run_id)
    report["verify"] = checks.as_dict()
    out = report_dir / f"{run_id}.{args.phase}.json"
    _write_ids(out, [json.dumps(report, indent=2, ensure_ascii=False, default=str)])   # names erased people too
    print(f"phase={args.phase} dry_run={args.dry_run} modules={sorted(selected)} report={out}")
    if args.dry_run and all(report.get(STORE_OF[mod], {}).get("status") == "skipped" for mod in selected):
        # a dry run on a host with nothing configured proves nothing -- the runbook's
        # "dry run first" gate must not go green on an empty environment
        print("  dry run: every selected store is unconfigured -- nothing was planned; "
              "the report names the missing variables", file=sys.stderr)
        return 1
    # exit 0 only if no user/table failed or stopped and every configured round-trip check passed;
    # a dry run writes nothing, so its checks are all skipped and only the statuses count.
    unconfigured = _unconfigured(report, selected)
    if unconfigured:                      # a dry run too: the real run with this env would exit 1 here
        # a selected store left out for a missing variable is not rolled back; the run must not
        # pass go/no-go on the stores it did reach -- narrow it with -m if that is intended
        print(f"  selected but not configured, not rolled back: {unconfigured} "
              "(see the report; exclude them with -m if intended)", file=sys.stderr)
        return 1
    if not args.dry_run and checks.nothing_to_roll_back and not _had_failures(report):
        print("  every selected store had nothing to roll back -- nothing written, nothing to verify",
              file=sys.stderr)
    if args.dry_run and checks.blocking:
        print("dry run found what the real run would fail on: "
              + "; ".join(f"{c.store}: {c.detail}" for c in checks.blocking))
        return 1
    return 0 if not _had_failures(report) and (args.dry_run or checks.all_passed) else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(run_async(args))
    except mapping_mod.MappingError as exc:
        for problem in exc.problems:
            print(f"mapping: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
