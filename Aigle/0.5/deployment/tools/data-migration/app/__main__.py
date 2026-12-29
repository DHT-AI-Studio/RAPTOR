"""python -m app <command>

  inventory                     check inventory.yaml and print the classification
  measure                       count what the v0.4 stores hold (read-only)
  run --mapping F --dry-run     plan: what would move, what is left out and why, checksums; writes nothing
  run --mapping F               migrate (idempotent: re-run to resume or to verify)
  reconcile --mapping F         compare source and target: counts, checksums, access spot-checks
  config-diff SOURCE.env TARGET.env
  keycloak-mapping EXPORT       draft an identity mapping from a kc.sh export

Exit status: 0 when everything asked for went through; 2 when a user, store or table was stopped,
unresolved, mismatched or failed (details in the report); 1 for a usage or connection error.
Reports go to --report-dir (default ./reports): <run_id>.<mode>.json plus <run_id>.log.jsonl.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import secrets
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import (
    TOOL_VERSION,
    config,
    envdiff,
    inventory,
    keycloak,
    measure,
    memvid,
    objects,
    personal_db,
    postgres,
)
from app import mapping as mapping_mod
from app import subjects as subjects_mod
from app.arcade import Arcade
from app.logs import Log, user_ref

STORES = ("keycloak", "personal_db", "postgres", "memvid", "objects")
DEFAULT_STORES = ("personal_db", "postgres")       # the others need their own inputs: asked for by name
OK_USER = ("done", "dry_run", "no_data", "already_completed")
OK_TABLE = ("done", "dry_run", "no_data")


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


def _write_report(report_dir: Path, run_id: str, mode: str, report: dict[str, Any]) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"{run_id}.{mode}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


async def _discover(src: Arcade, mapping: mapping_mod.Mapping, subjects: subjects_mod.Subjects,
                    prefix: str) -> dict[str, list[str]]:
    """Source databases nobody decided about: not in the mapping (mapped or left out) and not an erased
    subject's."""
    dbs = [d for d in await src.list_databases() if d.startswith(prefix)]
    mapped, erased, left_out = mapping.source_for_db(), subjects.erased_db_names(), mapping.excluded_db_names()
    later = {mapping_mod.db_name_for(s) for s in mapping.outside_run()}       # a pilot's other mapped users
    return {"unresolved_databases": sorted(d for d in dbs if d not in mapped and d not in erased and d not in left_out
                                           and d not in later),
            "outside_run_databases": sorted(d for d in dbs if d in later and d not in mapped),
            "erased_databases_present": sorted(d for d in dbs if d in erased),
            "excluded_databases": {d: mapping.excluded[left_out[d]] for d in sorted(dbs) if d in left_out}}


async def _personal_db(args, settings, mapping, subjects, log, run_id, dry_run: bool) -> dict[str, Any]:
    if settings.src_arcade is None:
        raise SystemExit("SRC_ARCADEDB_URL is not set")
    if not dry_run and settings.dst_arcade is None:
        raise SystemExit("DST_ARCADEDB_URL is not set")
    src = Arcade(settings.src_arcade, settings.http_timeout)
    dst = Arcade(settings.dst_arcade, settings.http_timeout) if settings.dst_arcade else None
    provision = (personal_db.m25_provisioner(settings.dst_personal_db_url, settings.http_timeout)
                 if settings.dst_personal_db_url else None)
    try:
        out: dict[str, Any] = await _discover(src, mapping, subjects, args.source_db_prefix)
        users = []
        for source_user in sorted(mapping.pairs):
            d = subjects_mod.decide(source_user, mapping, subjects, args.allow_restricted)
            if d.action != "migrate":
                users.append({"store": "arcadedb_personal", "source_user": source_user, "target_user": d.target,
                              "status": d.action, "reason": d.reason})
                log.event("arcadedb_user", level="warning", source=user_ref(source_user), status=d.action, why=d.reason)
                continue
            m = personal_db.UserMigration(src, dst, source_user, d.target, log=log, run_id=run_id, dry_run=dry_run,
                                          batch=args.batch, provision=provision, resync=args.resync)
            users.append((await m.run()).as_dict())
        out["users"] = users
        return out
    finally:
        await src.close()
        if dst is not None:
            await dst.close()


async def _postgres(args, settings, mapping, subjects, log, run_id, dry_run: bool) -> list[dict[str, Any]]:
    if not dry_run and settings.dst_pg is None:
        raise SystemExit("DST_PG_HOST is not set")
    cutoffs = await _cutoffs(settings.src_pg)
    tables = []
    kept: dict[str, set[str]] = {}                 # parent keys, shared across tables (benchmark runs -> schemas)
    for spec in postgres.TABLES:
        t = postgres.TableMigration(spec, settings.src_pg, settings.dst_pg, mapping, subjects, log=log, run_id=run_id,
                                    dry_run=dry_run, allow_restricted=args.allow_restricted, cutoffs=cutoffs,
                                    users=set(args.users) if args.users else None, batch=args.batch, kept=kept)
        tables.append((await t.run()).as_dict())
    return tables


async def _cutoffs(pg) -> dict[str, datetime]:
    conn = await postgres.connect(pg, "privacy_compliance")
    try:
        return await postgres.retention_cutoffs(conn, datetime.now(timezone.utc))
    finally:
        await conn.close()


async def _prologue(args):
    settings = config.load()
    if settings.src_pg is None:
        raise SystemExit("SRC_PG_HOST is not set (the GDPR state of every user is read from it)")
    mapping = mapping_mod.load(Path(args.mapping))
    if args.users:
        mapping = mapping.restrict(args.users)
    subjects = await subjects_mod.load(settings.src_pg)      # fail closed: no GDPR state, no migration
    run_id = _run_id()
    log = Log(run_id, Path(args.report_dir) / f"{run_id}.log.jsonl")
    return settings, mapping, subjects, run_id, log


def _header(mode: str, run_id: str, mapping, subjects, args) -> dict[str, Any]:
    return {"mode": mode, "run_id": run_id, "tool_version": TOOL_VERSION,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mapping_sha256": mapping.sha256, "mapped_users": len(mapping.pairs),
            "excluded_by_decision": dict(sorted(mapping.excluded.items())),
            "erased_subjects": len(subjects.erased), "restricted_subjects": len(subjects.restricted),
            "gdpr_tables_missing_in_source": list(subjects.missing),
            "stores": args.stores, "allow_restricted": args.allow_restricted}


def _keycloak_inputs(args, settings, need_target: bool):
    if not args.keycloak_export:
        raise SystemExit("--stores keycloak needs --keycloak-export (a kc.sh export of the v0.4 realm)")
    if need_target and settings.dst_keycloak is None:
        raise SystemExit("DST_KEYCLOAK_URL is not set")
    users = keycloak.load_export(Path(args.keycloak_export), args.keycloak_realm)
    realm = keycloak.Realm(settings.dst_keycloak, settings.http_timeout) if settings.dst_keycloak else None
    return users, realm


def _redis(url: str):
    import redis.asyncio as aioredis
    return aioredis.from_url(url, decode_responses=True)


async def _memvid(args, settings, mapping, subjects, log, run_id, *, dry_run: bool,
                  reconcile: bool = False) -> dict[str, Any]:
    if not settings.src_memvid_root or not settings.src_redis_url:
        raise SystemExit("--stores memvid needs SRC_MEMVID_ROOT and SRC_REDIS_URL")
    if (reconcile or not dry_run) and (not settings.dst_memvid_root or not settings.dst_redis_url):
        raise SystemExit("--stores memvid needs DST_MEMVID_ROOT and DST_REDIS_URL")
    src_root = Path(settings.src_memvid_root)
    dst_root = Path(settings.dst_memvid_root) if settings.dst_memvid_root else None
    conn = await postgres.connect(settings.src_pg, "privacy_compliance")
    try:
        days = await memvid.retention_days(conn)
    finally:
        await conn.close()
    if days is not None and days < 0:
        raise SystemExit(f"the memvid_sessions retention policy is {days} days: fix it in v0.4's gdpr_retention_policies")
    confirmed = getattr(args, "memvid_retention_zero_expires", False)
    if days == 0 and not confirmed and (reconcile or not dry_run):
        raise SystemExit("the memvid_sessions retention policy is 0 days: every session would be left out, though v0.4 "
                         "never purged them. Check the plan with --dry-run, then fix the policy, or confirm with "
                         "--memvid-retention-zero-expires")
    src_redis = _redis(settings.src_redis_url)
    dst_redis = _redis(settings.dst_redis_url) if settings.dst_redis_url else None
    try:
        dirs = sorted(p.name[len("user_"):] for p in src_root.iterdir() if p.is_dir() and p.name.startswith("user_"))
        out: dict[str, Any] = {"retention_days": days, "users": [],
                               "unresolved_directories": sorted(f"user_{u}" for u in dirs if u not in mapping.pairs
                                                                and u not in subjects.erased
                                                                and u not in mapping.excluded
                                                                and u not in mapping.outside_run()),
                               "outside_run_directories": sorted(f"user_{u}" for u in dirs
                                                                 if u in mapping.outside_run()),
                               "excluded_directories": {f"user_{u}": mapping.excluded[u] for u in dirs
                                                        if u in mapping.excluded}}
        left_out = Counter()
        for source_user in sorted(mapping.pairs):
            d = subjects_mod.decide(source_user, mapping, subjects, args.allow_restricted)
            if d.action != "migrate":
                out["users"].append({"store": "memvid", "source_user": source_user, "status": d.action,
                                     "reason": d.reason})
                continue
            m = memvid.MemvidMigration(src_root, dst_root, src_redis, dst_redis, source_user, d.target, log=log,
                                       run_id=run_id, dry_run=dry_run or reconcile, retention_days=days,
                                       resync=getattr(args, "resync", False) or reconcile,
                                       overwrite_existing=getattr(args, "memvid_overwrite_existing", False)
                                       and not reconcile, owner_uid=settings.dst_memvid_uid)
            plan = await m.run()
            left_out.update(users=1 if plan.retention_zero_sessions else 0, sessions=plan.retention_zero_sessions,
                            bytes=plan.retention_zero_bytes)
            if reconcile:
                entry = (await memvid.reconcile(dst_root, dst_redis, plan) if plan.status == "dry_run"
                         else {"source_user": source_user, "match": plan.status == "no_data", "status": plan.status})
                log.event("reconcile_memvid", level="info" if entry["match"] else "warning",
                          source=user_ref(source_user), match=entry["match"])
                out["users"].append(entry)
            else:
                out["users"].append(plan.as_dict())
        if days == 0:
            out["retention_zero"] = {"confirmed": confirmed, "users": left_out["users"],
                                     "sessions": left_out["sessions"], "bytes": left_out["bytes"]}
            log.event("memvid_retention_zero", level="warning", **out["retention_zero"])
        return out
    finally:
        await src_redis.aclose()
        if dst_redis is not None:
            await dst_redis.aclose()


def _lakefs_clients(cfg: dict[str, str] | None, timeout: float = 120.0, task_timeout: float = 1800.0):
    if cfg is None:
        return None, None
    lf = objects.LakeFS(objects.LakeFSEndpoint(cfg["url"], cfg["access_key"], cfg["secret_key"], cfg["repository"]),
                        timeout, task_timeout)
    return lf, objects.S3(objects.S3Endpoint(cfg["s3_url"], cfg["s3_access_key"], cfg["s3_secret_key"]), timeout)


async def _objects(args, settings, mapping, subjects, log, run_id, *, dry_run: bool,
                   reconcile: bool = False) -> dict[str, Any]:
    if settings.src_lakefs is None:
        raise SystemExit("--stores objects needs SRC_LAKEFS_URL (and SRC_S3_URL)")
    if (reconcile or not dry_run) and settings.dst_lakefs is None:
        raise SystemExit("--stores objects needs DST_LAKEFS_URL (and DST_S3_URL)")
    spec = next(s for s in postgres.TABLES if s.table == "commit_history")
    planner = postgres.TableMigration(spec, settings.src_pg, None, mapping, subjects, log=log, run_id=run_id,
                                      dry_run=True, allow_restricted=args.allow_restricted)
    conn = await postgres.connect(settings.src_pg, "asset_management")
    try:
        rows = [dict(r) for r in await conn.fetch("SELECT * FROM commit_history")]
    finally:
        await conn.close()
    if args.users:
        rows = [r for r in rows if r.get("branch") in set(args.users)]
    movers = [u for u in sorted(mapping.pairs)
              if subjects_mod.decide(u, mapping, subjects, args.allow_restricted).action == "migrate"]
    src_lf, src_s3 = _lakefs_clients(settings.src_lakefs, settings.http_timeout, settings.lakefs_task_timeout)
    dst_lf, dst_s3 = _lakefs_clients(settings.dst_lakefs, settings.http_timeout, settings.lakefs_task_timeout)
    dst_ns = (settings.dst_lakefs or {}).get("namespace") or None
    try:
        graft = getattr(args, "graft_refs", False) and not reconcile
        if graft and dst_lf is None:
            raise SystemExit("--graft-refs needs DST_LAKEFS_URL (and DST_S3_URL)")
        m = objects.ObjectsMigration(rows, movers, planner.plan_row, src_lf, src_s3, dst_lf, dst_s3, log=log,
                                     dry_run=dry_run or reconcile,
                                     restore_refs=getattr(args, "restore_refs", False) and not reconcile,
                                     dst_namespace=dst_ns, graft_refs=graft,
                                     branch_names={u: mapping.target(u) for u in movers})
        plan = await m.run()
        if not reconcile:
            return plan.as_dict()
        if plan.status != "dry_run":
            return {"store": "lakefs_objects", "match": False, "status": plan.status, "reason": plan.reason}
        src_ns = (await src_lf.info())["storage_namespace"]
        ns = ((await dst_lf.info()) or {}).get("storage_namespace") or dst_ns or src_ns
        src_bucket, src_prefix = objects.split_namespace(src_ns)
        source_keys = {k[len(src_prefix):] for k, _ in await src_s3.keys(src_bucket, f"{src_prefix}data/")}
        entry = await objects.reconcile(dst_lf, dst_s3, plan, ns, source_keys)
        log.event("reconcile_objects", level="info" if entry["match"] else "warning", match=entry["match"])
        return entry
    finally:
        await src_lf.close()
        if dst_lf is not None:
            await dst_lf.close()


def _hold_run_lock(report_dir: Path):
    """One run at a time per report directory: two runs over the same users would copy into the same targets at
    once (the claims only make the *first* claim of a target exclusive). flock is released when the process ends,
    a crash included, so a stale lock never needs clearing."""
    report_dir.mkdir(parents=True, exist_ok=True)
    fh = open(report_dir / ".run.lock", "w")       # noqa: SIM115 -- held open for the whole run
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another run is in progress ({report_dir / '.run.lock'}); wait for it to finish") from None
    return fh


async def cmd_run(args) -> int:
    lock = None if args.dry_run else _hold_run_lock(Path(args.report_dir))   # a dry run writes nothing
    try:
        return await _run(args)
    finally:
        if lock is not None:
            lock.close()


async def _run(args) -> int:
    settings, mapping, subjects, run_id, log = await _prologue(args)
    mode = "dry_run" if args.dry_run else "run"
    report = _header(mode, run_id, mapping, subjects, args)
    log.event("start", mode=mode, mapped_users=len(mapping.pairs), stores=args.stores)
    ok = True
    if "keycloak" in args.stores:                   # first: the accounts must exist before anything else moves
        users, realm = _keycloak_inputs(args, settings, need_target=not args.dry_run)
        try:
            kc = await keycloak.KeycloakMigration(users, realm, mapping, subjects, log=log, dry_run=args.dry_run,
                                                  allow_restricted=args.allow_restricted,
                                                  only=set(args.users) if args.users else None,
                                                  drop_attributes=set(args.keycloak_drop_attribute or []),
                                                  overwrite_existing=args.keycloak_overwrite_existing).run()
        finally:
            if realm is not None:
                await realm.close()
        report["keycloak"] = kc.as_dict()
        ok &= kc.status in ("done", "dry_run") and not kc.conflicts and (bool(args.users) or not kc.stopped_users)
    if "objects" in args.stores:                    # before the tables: rows should not point at missing files
        report["objects"] = await _objects(args, settings, mapping, subjects, log, run_id, dry_run=args.dry_run)
        ok &= report["objects"]["status"] in ("done", "dry_run", "no_data") and not report["objects"]["missing_in_source"]
        ok &= bool(args.users) or not report["objects"]["stopped_users"]
    if "memvid" in args.stores:
        report["memvid"] = await _memvid(args, settings, mapping, subjects, log, run_id, dry_run=args.dry_run)
        ok &= all(u["status"] in OK_USER and not u.get("conflicts") for u in report["memvid"]["users"])
        ok &= report["memvid"].get("retention_zero", {}).get("confirmed", True)
        ok &= bool(args.users) or not report["memvid"]["unresolved_directories"]
    if "personal_db" in args.stores:
        report["personal_db"] = await _personal_db(args, settings, mapping, subjects, log, run_id, args.dry_run)
        ok &= all(u["status"] in OK_USER for u in report["personal_db"]["users"])
        # A pilot (--users) leaves the other databases for later; only a full run must account for all.
        ok &= bool(args.users) or not report["personal_db"]["unresolved_databases"]
    if "postgres" in args.stores:
        report["postgres"] = await _postgres(args, settings, mapping, subjects, log, run_id, args.dry_run)
        # a pilot reads only its own users' rows (and ownerless ones), so stopped_users are unmapped owners in any run
        ok &= all(t["status"] in OK_TABLE and not t["stopped_users"] and not t["conflicts"] for t in report["postgres"])
    report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["ok"] = ok
    path = _write_report(Path(args.report_dir), run_id, mode, report)
    log.event("finish", mode=mode, ok=ok, report=str(path))
    log.close()
    return 0 if ok else 2


async def cmd_reconcile(args) -> int:
    settings, mapping, subjects, run_id, log = await _prologue(args)
    report = _header("reconcile", run_id, mapping, subjects, args)
    ok = True
    if "keycloak" in args.stores:
        users, realm = _keycloak_inputs(args, settings, need_target=True)
        try:
            plan = await keycloak.KeycloakMigration(users, realm, mapping, subjects, log=log, dry_run=True,
                                                    allow_restricted=args.allow_restricted, compare_target=False,
                                                    only=set(args.users) if args.users else None,
                                                    drop_attributes=set(args.keycloak_drop_attribute or [])).run()
            entry = await keycloak.reconcile(realm, plan, subjects, users, mapping, args.allow_restricted)
        finally:
            await realm.close()
        log.event("reconcile_keycloak", level="info" if entry["match"] else "warning", match=entry["match"])
        ok &= entry["match"]
        report["keycloak"] = entry
    if "objects" in args.stores:
        report["objects"] = await _objects(args, settings, mapping, subjects, log, run_id, dry_run=True, reconcile=True)
        ok &= report["objects"]["match"]
    if "memvid" in args.stores:
        report["memvid"] = await _memvid(args, settings, mapping, subjects, log, run_id, dry_run=True, reconcile=True)
        ok &= all(u.get("match", True) for u in report["memvid"]["users"])
    if "personal_db" in args.stores:
        if settings.src_arcade is None or settings.dst_arcade is None:
            raise SystemExit("reconcile needs SRC_ARCADEDB_URL and DST_ARCADEDB_URL")
        src, dst = Arcade(settings.src_arcade, settings.http_timeout), Arcade(settings.dst_arcade, settings.http_timeout)
        try:
            targets = {mapping_mod.db_name_for(t) for t in mapping.pairs.values()}
            existing = set(await dst.list_databases())
            users = []
            for source_user in sorted(mapping.pairs):
                d = subjects_mod.decide(source_user, mapping, subjects, args.allow_restricted)
                if d.action != "migrate":
                    continue
                plan = await personal_db.UserMigration(src, None, source_user, d.target, log=log, run_id=run_id,
                                                       dry_run=True, batch=args.batch).run()
                entry = {"source_user": source_user, "target_user": d.target, "plan_status": plan.status}
                if plan.status == "no_data":
                    users.append(entry)
                    continue
                if plan.target_database not in existing:
                    entry.update(match=False, reason="target database does not exist")
                else:
                    entry.update(personal_db.compare(plan, await personal_db.target_hashes(dst, plan.target_database)))
                    others = sorted((targets & existing) - {plan.target_database})[:args.sample_databases]
                    entry["access"] = await personal_db.sample_access(dst, plan, others, per_type=args.sample)
                    entry["match"] = entry["match"] and not entry["access"]["failures"]
                log.event("reconcile_user", level="info" if entry.get("match") else "warning",
                          source=user_ref(source_user), match=entry.get("match"))
                ok &= entry.get("match", True)
                users.append(entry)
            report["personal_db"] = users
        finally:
            await src.close()
            await dst.close()
    if "postgres" in args.stores:
        if settings.dst_pg is None:
            raise SystemExit("reconcile needs DST_PG_HOST")
        cutoffs = await _cutoffs(settings.src_pg)
        tables = []
        kept: dict[str, set[str]] = {}
        for spec in postgres.TABLES:
            plan = await postgres.TableMigration(spec, settings.src_pg, None, mapping, subjects, log=log, run_id=run_id,
                                                 dry_run=True, allow_restricted=args.allow_restricted, cutoffs=cutoffs,
                                                 users=set(args.users) if args.users else None, kept=kept).run()
            if plan.status == "no_data":
                continue
            entry = await postgres.reconcile_table(spec, plan, settings.dst_pg, mapping, subjects, args.sample)
            entry["excluded"] = dict(plan.excluded)
            entry["held_back"] = dict(plan.stopped_users)
            log.event("reconcile_table", level="info" if entry["match"] else "warning", store=spec.store,
                      match=entry["match"])
            ok &= entry["match"]
            tables.append(entry)
        report["postgres"] = tables
    report["ok"] = ok
    path = _write_report(Path(args.report_dir), run_id, "reconcile", report)
    log.event("finish", mode="reconcile", ok=ok, report=str(path))
    log.close()
    return 0 if ok else 2


async def _section(out: dict[str, Any], name: str, coro) -> None:
    """One store's figures; a store that cannot be read is noted, not fatal (measure is a survey)."""
    try:
        out[name] = await coro
    except Exception as exc:                          # noqa: BLE001
        out[name] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


async def cmd_measure(args) -> int:
    settings = config.load()
    out: dict[str, Any] = {"measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if settings.src_memvid_root:
        await _section(out, "memvid", measure.memvid(Path(settings.src_memvid_root), settings.src_redis_url))
    if settings.src_lakefs:
        src_lf, src_s3 = _lakefs_clients(settings.src_lakefs, settings.http_timeout, settings.lakefs_task_timeout)
        try:
            await _section(out, "objects", measure.objects(src_lf, src_s3, settings.src_pg))
        finally:
            await src_lf.close()
    if args.keycloak_export:
        await _section(out, "keycloak", measure.keycloak(Path(args.keycloak_export), args.keycloak_realm))
    if settings.src_arcade:
        src = Arcade(settings.src_arcade, settings.http_timeout)
        try:
            dbs = {}
            for db in sorted(d for d in await src.list_databases() if d.startswith(args.source_db_prefix)):
                dbs[db] = {t: await src.count(db, t) for t in sorted(await src.types(db))}
            # database names are user_<sub>: report the spread, never the names
            sizes = sorted((sum(c.values()) for c in dbs.values()), reverse=True)
            out["arcadedb"] = {"databases": len(dbs), "records_by_type": _sum(dbs.values()),
                               "records_total": sum(sizes), "largest_databases_records": sizes[:5],
                               "empty_databases": sum(1 for n in sizes if n == 0)}
        finally:
            await src.close()
    if settings.src_pg:
        tables: dict[str, Any] = {}
        sizes: dict[str, int] = {}
        for spec in postgres.TABLES:
            try:
                conn = await postgres.connect(settings.src_pg, spec.database)
            except Exception as exc:              # noqa: BLE001
                tables[spec.store] = f"unreachable: {type(exc).__name__}"
                continue
            try:
                exists = await conn.fetchval("SELECT to_regclass($1)", f"public.{spec.table}")
                tables[spec.store] = (await conn.fetchval(f"SELECT count(*) FROM {postgres._q(spec.table)}")  # nosec B608 -- table name from TABLES, quoted by _q()
                                      if exists else "absent")
                sizes[spec.database] = await conn.fetchval("SELECT pg_database_size(current_database())")
            finally:
                await conn.close()
        out["postgres_rows"] = tables
        out["postgres_database_bytes"] = sizes
    print(json.dumps(out, indent=2))
    return 0


def _sum(per_db) -> dict[str, int]:
    total: dict[str, int] = {}
    for counts in per_db:
        for t, n in counts.items():
            total[t] = total.get(t, 0) + n
    return total


def cmd_inventory(args) -> int:
    doc = inventory.load(Path(args.file)) if args.file else inventory.load()
    bad = inventory.problems(doc)
    for line in inventory.summary(doc):
        print(line)
    for p in bad:
        print(f"PROBLEM {p}", file=sys.stderr)
    return 2 if bad else 0


def cmd_keycloak_mapping(args) -> int:
    """A draft identity mapping (every account to itself) from a kc.sh export, for review and approval."""
    users = keycloak.load_export(Path(args.export), args.realm)
    print("# Draft from a Keycloak export: every account keeps its id. Review before use -- erased users are")
    print("# refused at run time anyway; remove anyone who must not move.")
    print("source_user_id,target_user_id")
    for u in sorted(users, key=lambda u: u.get("username") or ""):
        if not u.get("serviceAccountClientId"):
            print(f"{u['id']},{u['id']}")
    return 0


def cmd_config_diff(args) -> int:
    d = envdiff.diff_files(Path(args.source), Path(args.target))
    print(json.dumps({k: v for k, v in d.items() if k != "unchanged"} | {"unchanged": len(d["unchanged"])}, indent=2))
    return 2 if d["secrets_reused"] else 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m app", description="RAPTOR v0.4 -> v0.5 migration (V05-12)")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--mapping", required=True, help="CSV: source_user_id,target_user_id")
        sp.add_argument("--users", nargs="+", help="only these source users (pilot or resume)")
        sp.add_argument("--stores", nargs="+", choices=STORES, default=list(DEFAULT_STORES))
        sp.add_argument("--keycloak-export", help="kc.sh export of the v0.4 realm (a file, or a directory of them)")
        sp.add_argument("--keycloak-realm", default="dhtsolution")
        sp.add_argument("--keycloak-drop-attribute", action="append",
                        help="a user attribute the target realm may drop (repeatable; reported per user)")
        sp.add_argument("--keycloak-overwrite-existing", action="store_true",
                        help="replace a target account that has the same id and username with the v0.4 one "
                             "(e.g. a realm-import seed user whose password v0.4 users changed)")
        sp.add_argument("--allow-restricted", action="store_true",
                        help="also move personal data of users under a GDPR Art. 18 restriction")
        sp.add_argument("--memvid-retention-zero-expires", action="store_true",
                        help="a 0-day memvid_sessions policy really means every session has expired: leave them out")
        sp.add_argument("--batch", type=int, default=200)
        sp.add_argument("--report-dir", default="reports")
        sp.add_argument("--source-db-prefix", default="user_", help="which source ArcadeDB databases are user data")

    r = sub.add_parser("run", help="migrate, or plan with --dry-run")
    common(r)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--resync", action="store_true", help="apply the source again to users already completed")
    r.add_argument("--memvid-overwrite-existing", action="store_true",
                   help="memvid: move target files this migration did not write (and their session index) "
                        "aside to <root>/.migration-replaced/ instead of stopping")
    refs = r.add_mutually_exclusive_group()
    refs.add_argument("--restore-refs", action="store_true",
                      help="objects: also restore the lakeFS history into v0.5 (once, in the freeze)")
    refs.add_argument("--graft-refs", action="store_true",
                      help="objects: write the migrated users' lakeFS history into a v0.5 repository already in use")
    c = sub.add_parser("reconcile", help="compare source and target")
    common(c)
    c.add_argument("--sample", type=int, default=3, help="access spot-checks per type / rows per table")
    c.add_argument("--sample-databases", type=int, default=3, help="other tenants to check each sample against")
    m = sub.add_parser("measure", help="count what the source stores hold (read-only)")
    m.add_argument("--source-db-prefix", default="user_")
    m.add_argument("--keycloak-export", help="also count the accounts in a kc.sh export")
    m.add_argument("--keycloak-realm", default="dhtsolution")
    i = sub.add_parser("inventory", help="check the store classification")
    i.add_argument("--file")
    k = sub.add_parser("keycloak-mapping", help="draft an identity mapping from a kc.sh export")
    k.add_argument("export")
    k.add_argument("--realm", default="dhtsolution")
    d = sub.add_parser("config-diff", help="compare two .env files without printing values")
    d.add_argument("source")
    d.add_argument("target")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "inventory":
        return cmd_inventory(args)
    if args.command == "config-diff":
        return cmd_config_diff(args)
    if args.command == "keycloak-mapping":
        return cmd_keycloak_mapping(args)
    try:
        if args.command == "run":
            return asyncio.run(cmd_run(args))
        if args.command == "reconcile":
            return asyncio.run(cmd_reconcile(args))
        return asyncio.run(cmd_measure(args))
    except mapping_mod.MappingError as exc:
        for problem in exc.problems:
            print(f"mapping: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
