"""One coroutine per store: open its endpoints, run its module, return (report entry, check).

Each returns lists under "_"-prefixed keys; rollback.py writes them as 0600 files. Store
specifics (tables, keys, paths) live in the store's own module, not here.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import asyncpg

from app import (
    replay_keycloak,
    replay_memvid,
    replay_objects,
    reverse_personal_db,
    reverse_postgres,
    rules,
    verify,
)
from app import (
    subjects as subjects_mod,
)
from app.arcade import Arcade
from app.pace import Pace


def _redis(url: str):
    import redis.asyncio as aioredis
    return aioredis.from_url(url, decode_responses=True)


async def arcade(args, settings, mapping, subjects) -> tuple[dict[str, Any], verify.StoreCheck]:
    """24: reverse each mapped v0.5 user's ArcadeDB database back into v0.4."""
    if settings.src_arcade is None:
        return ({"status": "skipped", "reason": "SRC_ARCADEDB_URL is not set"},
                verify.StoreCheck("arcadedb_personal", False, "SRC_ARCADEDB_URL is not set", configured=False))
    if settings.dst_arcade is None:        # a dry run too: it checks the v0.4 side the real run needs
        # a non-dry run with no v0.4 target would "reverse" rows it never writes -- skip, don't lie
        return ({"status": "skipped", "reason": "DST_ARCADEDB_URL is not set -- nothing to roll back into"},
                verify.StoreCheck("arcadedb_personal", False, "DST_ARCADEDB_URL is not set", configured=False))
    db_deleted = await subjects_mod.personal_db_deletions(settings.src_pg)
    src = Arcade(settings.src_arcade, settings.http_timeout)
    dst = Arcade(settings.dst_arcade, settings.http_timeout) if settings.dst_arcade else None
    users: list[dict[str, Any]] = []
    gone: list[str] = []
    persons_gone: list[str] = []
    content_gone: list[str] = []
    plan_hashes: dict[str, dict[str, Any]] = {}
    target_hashes: dict[str, dict[str, Any]] = {}
    plan_edges: dict[str, set[str]] = {}
    target_edges: dict[str, set[str]] = {}
    try:
        for v05_user in sorted(set(mapping.pairs.values())):
            d = rules.decide(v05_user, mapping, subjects, args.allow_restricted)
            if d.action != "reverse":
                users.append({"store": "arcadedb_personal", "source_user": v05_user, "status": d.action,
                              "reason": d.reason})
                continue
            held = "module_25" in subjects.unfinished.get(v05_user, ())
            m = reverse_personal_db.ReverseUser(src, dst, v05_user, d.target, dry_run=args.dry_run,
                                                provision_url=settings.dst_personal_db_url,
                                                timeout=settings.http_timeout,
                                                skip_types=reverse_personal_db.FACE_LAYER if held else frozenset())
            try:
                res = await m.run()
            except reverse_personal_db.MisdirectedProvision as exc:
                users.append({"store": "arcadedb_personal", "source_user": v05_user, "status": "stopped",
                              "reason": str(exc)})
                break                       # every later user would be provisioned there too
            users.append(res.as_dict())
            if res.gone_on_v05 and v05_user in db_deleted:
                gone.append(d.target)       # v0.5 recorded the delete; v0.4 still has the database
            if not args.dry_run and dst is not None and res.status == "done":
                for t, recs in res.plan_hashes.items():
                    plan_hashes.setdefault(t, {}).update({f"{v05_user}|{k}": v for k, v in recs.items()})
                for e, xs in res.plan_edges.items():
                    plan_edges.setdefault(e, set()).update({f"{v05_user}|{x}" for x in xs})
                try:
                    records, edges = await m.target_state()
                except Exception as exc:                 # noqa: BLE001 -- one user's re-query must not lose the others
                    users[-1].update(status="failed", reason=f"v0.4 re-query: {type(exc).__name__}: {exc}")
                    records, edges = {}, {}
                for t, digests in records.items():
                    target_hashes.setdefault(t, {}).update({f"{v05_user}|{k}": v for k, v in digests.items()})
                # a person v0.5 soft-deleted (orphaned here) that v0.4 still holds: kept, listed
                persons_gone += [f"{d.target}\t{k}" for k in records.get("Identity", {})
                                 if k in m.deleted_identities]
                # moderated or expired on v0.5, still served by v0.4's copy: kept, listed
                content_gone += [f"{d.target}\t{t}\t{k}" for t, ks in sorted(m.content_gone.items())
                                 for k in sorted(ks) if k in records.get(t, {})]
                content_gone += [f"{d.target}\t{x}" for x in m.edges_gone_held]
                for e, xs in edges.items():
                    target_edges.setdefault(e, set()).update({f"{v05_user}|{x}" for x in xs})
    finally:
        await src.close()
        if dst is not None:
            await dst.close()
    if args.dry_run:
        check = verify.StoreCheck("arcadedb_personal", False,
                                  "dry run -- nothing written, no round-trip to verify", configured=False)
    else:
        check = verify.check_arcade(plan_hashes, target_hashes, plan_edges, target_edges)
    return {"users": users, "_gone": gone, "_persons_gone": persons_gone, "_content_gone": content_gone}, check


async def postgres(args, settings, mapping, subjects) -> tuple[dict[str, Any], verify.StoreCheck]:
    """03: reverse each v0.4 table's v0.5 rows back into v0.4."""
    if settings.src_pg is None:
        return ({"status": "skipped", "reason": "SRC_PG_HOST is not set"},
                verify.StoreCheck("postgres", False, "SRC_PG_HOST is not set", configured=False))
    if settings.dst_pg is None:
        return ({"status": "skipped", "reason": "DST_PG_HOST is not set -- nothing to roll back into"},
                verify.StoreCheck("postgres", False, "DST_PG_HOST is not set", configured=False))
    tables: list[dict[str, Any]] = []
    retire: list[tuple[str, str, str]] = []
    plan_pairs: dict[str, str] = {}
    target_rows: dict[str, str] = {}
    kept: dict[str, set[str]] = {}       # shared so benchmark_runs sees which schemas reverse
    for spec in reverse_postgres.TABLES:
        t = reverse_postgres.TableReverse(spec, settings.src_pg, settings.dst_pg, mapping, subjects,
                                          dry_run=args.dry_run, allow_restricted=args.allow_restricted,
                                          kept=kept)
        res = await t.run()
        tables.append(res.as_dict())
        retire += res.retire
        if not args.dry_run and res.status == "done":   # a failed table's partial plan would poison the check
            for k, v in res.plan_pairs.items():
                plan_pairs[f"{spec.store}|{k}"] = v
            for k, v in res.target_rows.items():
                target_rows[f"{spec.store}|{k}"] = v
    if args.dry_run:
        check = verify.StoreCheck("postgres", False,
                                  "dry run -- nothing written, no round-trip to verify", configured=False)
    else:
        check = verify.check_postgres(plan_pairs, target_rows)
    return {"tables": tables, "_retire": retire}, check


async def mcp_agent_owners(url: str) -> dict[str, str]:
    """v0.4 Module 27: which v0.4 id registered each agent client (mcp:agent-owner:<client_id>,
    the registrant's JWT sub). Read only."""
    prefix = "mcp:agent-owner:"
    redis = _redis(url)
    try:
        keys = [k async for k in redis.scan_iter(match=f"{prefix}*", count=500)]
        values = await redis.mget(keys) if keys else []
    finally:
        await redis.aclose()
    return {k[len(prefix):]: v for k, v in zip(keys, values) if v and v != "unknown"}


async def keycloak(args, settings, mapping, subjects) -> tuple[dict[str, Any], verify.StoreCheck]:
    """06: replay the v0.5 Keycloak export into the v0.4 realm."""
    if not args.keycloak_export:
        return ({"status": "skipped", "reason": "--keycloak-export is not set"},
                verify.StoreCheck("keycloak_users", False, "--keycloak-export is not set", configured=False))
    if settings.dst_keycloak is None:
        return ({"status": "skipped", "reason": "DST_KEYCLOAK_URL is not set"},
                verify.StoreCheck("keycloak_users", False, "DST_KEYCLOAK_URL is not set", configured=False))
    kc = settings.dst_keycloak
    export = Path(args.keycloak_export)
    if not os.access(export, os.R_OK | (os.X_OK if export.is_dir() else 0)):
        # glob() on a directory it cannot list returns nothing: read as "0 users", the wrong cause
        return ({"status": "failed", "reason": f"cannot read the export {export} as uid {os.geteuid()}"},
                verify.StoreCheck("keycloak_users", False, f"export {export} unreadable"))
    users = replay_keycloak.load_export(export, kc.realm)
    if not users:
        # an export that loads zero users means the realm name does not match the files --
        # a "done" run with no accounts would leave nobody able to sign in to v0.4
        return ({"status": "failed", "reason": f"the export loaded 0 users for realm {kc.realm!r} "
                                               f"-- expected files matching {kc.realm}-*.json"},
                verify.StoreCheck("keycloak_users", False,
                                  f"export loaded 0 users for realm {kc.realm!r}"))
    mcp_owners, mcp_error = None, None
    if settings.dst_mcp_redis_url:
        try:
            mcp_owners = await mcp_agent_owners(settings.dst_mcp_redis_url)
        except Exception as exc:            # noqa: BLE001 -- the accounts must still be disabled
            mcp_error = f"MCP owners unreadable ({type(exc).__name__}): agent clients not disabled"
    realm = replay_keycloak.Realm(kc.url, kc.realm, kc.admin_user, kc.admin_password,
                                  admin_realm=kc.admin_realm, admin_client=kc.admin_client,
                                  timeout=settings.http_timeout)
    try:
        m = replay_keycloak.ReplayKeycloak(users, realm, mapping, subjects, dry_run=args.dry_run,
                                           allow_restricted=args.allow_restricted, mcp_owners=mcp_owners)
        res = await m.run()
    finally:
        await realm.close()
    if mcp_error:
        res.disable_failed.append(mcp_error)       # fails the leg below, like any account left enabled
    if args.dry_run and res.conflicts:
        # the gate before the real run: the same conflicts would fail it after objects were written
        check = verify.StoreCheck("keycloak_users", False,
                                  f"dry run: {len(res.conflicts)} conflict(s) the real run would fail on")
    elif args.dry_run:
        check = verify.StoreCheck("keycloak_users", False,
                                  "dry run -- nothing written, no round-trip to verify", configured=False)
    elif res.status in ("failed", "stopped"):
        # a failed or stopped replay leaves planned partial and target_current empty --
        # verifying it would report spurious missing accounts; the leg's own status carries
        # the real reason
        check = verify.StoreCheck("keycloak_users", False,
                                  f"replay {res.status}: {res.reason or 'no round-trip to verify'}")
    else:
        check = verify.check_keycloak(res.planned, res.target_current)
        if res.conflicts:
            # a conflicted account was never rolled back -- the round-trip check cannot see it,
            # so the conflict itself fails the leg (those users have no working v0.4 account)
            check = verify.StoreCheck("keycloak_users", False,
                                      f"{len(res.conflicts)} conflict(s), those accounts were not "
                                      f"rolled back; {check.detail}")
    if res.links_lost:
        check = verify.StoreCheck("keycloak_users", False,
                                  f"{len(res.links_lost)} sign-in link(s) lost on overwrite; {check.detail}")
    if res.disable_failed:
        check = verify.StoreCheck("keycloak_users", False,
                                  f"{len(res.disable_failed)} account(s) not disabled; {check.detail}")
    out = res.as_dict()
    out["_disabled"] = [f"{u}\t{why}" for u, why in res.disabled]
    out["_clients_disabled"] = [f"{c}\t{u}" for c, u in res.clients_disabled]
    return out, check


async def memvid(args, settings, mapping, subjects) -> tuple[dict[str, Any], verify.StoreCheck]:
    """26: replay each mapped v0.5 user's MemVID files and session index into v0.4."""
    if not settings.src_memvid_root or not settings.src_redis_url:
        return ({"status": "skipped", "reason": "SRC_MEMVID_ROOT / SRC_REDIS_URL is not set"},
                verify.StoreCheck("memvid", False, "SRC_MEMVID_ROOT / SRC_REDIS_URL is not set", configured=False))
    if not settings.dst_memvid_root or not settings.dst_redis_url:
        # both halves of the v0.4 target are required: files without the session index are
        # invisible to Module 26, so a half-configured leg is skipped, not run into an error
        missing = "DST_MEMVID_ROOT" if not settings.dst_memvid_root else "DST_REDIS_URL"
        return ({"status": "skipped", "reason": f"{missing} is not set -- nothing to replay into"},
                verify.StoreCheck("memvid", False, f"{missing} is not set", configured=False))
    src_redis = dst_redis = None
    src_root = Path(settings.src_memvid_root)
    dst_root = Path(settings.dst_memvid_root) if settings.dst_memvid_root else None
    users: list[dict[str, Any]] = []
    aside: list[str] = []
    plan_files: dict[str, dict[str, Any]] = {}
    target_files: dict[str, str] = {}
    plan_sessions: dict[str, Any] = {}
    target_sessions: set[str] = set()
    try:
        src_redis = _redis(settings.src_redis_url)
        dst_redis = _redis(settings.dst_redis_url) if settings.dst_redis_url else None
        for v05_user in sorted(set(mapping.pairs.values())):
            d = rules.decide(v05_user, mapping, subjects, args.allow_restricted)
            if d.action != "reverse":
                users.append({"store": "memvid", "source_user": v05_user, "status": d.action,
                              "reason": d.reason})
                continue
            if "module_26" in subjects.unfinished.get(v05_user, ()):
                # memory consent withdrawn but not yet deleted on v0.5: not carried back
                users.append({"store": "memvid", "source_user": v05_user, "status": "held_back",
                              "reason": "withdrawal_unfinished"})
                continue
            m = replay_memvid.ReplayMemvid(src_root, dst_root, src_redis, dst_redis, v05_user, d.target,
                                           dry_run=args.dry_run, owner_uid=settings.dst_memvid_uid)
            res = await m.run()
            users.append(res.as_dict())
            aside += res.set_aside
            if not args.dry_run and dst_root is not None and res.status == "done":
                for rel, want in res.files.items():
                    plan_files[f"{v05_user}|{rel}"] = want
                for sid, e in res.sessions.items():
                    plan_sessions[f"{v05_user}|{sid}"] = e
                try:
                    tf, ts = await m.target_state()
                except Exception as exc:                 # noqa: BLE001 -- one user's re-query must not lose the others
                    users[-1].update(status="failed", reason=f"v0.4 re-query: {type(exc).__name__}: {exc}")
                    tf, ts = {}, set()
                for rel, digest in tf.items():
                    target_files[f"{v05_user}|{rel}"] = digest
                for sid in ts:
                    target_sessions.add(f"{v05_user}|{sid}")
    finally:
        if src_redis is not None:
            await src_redis.aclose()
        if dst_redis is not None:
            await dst_redis.aclose()
    if args.dry_run:
        check = verify.StoreCheck("memvid", False,
                                  "dry run -- nothing written, no round-trip to verify", configured=False)
    else:
        check = verify.check_memvid(plan_files, target_files, plan_sessions, target_sessions)
    return {"users": users, "_set_aside": aside}, check


async def objects(args, settings, mapping, subjects) -> tuple[dict[str, Any], verify.StoreCheck]:
    """04: replay v0.5's Module 04 objects and lakeFS history into v0.4."""
    if settings.src_lakefs is None or settings.dst_lakefs is None:
        return ({"status": "skipped", "reason": "SRC_LAKEFS_URL / DST_LAKEFS_URL is not set"},
                verify.StoreCheck("lakefs_objects", False, "SRC_LAKEFS_URL / DST_LAKEFS_URL is not set",
                                  configured=False))
    for side, cfg in (("SRC", settings.src_lakefs), ("DST", settings.dst_lakefs)):
        lack = [f"{side}_{n}" for n, v in (("LAKEFS_ACCESS_KEY", cfg["access_key"]),
                                           ("LAKEFS_SECRET_KEY", cfg["secret_key"]),
                                           ("S3_URL", cfg["s3_url"]), ("S3_ACCESS_KEY", cfg["s3_access_key"]),
                                           ("S3_SECRET_KEY", cfg["s3_secret_key"])) if not v]
        if lack:
            # the S3 half defaults to empty and would fail deep in boto3 mid-transfer; name it up front
            names = ", ".join(lack)
            return ({"status": "skipped", "reason": f"{names} not set"},
                    verify.StoreCheck("lakefs_objects", False, f"{names} not set", configured=False))
    if settings.src_pg is None:
        return ({"status": "skipped", "reason": "SRC_PG_HOST is not set (commit_history lives there)"},
                verify.StoreCheck("lakefs_objects", False, "SRC_PG_HOST is not set", configured=False))
    try:
        conn = await reverse_postgres.connect(settings.src_pg, "asset_management")
        try:
            rows = [dict(r) for r in await conn.fetch("SELECT * FROM commit_history")]
        finally:
            await conn.close()
    except (asyncpg.InvalidCatalogNameError, asyncpg.UndefinedTableError):
        # module 04 was never deployed on this host -- a legitimately absent store, which the
        # 03 leg already treats as no_data rather than a failure
        return ({"status": "no_data", "reason": "asset_management / commit_history is not in the source"},
                verify.StoreCheck("lakefs_objects", False,
                                  "asset_management / commit_history is not in the source", configured=False, empty=True))
    # identity photos sit under both subs: the forward move preserved the relative path, so the
    # migrated ones are at identity/<v04sub>/, while v0.5's module 04 writes new ones at
    # identity/<v05sub>/ -- and the reversed Face records point at whichever wrote them
    users = rules.identity_subs(mapping, subjects, args.allow_restricted)
    src_cfg, dst_cfg = settings.src_lakefs, settings.dst_lakefs
    # the S3 clients validate their endpoint at construction and can raise -- built first,
    # so a malformed URL cannot leak the httpx clients the finally below would close
    src_s3 = replay_objects.S3(replay_objects.S3Endpoint(src_cfg["s3_url"], src_cfg["s3_access_key"],
                                                         src_cfg["s3_secret_key"]), timeout=settings.http_timeout)
    dst_s3 = replay_objects.S3(replay_objects.S3Endpoint(dst_cfg["s3_url"], dst_cfg["s3_access_key"],
                                                         dst_cfg["s3_secret_key"]), timeout=settings.http_timeout)
    src = replay_objects.LakeFS(src_cfg["url"], src_cfg["access_key"], src_cfg["secret_key"],
                                repository=src_cfg["repository"], timeout=settings.http_timeout,
                                task_timeout=settings.lakefs_task_timeout)
    dst = replay_objects.TargetLakeFS(dst_cfg["url"], dst_cfg["access_key"], dst_cfg["secret_key"],
                                      repository=dst_cfg["repository"], timeout=settings.http_timeout,
                                      task_timeout=settings.lakefs_task_timeout)
    try:
        m = replay_objects.ReplayObjects(rows, users, mapping, subjects, src, src_s3, dst, dst_s3,
                                         dry_run=args.dry_run, allow_restricted=args.allow_restricted,
                                         dst_namespace=dst_cfg.get("namespace"),
                                         accept_missing=getattr(args, "accept_missing_in_source", False),
                                         concurrency=settings.object_concurrency,
                                         pace=Pace(settings.object_mbps, guard=settings.pressure_guard,
                                                   psi_limit=settings.guard_psi,
                                                   dirty_mb=settings.guard_dirty_mb,
                                                   max_pause=settings.guard_max_pause,
                                                   concurrency=settings.object_concurrency))
        res = await m.run()
        if args.dry_run:
            check = verify.StoreCheck("lakefs_objects", False,
                                      "dry run -- nothing written, no round-trip to verify", configured=False)
        elif res.status in ("stopped", "failed", "no_data"):
            # a stopped/failed replay's plan is partial or empty; no_data on a configured leg means
            # the source repository is missing -- neither may be excluded from the verdict
            check = verify.StoreCheck("lakefs_objects", False,
                                      f"replay {res.status}: {res.reason or 'no round-trip to verify'}")
        else:
            # before the clients close: unresolved() stats each path@commit through v0.4's lakeFS
            try:
                check = verify.check_lakefs(res.planned, await m.target_state(), res.refs.get("status", "missing"),
                                            await m.unresolved())
            except Exception as exc:                     # noqa: BLE001 -- keep the replay's own report
                check = verify.StoreCheck("lakefs_objects", False,
                                          f"v0.4 re-query failed: {type(exc).__name__}: {exc}")
    finally:
        await src.close()
        await dst.close()
    lost = len(res.missing_in_source) + len(getattr(res, "gone_in_source", []))
    if lost and getattr(args, "accept_missing_in_source", False):
        # v0.5 cannot serve them either: accepted, listed in missing-in-source-on-v05
        check = verify.StoreCheck(check.store, check.passed,
                                  f"{check.detail}; {lost} file(s) v0.5 cannot serve, accepted",
                                  configured=check.configured, empty=check.empty)
    elif lost:
        # a row 03 writes back names a file v0.5 cannot serve: v0.4 would list an asset that 404s
        # (a dry run fails too: it is the gate before the real run)
        check = verify.StoreCheck("lakefs_objects", False,
                                  f"{lost} file(s) missing in v0.5's lakeFS or its storage; {check.detail}")
    return res.as_dict(), check


