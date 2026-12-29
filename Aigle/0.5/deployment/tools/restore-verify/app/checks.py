"""The five AC2 verifications, in AC-text order, and the verify phase that runs them. A store not in
the environment makes its check configured=False (skipped, not failed).
"""
from __future__ import annotations

import dataclasses
import hashlib
import subprocess
import time
from typing import Any

from app import hashing, probes, reporting, settings, snapshot


def _ready_deps(body: Any) -> dict[str, str]:
    """Module 13's readiness route nests the per-dependency statuses under "checks"."""
    checks = body.get("checks") if isinstance(body, dict) else None
    if not isinstance(checks, dict):
        return {}
    return {k: v for k, v in checks.items() if k in ("keycloak", "redis", "kafka")}

async def check_service_health(ep: settings.Endpoints, baseline: snapshot.Baseline) -> reporting.CheckResult:
    """1. service health — the restored gateway's /health/ready answers ok for every
    dependency (module 13 health.py: keycloak/redis/kafka, ok/down only). Grounded on
    app/core/health.py; liveness (/health) is the no-I/O 'process up' probe."""
    if not ep.gateway_url:
        return reporting.CheckResult(name="service_health", passed=False, configured=False,
                           detail="GATEWAY_URL not set — skipped")
    import httpx
    async with httpx.AsyncClient(timeout=10) as http:
        r = await http.get(f"{ep.gateway_url}/health/ready")
        try:
            body = r.json()
        except ValueError:
            body = {}        # a proxy's HTML error page -- the detail below still names the status
        deps = _ready_deps(body)
        ok = r.status_code == 200 and all(v == "ok" for v in deps.values()) and bool(deps)
        return reporting.CheckResult(name="service_health", passed=ok,
                           detail=f"HTTP {r.status_code} dependencies={deps or 'none reported'}")

def _iso_summary(iso: dict[str, Any]) -> str:
    s = f"; tenant isolation: {iso['checks']} cross-checks, {len(iso['failures'])} leak(s)"
    if iso.get("capped"):
        s += " (coverage capped)"
    if iso.get("budget_exceeded"):
        s += " -- budget exhausted, partial coverage"
    if iso["failures"]:
        s += f", e.g. {iso['failures'][0]}"
    return s

async def check_identity_boundaries(ep: settings.Endpoints, baseline: snapshot.Baseline) -> reporting.CheckResult:
    """2. identity boundaries — two parts: (a) the restored realm is the SAME realm (its UUID
    matches the baseline, not a freshly bootstrapped one), grounded on the 10-29 manual
    rehearsal + migration keycloak.py's admin base; (b) tenant isolation holds on the restored
    ArcadeDB — a record sampled from one user's database does not also appear (same unique key
    AND same content hash) in another's, adapted from migration personal_db.sample_access minus
    its MigrationLedger claim. (b) runs only when ARCADEDB_URL is set — it runs even when the
    realm half cannot, so a leak it finds still fails the run."""
    if not (ep.keycloak_url and baseline.realm_uuid):
        if not ep.keycloak_url:
            cause = "KEYCLOAK_URL not set"
        elif not baseline.captured:
            cause = "no baseline was captured in this run"
        elif any("KEYCLOAK_ADMIN_USER" in e for e in baseline.errors):
            cause = "KEYCLOAK_ADMIN_USER is not set -- the realm UUID was not captured"
        elif any("keycloak" in e for e in baseline.errors):
            cause = "the keycloak baseline leg failed (see baseline_errors)"
        else:
            cause = "baseline realm_uuid not captured"
        if not ep.arcade_url:
            return reporting.CheckResult(name="identity_boundaries", passed=False, configured=False,
                               detail=f"{cause} — skipped")
        # the isolation half needs only ArcadeDB -- a leak it finds fails the run even when
        # the realm half cannot; a clean result alone is not a pass (the realm is unverified)
        iso = await probes._tenant_isolation(ep)
        if not iso["checks"]:
            return reporting.CheckResult(name="identity_boundaries", passed=False, configured=False,
                               detail=f"{cause} — skipped")
        if iso["failures"]:
            return reporting.CheckResult(name="identity_boundaries", passed=False,
                               detail=f"{cause}{_iso_summary(iso)}")
        return reporting.CheckResult(name="identity_boundaries", passed=False, configured=False,
                           detail=f"{cause}{_iso_summary(iso)} — the realm half is unverified, not a pass")
    restored = await probes._keycloak_realm_uuid(ep)
    ok = hashing.realm_matches(baseline.realm_uuid, restored)
    detail = (f"realm uuid {'matches' if ok else 'DIFFERS'} "
              f"(baseline={baseline.realm_uuid}, restored={restored})")
    if not ok:
        return reporting.CheckResult(name="identity_boundaries", passed=False, detail=detail)
    # the realm UUID comes from the realm-import file: a fresh bootstrap has it too
    if not baseline.keycloak_users:
        return reporting.CheckResult(name="identity_boundaries", passed=False,
                                     detail=detail + "; baseline users digest not captured -- a freshly "
                                     "bootstrapped realm has the same UUID, so the realm is unverified")
    users = await probes._keycloak_users_digest(ep)
    if users != baseline.keycloak_users:
        return reporting.CheckResult(
            name="identity_boundaries", passed=False,
            detail=detail + f"; users DIFFER (baseline {baseline.keycloak_users.split(':')[0]}, "
                            f"restored {users.split(':')[0]})")
    detail += f"; users match ({users.split(':')[0]})"
    if ep.arcade_url:
        iso = await probes._tenant_isolation(ep)
        if iso["checks"] == 0:
            # a configured ArcadeDB with nothing to cross-check cannot verify the isolation
            # half -- passing on the realm UUID alone would overstate it
            n = iso.get("databases", 0)
            if not n:
                why = "no user database exists"
            elif n == 1:
                why = "only one user database exists -- nothing to cross-check against"
            elif not iso.get("sampleable"):
                why = f"{n} user databases exist but no type held a sampleable key"
            else:
                why = f"{n} user databases exist -- no cross-check was possible"
            return reporting.CheckResult(name="identity_boundaries", passed=False, configured=False,
                               detail=f"{detail}; {why} — the isolation half is unverified, skipped")
        detail += _iso_summary(iso)
        return reporting.CheckResult(name="identity_boundaries", passed=not iso["failures"], detail=detail)
    detail += "; tenant isolation skipped (ARCADEDB_URL not set)"
    return reporting.CheckResult(name="identity_boundaries", passed=True, detail=detail)

async def check_indexes(ep: settings.Endpoints, baseline: snapshot.Baseline) -> reporting.CheckResult:
    """3. indexes — the restored ArcadeDB per-type digests equal the baseline's, and module
    02's persistent Redis key count round-trips (the AC2 text pairs the two). Grounded on
    checksum.py + personal_db.compare; the Redis spot-check is _redis_key_count."""
    if not (ep.arcade_url and baseline.arcade_type_digests):
        if not ep.arcade_url:
            cause = "ARCADEDB_URL not set"
        elif any("arcadedb" in e for e in baseline.errors):
            cause = "the arcadedb baseline leg failed (see baseline_errors)"
        elif not baseline.captured:
            cause = "no baseline was captured in this run"
        else:
            cause = "the source holds no user databases with records to digest"
        return reporting.CheckResult(name="indexes", passed=False, configured=False,
                           detail=f"{cause} — skipped")
    restored = await probes._arcade_type_digests(ep)
    ok, bad = hashing.digests_match(baseline.arcade_type_digests, restored)
    detail = f"{len(restored)} types re-digested; differing={bad or 'none'}"
    if ep.redis_url and baseline.redis_key_count is not None:
        redis_now = await probes._redis_key_count(ep)
        redis_ok = redis_now == baseline.redis_key_count
        ok = ok and redis_ok
        detail += f"; redis keys baseline={baseline.redis_key_count} restored={redis_now} ({'ok' if redis_ok else 'MISMATCH'})"
    elif ep.redis_url:
        detail += "; redis spot-check unavailable (the baseline leg failed -- see baseline_errors)"
    else:
        detail += "; redis spot-check skipped (REDIS_URL not set)"
    return reporting.CheckResult(name="indexes", passed=ok, detail=detail)

async def check_privacy_audit(ep: settings.Endpoints, baseline: snapshot.Baseline) -> reporting.CheckResult:
    """4. privacy/audit data — every GDPR legal-record table holds the row count the backup
    held. Grounded on the privacy_compliance tables (SQL 002–008, 010–012) + module 33's
    audit_events."""
    if not (ep.pg_host and baseline.gdpr_counts):
        if not ep.pg_host:
            cause = "PG_HOST not set"
        elif any("privacy_compliance" in e for e in baseline.errors):
            cause = "the privacy_compliance baseline leg failed (see baseline_errors)"
        elif not baseline.captured:
            cause = "no baseline was captured in this run"
        else:
            cause = "the source holds none of the GDPR legal tables to compare"
        return reporting.CheckResult(name="privacy_audit", passed=False, configured=False,
                           detail=f"{cause} — skipped")
    restored_all = await probes._gdpr_counts(ep)
    # a table the source did not hold cannot be compared against the backup -- it is named as
    # not compared, not failed on (a fresh restore's migrations may create it); a table the
    # source held and the restore lacks still fails, through the count comparison
    restored = {t: c for t, c in restored_all.items() if t in baseline.gdpr_counts}
    ok, bad = hashing.counts_match(baseline.gdpr_counts, restored)
    detail = f"{len(baseline.gdpr_counts)} legal tables; count-mismatch={bad or 'none'}"
    absent = [t for t in settings.GDPR_LEGAL_TABLES if t not in baseline.gdpr_counts]
    if absent:
        detail += f"; absent from the source, not compared={absent}"
    return reporting.CheckResult(name="privacy_audit", passed=ok, detail=detail)

async def check_sample_audio(ep: settings.Endpoints, baseline: snapshot.Baseline) -> reporting.CheckResult:
    """5. sample audio assets — at least one retention-permitted sample is still retrievable
    after restore: the count the backup held is reproduced, AND one real WAV is fetched by its
    SeaweedFS fid through the master api (module 34 blobstore.py SeaweedFS.get: {master}
    /dir/lookup -> volume url -> GET), from inside SEAWEEDFS_FETCH_CONTAINER when set. With
    neither that nor SEAWEEDFS_MASTER_URL the check skips -- a
    count match alone is not the retrieval proof AC2 asks for; a fetch failure fails the
    check rather than crashing the run. Grounded on module 34's retention window
    (the complement of recordings_db.expired()) + blobstore.py."""
    if not (ep.pg_host and baseline.captured and baseline.audio_count is not None):
        cause = ("the realtime_audio baseline leg failed (see baseline_errors)"
                 if ep.pg_host and baseline.captured
                 and any("realtime_audio" in e for e in baseline.errors)
                 else "PG_HOST, baseline capture, or its audio count unavailable")
        return reporting.CheckResult(name="sample_audio", passed=False, configured=False,
                           detail=f"{cause} — skipped")
    if not (ep.seaweedfs_master_url or ep.seaweedfs_fetch_container):
        return reporting.CheckResult(name="sample_audio", passed=False, configured=False,
                           detail="neither SEAWEEDFS_FETCH_CONTAINER nor SEAWEEDFS_MASTER_URL is set — "
                                  "no retrieval proof possible, skipped")
    restored = await probes._audio_sample_count(ep, baseline.captured_at)
    if restored == 0 and baseline.audio_count == 0:
        # nothing permitted on either side: AC2's retrieval proof is impossible, so the check
        # skips rather than passing on a 0 == 0 count with no byte ever fetched
        return reporting.CheckResult(name="sample_audio", passed=False, configured=False,
                           detail="no retention-permitted samples on either side — retrieval proof impossible, skipped")
    ok = restored == baseline.audio_count
    detail = f"retrievable samples baseline={baseline.audio_count} restored={restored}"
    if restored >= 1:
        import httpx
        fid = await probes._audio_sample_fid(ep, baseline.captured_at)
        if fid:
            try:
                size = await probes._seaweedfs_fetch_size(ep, fid)
                fetched = size > 0
                ok = ok and fetched
                detail += f"; WAV fetch by fid {'ok' if fetched else 'EMPTY'} ({size} bytes)"
            except (httpx.HTTPError, RuntimeError, subprocess.TimeoutExpired) as exc:
                ok = False
                detail += f"; WAV fetch FAILED ({type(exc).__name__})"
        elif not ok:
            return reporting.CheckResult(name="sample_audio", passed=False, detail=detail + "; count differs")
        else:
            # every counted sample was swept since the baseline: a count alone is no retrieval proof
            return reporting.CheckResult(name="sample_audio", passed=False, configured=False,
                               detail=detail + "; no unswept sample left to fetch — retrieval proof impossible, skipped")
    else:
        detail += "; WAV fetch skipped (no permitted sample)"
    return reporting.CheckResult(name="sample_audio", passed=ok, detail=detail)

async def check_asset_files(ep: settings.Endpoints, baseline: snapshot.Baseline) -> reporting.CheckResult:
    """6. asset files -- 01 holds the bytes, 03 the commit_history row and lakeFS's refs: the
    active rows the backup held come back, and each one's primary file reads back through lakeFS
    with the md5 03 recorded (RESTORE_VERIFY_ASSET_FILES_MAX > 0: a fixed sample of that many)."""
    if not (ep.pg_host and ep.lakefs_url and baseline.assets):
        if not ep.lakefs_url:
            cause = "LAKEFS_URL not set"
        elif any("asset_management" in e for e in baseline.errors):
            cause = "the asset_management baseline leg failed (see baseline_errors)"
        else:
            cause = "PG_HOST or the baseline asset digest unavailable"
        return reporting.CheckResult(name="asset_files", passed=False, configured=False, detail=f"{cause} — skipped")
    rows = await probes._active_assets(ep)
    restored = probes._assets_key(rows)
    if restored != baseline.assets:
        return reporting.CheckResult(
            name="asset_files", passed=False,
            detail=f"active commit_history rows DIFFER (baseline {baseline.assets.split(':')[0]}, "
                   f"restored {restored.split(':')[0]})")
    if not rows:
        return reporting.CheckResult(name="asset_files", passed=False, configured=False,
                                     detail="no active asset on either side — nothing to read back, skipped")
    picked = rows
    if 0 < ep.asset_files_max < len(rows):
        picked = sorted(rows, key=lambda r: hashlib.sha256(f"{r[0]}@{r[1]}".encode()).hexdigest())[:ep.asset_files_max]
    res = await probes._asset_md5s(ep, picked)
    # a row 03 recorded no checksum or no file for reads back fine or has nothing to read: noted, not failed
    # not_read: the time budget ran out first -- unverified, so not a pass, but no sign of loss
    ok = res["differs"] == 0 and res["unreadable"] == 0 and res.get("not_read", 0) == 0
    detail = (f"{len(rows)} active rows match; read {len(picked)}"
              f"{'' if len(picked) == len(rows) else ' (sample)'}: md5_ok={res['ok']} differs={res['differs']} "
              f"unreadable={res['unreadable']} no_checksum={res['no_checksum']} no_file={res['no_file']} "
              f"retries={res.get('retried', 0)} ({res['bytes'] / 1e9:.2f} GB)")
    if res.get("not_read"):
        detail += (f"; time budget ({ep.asset_files_budget}s) spent with {res['not_read']} not read: raise "
                   f"RESTORE_VERIFY_ASSET_FILES_BUDGET or set RESTORE_VERIFY_ASSET_FILES_MAX")
    if res["failures"]:
        detail += "; " + "; ".join(res["failures"][:5])
    return reporting.CheckResult(name="asset_files", passed=ok, detail=detail)

async def phase_verify(ep: settings.Endpoints, baseline: snapshot.Baseline, report: reporting.RunReport) -> bool:
    phase_t0 = time.time()
    restored = set(report.modules)
    for name, fn in (("service_health", check_service_health), ("identity_boundaries", check_identity_boundaries),
                     ("indexes", check_indexes), ("privacy_audit", check_privacy_audit),
                     ("sample_audio", check_sample_audio), ("asset_files", check_asset_files)):
        t0 = time.time()
        need = settings.CHECK_MODULES.get(name)
        if need is not None and not need <= restored:
            # every half of the check reads a store: one left unrestored compares live data with itself
            report.checks.append(reporting.CheckResult(name=name, passed=False, configured=False,
                                             detail=f"module(s) {','.join(sorted(need - restored))} not restored — skipped"))
            continue
        call_ep, dropped = ep, None
        if name == "identity_boundaries" and "24" not in restored:
            call_ep, dropped = dataclasses.replace(ep, arcade_url=""), "24"    # isolation on unrestored ArcadeDB proves nothing
        if name == "indexes" and "02" not in restored and ep.redis_url:
            call_ep, dropped = dataclasses.replace(ep, redis_url=""), "02"
        try:
            result = await fn(call_ep, baseline)
        except Exception as exc:                       # noqa: BLE001 -- one unreachable store must not kill the run
            result = reporting.CheckResult(name=name, passed=False,
                                 detail=f"{type(exc).__name__}: {exc}")
        result.seconds = time.time() - t0
        if dropped:
            result.detail += f" (module {dropped} not restored — that half skipped)"
        report.checks.append(result)
    pairing = baseline_pairing(baseline, report.backups_used, restored=report.restore_start is not None)
    if pairing is not None:
        report.checks.append(pairing)
    report.phases["verify"] = time.time() - phase_t0
    if not baseline.captured:
        return False     # the data checks had nothing to compare with
    # the same rule as to_json's all_passed: no data check ran, or a baseline leg was unreachable,
    # makes the verification incomplete, and incomplete is never a pass
    if not any(c.configured and c.name in reporting.DATA_CHECKS for c in report.checks):
        print("  no data check ran (nothing restored, or the restored modules cover none) — not a pass")
    return reporting.verdict(report.checks, baseline.errors)


def baseline_pairing(baseline: snapshot.Baseline, backups_used: list[dict[str, Any]], *,
                     restored: bool = False) -> reporting.CheckResult | None:
    """The baseline must describe the data the restored archives hold: taken before each was
    written, and not long before (RESTORE_VERIFY_BASELINE_MAX_GAP, default 6 h) -- a baseline
    from an older cycle compares a faithful restore with other data. None when nothing to judge."""
    written = [b["written_at"] for b in backups_used if b.get("written_at")]
    if not baseline.captured:
        return None
    unknown = [b.get("file", "?") for b in backups_used if not b.get("written_at")]
    if unknown and restored:   # one archive left out of the judgement could be the stale one
        return reporting.CheckResult("baseline_pairing", False,
                                     f"write time unknown for {', '.join(unknown)} -- cannot tell the baseline belongs to it")
    if not written:
        if restored:          # a restore ran but no archive was identified: unjudged is not paired
            return reporting.CheckResult("baseline_pairing", False,
                                         "no restored archive identified -- cannot tell the baseline belongs to it")
        return None
    gap_max = settings.baseline_max_gap()
    early, late = min(written) - baseline.captured_at, max(written) - baseline.captured_at
    if early < 0:
        return reporting.CheckResult("baseline_pairing", False,
                                     f"an archive was written {-early:.0f}s before the baseline -- it predates it")
    if late > gap_max:
        return reporting.CheckResult("baseline_pairing", False,
                                     f"an archive was written {late:.0f}s after the baseline (max {gap_max:.0f}s) -- "
                                     "take a new baseline before the backup")
    return reporting.CheckResult("baseline_pairing", True, f"archives written {early:.0f}-{late:.0f}s after the baseline")
