"""The baseline: recorded from the live store BEFORE the restore, compared AFTER; persisted so a
standalone verify can reuse it.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app import probes, reporting, settings


@dataclass
class Baseline:
    realm_uuid: str | None = None
    keycloak_users: str | None = None                                    # "<count>:<sha256>" of the realm's users
    arcade_type_digests: dict[str, str] = field(default_factory=dict)   # type -> digest
    redis_key_count: int | None = None                                   # module 02 spot-check
    assets: str | None = None                                            # "<count>:<sha256>" of active commit_history
    gdpr_counts: dict[str, int] = field(default_factory=dict)           # table -> row count
    audio_count: int | None = None                                       # retrievable samples; None = leg unreachable
    captured: bool = False                                               # did the baseline leg run?
    errors: list[str] = field(default_factory=list)                     # per-leg failures -- recorded, not raised
    captured_at: float = 0.0                                             # when the leg started -- the RTO's origin

def _save_baseline(baseline: Baseline, report_dir: Path) -> None:
    """Persist what the baseline leg captured -- a later standalone verify reuses it."""
    (report_dir / "baseline.json").write_text(json.dumps(asdict(baseline)), encoding="utf-8")

def _load_baseline(report_dir: Path) -> Baseline:
    f = report_dir / "baseline.json"
    if not f.exists():
        return Baseline()
    try:
        return Baseline(**json.loads(f.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        # a truncated or foreign baseline.json must not take the run down -- a fresh baseline
        # skips what it cannot verify and phase_verify refuses a pass
        return Baseline(errors=["baseline.json could not be read -- treating this run as having no baseline"])

async def capture_baseline(ep: settings.Endpoints) -> Baseline:
    """Query the LIVE source store and record what a faithful restore must reproduce: the
    realm UUID, per-type ArcadeDB digests, GDPR legal-record counts, and one retrievable
    audio sample count. Grounded on checksum.py / personal_db.compare / keycloak.py /
    recordings_db.py — the same shapes the migration reconcile uses, single-store."""
    base = Baseline()
    base.captured_at = time.time()      # the RTO's origin: a later verify spans from here

    async def leg(name: str, coro) -> Any:
        # a leg that cannot be reached leaves its field unset (recorded in `errors`) instead of
        # killing the run before any report or RTO number exists -- its check then skips itself
        try:
            return await coro
        except Exception as exc:                               # noqa: BLE001
            base.errors.append(f"{name}: {type(exc).__name__}: {exc}")
            return None

    if ep.keycloak_url and ep.keycloak_admin_user:
        base.realm_uuid = await leg("keycloak", probes._keycloak_realm_uuid(ep))
        base.keycloak_users = await leg("keycloak_users", probes._keycloak_users_digest(ep))
    elif ep.keycloak_url:
        # a configured Keycloak without admin credentials must not read as "not in the
        # environment" -- record it so the check names the real cause
        base.errors.append("keycloak: KEYCLOAK_ADMIN_USER not set -- realm UUID not captured")
    if ep.arcade_url:
        base.arcade_type_digests = await leg("arcadedb", probes._arcade_type_digests(ep)) or {}
    if ep.redis_url:
        base.redis_key_count = await leg("redis", probes._redis_key_count(ep))
    if ep.pg_host:
        base.gdpr_counts = await leg("privacy_compliance", probes._gdpr_counts(ep)) or {}
        base.audio_count = await leg("realtime_audio", probes._audio_sample_count(ep, base.captured_at))
        if ep.lakefs_url:        # commit_history is 04's table: a host without 04 has none
            base.assets = await leg("asset_management", probes._assets_digest(ep))
    base.captured = True
    return base

async def phase_baseline(ep: settings.Endpoints, report: reporting.RunReport) -> Baseline:
    t0 = time.time()
    baseline = await capture_baseline(ep)
    report.phases["baseline"] = time.time() - t0
    return baseline
