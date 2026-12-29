"""Where the tool runs and what it reads: the isolation guard, endpoints (environment only), and the
module / table / type lists that change from release to release.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

# build.py lives two levels up: deployment/modules/build.py
_TOOLS_DIR = Path(__file__).resolve().parents[1]      # deployment/tools/restore-verify

_REPO_ROOT = _TOOLS_DIR.parents[2]                     # repo root

_BUILD_PY = _REPO_ROOT / "deployment" / "modules" / "build.py"

# Modules with a backup/restore mechanism (build.py --backup/--restore convention:
# omit -m to mean "every configured module"). 01/02/03/06/24; 04/26 are covered via 01's NFS.
CONFIGURED_MODULES = ("01", "02", "03", "06", "24")

# the modules whose restored data each baseline-relative check reads: with any of them not
# restored, that half compares the untouched live store with itself and matches trivially
CHECK_MODULES: dict[str, frozenset[str]] = {
    # a check's optional half is dropped when its module was not restored: identity_boundaries'
    # isolation half (24), indexes' Redis half (02)
    "identity_boundaries": frozenset({"06"}), "indexes": frozenset({"24"}),
    "privacy_audit": frozenset({"03"}), "sample_audio": frozenset({"03", "01"}),
    "asset_files": frozenset({"03", "01"}),
}

# The five AC2 verifications, in AC-text order. Each maps to one check_* below.
CHECK_NAMES = ("service_health", "identity_boundaries", "indexes", "privacy_audit", "sample_audio")

# GDPR legal-record tables that must survive a restore (privacy_compliance DB). The
# checklist source is docs/_internal/gdpr-data-inventory.yaml's pg_gdpr_records store
# (ten tables), plus the authorized-agent requests its notes call a legal record.
# audit_events is the privacy_compliance copy (module 33's CF-4 sink), not module 23's
# guardrails one. (data-migration/inventory.yaml marks only six of these `migrate` and
# names gdpr_retention_log / gdpr_retention_policies / audit_events not-migrated -- the
# restore checklist is broader than the migration set on purpose.)
GDPR_LEGAL_TABLES = (
    "gdpr_consent_history",
    "gdpr_erasure_jobs",
    "gdpr_access_log",
    "gdpr_restriction_log",
    "gdpr_objection_log",
    "gdpr_legal_holds",
    "ccpa_request_log",
    "gdpr_retention_log",
    "gdpr_retention_policies",
    "gdpr_authorized_agent_requests",
    "audit_events",
)

def _assert_isolated(host_flag: str | None) -> None:
    """A restore wipes and reloads real containers/volumes. This tool is for an isolated
    host only. Without an explicit --i-am-on-an-isolated-host confirmation we refuse, so a
    mistyped run can never point at the live v0.4/v0.5 deployment. (The venue — sandbox or
    throwaway VM — is an operator decision; this guard only forces the operator to state it.)"""
    if host_flag != "--i-am-on-an-isolated-host":
        sys.exit(
            "refusing to run: restore-verify wipes and reloads containers on the host it runs "
            "on. Pass --i-am-on-an-isolated-host to confirm this is a sandbox/throwaway VM, "
            "never the live v0.4/v0.5 deployment."
        )

@dataclass(frozen=True)
class Endpoints:
    gateway_url: str | None        # module 13, for /health/ready
    keycloak_url: str | None
    keycloak_realm: str
    keycloak_admin_user: str | None
    keycloak_admin_password: str | None
    arcade_url: str | None
    arcade_user: str
    arcade_password: str
    pg_host: str | None
    pg_port: int
    pg_user: str
    pg_password: str
    redis_url: str | None
    # SeaweedFS MASTER api (module 34 blobstore.py: {master}/dir/lookup -> volume url -> GET).
    # Not S3 — the recording WAV is fetched by fid through the master/volume api.
    seaweedfs_master_url: str | None
    seaweedfs_collection: str = ""
    # The master hands back volume urls on the docker network (-ip=seaweedfs-volumeN), which the
    # host this tool runs on cannot reach: fetch from inside module 34's container instead.
    seaweedfs_fetch_container: str | None = None
    # module 13's write-freeze, the same variables build.py --backup reads
    freeze_url: str | None = None
    freeze_token: str = ""
    freeze_ttl: int = 600
    # module 04's lakeFS: an asset's bytes are on 01, its commit_history row and lakeFS refs on 03
    lakefs_url: str | None = None
    lakefs_access_key: str = ""
    lakefs_secret_key: str = ""
    lakefs_repository: str = "asset-management"
    asset_files_max: int = 0            # 0: read every active asset; N: a fixed sample of N
    asset_files_budget: int = 3600      # seconds for the whole read-back; the rest is reported unread

# the endpoint variables below: several share a name with a compose variable (KEYCLOAK_URL,
# KEYCLOAK_ADMIN_PASSWORD, NFS_BACKUP_GATEWAY_URL ...), and compose lets the shell override .env
TOOL_ENV = ("PG_HOST", "PG_PORT", "PG_USER", "PG_PASSWORD", "REDIS_URL", "ARCADEDB_URL", "ARCADEDB_USER",
            "ARCADEDB_PASSWORD", "KEYCLOAK_URL", "KEYCLOAK_REALM", "KEYCLOAK_ADMIN_USER",
            "KEYCLOAK_ADMIN_PASSWORD", "GATEWAY_URL", "NFS_BACKUP_GATEWAY_URL",
            "NFS_BACKUP_GATEWAY_INTERNAL_TOKEN", "NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS",
            "SEAWEEDFS_MASTER_URL", "SEAWEEDFS_COLLECTION", "SEAWEEDFS_FETCH_CONTAINER",
            "LAKEFS_URL", "LAKEFS_ACCESS_KEY", "LAKEFS_SECRET_KEY", "LAKEFS_REPOSITORY",
            "RESTORE_VERIFY_ASSET_FILES_MAX", "RESTORE_VERIFY_ASSET_FILES_BUDGET")


def _env_int(e: dict[str, str], key: str, default: str) -> int:
    """Blank falls back to the default; a malformed value names the variable and stops the
    tool -- a traceback with no report helps nobody."""
    raw = (e.get(key) or "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{key}={raw!r} is not a whole number -- fix the env file") from None

def load_endpoints(env: dict[str, str] | None = None) -> Endpoints:
    """Read every store endpoint from the environment. A store whose URL/host is unset is
    simply None — its check then reports 'not configured' rather than failing the run, so a
    partial environment still verifies the stores it does name."""
    e = env if env is not None else os.environ
    return Endpoints(
        gateway_url=(e.get("GATEWAY_URL") or "").rstrip("/") or None,
        keycloak_url=(e.get("KEYCLOAK_URL") or "").rstrip("/") or None,
        keycloak_realm=e.get("KEYCLOAK_REALM") or "dhtsolution",
        keycloak_admin_user=e.get("KEYCLOAK_ADMIN_USER") or None,
        keycloak_admin_password=e.get("KEYCLOAK_ADMIN_PASSWORD") or None,
        arcade_url=(e.get("ARCADEDB_URL") or "").rstrip("/") or None,
        arcade_user=e.get("ARCADEDB_USER") or "root",
        arcade_password=e.get("ARCADEDB_PASSWORD", ""),
        pg_host=e.get("PG_HOST") or None,
        pg_port=_env_int(e, "PG_PORT", "5432"),
        pg_user=e.get("PG_USER") or "raptor",
        pg_password=e.get("PG_PASSWORD") or "",
        redis_url=e.get("REDIS_URL") or None,
        seaweedfs_master_url=(e.get("SEAWEEDFS_MASTER_URL") or "").rstrip("/") or None,
        seaweedfs_collection=e.get("SEAWEEDFS_COLLECTION", ""),
        seaweedfs_fetch_container=e.get("SEAWEEDFS_FETCH_CONTAINER") or None,
        freeze_url=(e.get("NFS_BACKUP_GATEWAY_URL") or "").rstrip("/") or None,
        freeze_token=e.get("NFS_BACKUP_GATEWAY_INTERNAL_TOKEN") or "",
        freeze_ttl=_env_int(e, "NFS_BACKUP_GATEWAY_FREEZE_TTL_SECONDS", "600"),
        lakefs_url=(e.get("LAKEFS_URL") or "").rstrip("/") or None,
        lakefs_access_key=e.get("LAKEFS_ACCESS_KEY") or "",
        lakefs_secret_key=e.get("LAKEFS_SECRET_KEY") or "",
        lakefs_repository=e.get("LAKEFS_REPOSITORY") or "asset-management",
        asset_files_max=_env_int(e, "RESTORE_VERIFY_ASSET_FILES_MAX", "0"),
        asset_files_budget=_env_int(e, "RESTORE_VERIFY_ASSET_FILES_BUDGET", "3600"),
    )

# ArcadeDB type -> its unique key, for the tenant-isolation spot-check. Same registry the
# migration tool's personal_db.py uses; a record is "the same" in another tenant only when
# its key AND its content hash both match (an Entity's key is its name, so two users can
# legitimately each have one — the key alone is not a leak).
ISOLATION_KEYS: dict[str, str] = {
    "Source": "version_id",
    "Chunk": "chunk_id",
    "Entity": "entity_id",
    "TemporalFact": "fact_id",
    "FaceTrace": "trace_id",
    "Face": "face_id",
    "FaceGroup": "group_id",
    "Identity": "identity_id",
    "IdentityHistory": "history_id",
}

# keys a caller supplies (an Entity's is its name): two tenants' plain "paris" entities are
# identical records, so a match there is no leak. The other keys derive from tenant-own ids.
_SHARED_KEY_TYPES = frozenset({"Entity"})
# the personal-DB graph edges (Module 25's schema); an edge is compared by its two ends' keys
EDGE_TYPES = ("HAS_CHUNK", "MENTIONS", "RELATION", "CO_OCCURS_WITH", "HAS_TEMPORAL_FACT", "OBSERVED_IN",
              "MENTIONED_IN", "TRACE_IN_SOURCE", "HAS_KEY_FACE", "TRACE_IN_GROUP", "GROUP_OF_IDENTITY",
              "HAS_PROFILE_FACE")


def baseline_max_gap() -> float:
    """Seconds a restored archive may be written after the baseline (a long 01 backup included)."""
    raw = os.environ.get("RESTORE_VERIFY_BASELINE_MAX_GAP", "")
    try:
        return float(raw) if raw else 21600.0
    except ValueError:
        return 21600.0
