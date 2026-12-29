"""Connection settings for the rollback tool, read from the environment only.

DIRECTION IS REVERSED from data-migration: here SRC_* is the v0.5 host (what we read) and
DST_* is the v0.4 host (what we write). The same SRC_/DST_ env names mean the OPPOSITE in
data-migration (where SRC_*=v0.4), so never share an env file between the two tools -- a
mistaken one would point this tool at v0.4 as its source.

Passwords are never accepted on the command line (they would land in shell history and `ps`),
and nothing here is ever logged.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class ArcadeEndpoint:
    url: str
    user: str
    password: str


@dataclass(frozen=True)
class PgEndpoint:
    host: str
    port: int
    user: str
    password: str


@dataclass(frozen=True)
class KeycloakEndpoint:
    url: str
    realm: str
    admin_user: str
    admin_password: str
    admin_realm: str = "master"
    admin_client: str = "admin-cli"


@dataclass(frozen=True)
class Settings:
    src_arcade: ArcadeEndpoint | None      # v0.5 (read)
    dst_arcade: ArcadeEndpoint | None      # v0.4 (write)
    src_pg: PgEndpoint | None              # v0.5
    dst_pg: PgEndpoint | None              # v0.4
    http_timeout: float
    lakefs_task_timeout: float = 1800.0    # a whole lakeFS dump/restore task
    dst_keycloak: KeycloakEndpoint | None = None   # v0.4 (write)
    src_memvid_root: str | None = None     # v0.5 Module 26 storage root, as mounted here
    dst_memvid_root: str | None = None     # v0.4
    dst_memvid_uid: int = 10026            # Module 26's user (memsvc), who must own what we write
    src_redis_url: str | None = None       # v0.5 session index
    dst_redis_url: str | None = None       # v0.4
    dst_mcp_redis_url: str | None = None   # v0.4 Module 27's agent registry (read only)
    src_lakefs: dict[str, str] | None = None   # v0.5 Module 04: lakeFS + the S3 under it
    dst_lakefs: dict[str, str] | None = None   # v0.4
    dst_personal_db_url: str | None = None # v0.4 Module 25: provisions a user database with its own schema
    object_concurrency: int = 4            # 04 leg: files copied at once
    object_mbps: float = 0.0               # 04 leg: total copy rate cap, MB/s (0: none)
    pressure_guard: bool = True            # 04 leg: pause while this host's memory is under pressure
    guard_psi: float = 10.0                # ... memory PSI some avg10, %
    guard_dirty_mb: float = 192.0          # ... or Dirty + Writeback + NFS_Unstable, MB (under vm.dirty_bytes)
    guard_max_pause: float = 600.0         # ... stop the leg after this long paused


def _arcade(prefix: str, env: dict[str, str]) -> ArcadeEndpoint | None:
    url = env.get(f"{prefix}_ARCADEDB_URL")
    if not url:
        return None
    return ArcadeEndpoint(url.rstrip("/"), env.get(f"{prefix}_ARCADEDB_USER", "root"),
                          env.get(f"{prefix}_ARCADEDB_PASSWORD", ""))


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


def _env_float(e: dict[str, str], key: str, default: str) -> float:
    raw = (e.get(key) or "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"{key}={raw!r} is not a number -- fix the env file") from None


def _pg(prefix: str, env: dict[str, str]) -> PgEndpoint | None:
    host = env.get(f"{prefix}_PG_HOST")
    if not host:
        return None
    return PgEndpoint(host, _env_int(env, f"{prefix}_PG_PORT", "5432"),
                      env.get(f"{prefix}_PG_USER", "raptor"),
                      env.get(f"{prefix}_PG_PASSWORD", ""))


def _keycloak(prefix: str, env: dict[str, str]) -> KeycloakEndpoint | None:
    url = env.get(f"{prefix}_KEYCLOAK_URL")
    if not url:
        return None
    return KeycloakEndpoint(url.rstrip("/"), env.get(f"{prefix}_KEYCLOAK_REALM", "dhtsolution"),
                            env.get(f"{prefix}_KEYCLOAK_ADMIN_USER", ""),
                            env.get(f"{prefix}_KEYCLOAK_ADMIN_PASSWORD", ""),
                            env.get(f"{prefix}_KEYCLOAK_ADMIN_REALM", "master"),
                            env.get(f"{prefix}_KEYCLOAK_ADMIN_CLIENT", "admin-cli"))


def _lakefs(prefix: str, env: dict[str, str]) -> dict[str, str] | None:
    if not env.get(f"{prefix}_LAKEFS_URL"):
        return None
    return {"url": env[f"{prefix}_LAKEFS_URL"], "access_key": env.get(f"{prefix}_LAKEFS_ACCESS_KEY", ""),
            "secret_key": env.get(f"{prefix}_LAKEFS_SECRET_KEY", ""),
            "repository": env.get(f"{prefix}_LAKEFS_REPOSITORY", "asset-management"),
            "s3_url": env.get(f"{prefix}_S3_URL", ""), "s3_access_key": env.get(f"{prefix}_S3_ACCESS_KEY", ""),
            "s3_secret_key": env.get(f"{prefix}_S3_SECRET_KEY", ""),
            "namespace": env.get(f"{prefix}_LAKEFS_NAMESPACE") or None}


def load(env: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ if env is None else env)
    return Settings(
        src_arcade=_arcade("SRC", env),
        dst_arcade=_arcade("DST", env),
        src_pg=_pg("SRC", env),
        dst_pg=_pg("DST", env),
        http_timeout=_env_float(env, "ROLLBACK_HTTP_TIMEOUT", "120"),
        lakefs_task_timeout=_env_float(env, "ROLLBACK_LAKEFS_TASK_TIMEOUT", "1800"),
        dst_keycloak=_keycloak("DST", env),
        dst_personal_db_url=(env.get("DST_PERSONAL_DB_URL") or "").rstrip("/") or None,
        src_memvid_root=env.get("SRC_MEMVID_ROOT") or None,
        dst_memvid_root=env.get("DST_MEMVID_ROOT") or None,
        dst_memvid_uid=_env_int(env, "DST_MEMVID_UID", "10026"),
        src_redis_url=env.get("SRC_REDIS_URL") or None,
        dst_redis_url=env.get("DST_REDIS_URL") or None,
        dst_mcp_redis_url=env.get("DST_MCP_REDIS_URL") or None,
        src_lakefs=_lakefs("SRC", env),
        dst_lakefs=_lakefs("DST", env),
        object_concurrency=max(1, _env_int(env, "ROLLBACK_OBJECT_CONCURRENCY", "4")),
        object_mbps=_env_float(env, "ROLLBACK_OBJECT_MBPS", "0"),
        pressure_guard=(env.get("ROLLBACK_PRESSURE_GUARD") or "1").strip() not in ("0", "off", "false", "no"),
        guard_psi=_env_float(env, "ROLLBACK_GUARD_MEMORY_PSI", "10"),
        guard_dirty_mb=_env_float(env, "ROLLBACK_GUARD_DIRTY_MB", "192"),
        guard_max_pause=_env_float(env, "ROLLBACK_GUARD_MAX_PAUSE", "600"),
    )


_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})


def _host(host: str | None) -> str:
    h = (host or "").lower().strip("[]")
    return "loopback" if h in _LOOPBACK or h.startswith("127.") else h


def _netloc(url: str | None) -> str | None:
    """host:port[/db], normalised so two spellings of one store compare equal (loopback aliases,
    default ports, Redis's implicit db 0)."""
    if not url:
        return None
    u = urlparse(url if "://" in url else f"//{url}")
    port = u.port or {"http": 80, "https": 443, "redis": 6379, "rediss": 6379}.get(u.scheme, 0)
    db = ""
    if u.scheme.startswith("redis"):
        db = "/" + (u.path.strip("/") or "0")
    return f"{_host(u.hostname)}:{port}{db}"


def same_targets(s: Settings) -> list[str]:
    """The stores whose v0.4 (DST) side is the v0.5 (SRC) one. Writing there would rewrite v0.5's
    live records into v0.4 shape -- on a one-host rehearsal the two differ by a port only."""
    same: list[str] = []
    if s.src_arcade and s.dst_arcade and _netloc(s.src_arcade.url) == _netloc(s.dst_arcade.url):
        same.append("ARCADEDB_URL")
    if s.src_pg and s.dst_pg and (_host(s.src_pg.host), int(s.src_pg.port)) == (_host(s.dst_pg.host), int(s.dst_pg.port)):
        same.append("PG_HOST/PG_PORT")
    if s.src_redis_url and s.dst_redis_url and _netloc(s.src_redis_url) == _netloc(s.dst_redis_url):
        same.append("REDIS_URL")
    if (s.src_memvid_root and s.dst_memvid_root
            and os.path.realpath(s.src_memvid_root) == os.path.realpath(s.dst_memvid_root)):
        same.append("MEMVID_ROOT")
    if (s.src_lakefs and s.dst_lakefs and _netloc(s.src_lakefs["url"]) == _netloc(s.dst_lakefs["url"])
            and s.src_lakefs["repository"] == s.dst_lakefs["repository"]):
        same.append("LAKEFS_URL + LAKEFS_REPOSITORY")
    return same
