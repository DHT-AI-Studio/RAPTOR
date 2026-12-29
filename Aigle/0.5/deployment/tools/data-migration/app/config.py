"""Connection settings, read from the environment only.

Passwords are never accepted on the command line (they would land in shell history and `ps`), and
nothing here is ever logged -- logs.py drops any field whose name looks like a credential.

SRC_* is the v0.4 host, DST_* the v0.5 host. A dry run needs only SRC_*; when DST_* is set it also
reads the target (never writes) to show what a real run would skip or refuse.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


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
    db_suffix: str = ""          # rehearsal databases: privacy_compliance<suffix>

    def database(self, name: str) -> str:
        return f"{name}{self.db_suffix}"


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
    src_arcade: ArcadeEndpoint | None
    dst_arcade: ArcadeEndpoint | None
    dst_personal_db_url: str | None   # the v0.5 Module 25, which creates a user's database and schema
    src_pg: PgEndpoint | None
    dst_pg: PgEndpoint | None
    http_timeout: float
    lakefs_task_timeout: float = 1800.0     # a whole lakeFS dump/restore task
    dst_keycloak: KeycloakEndpoint | None = None
    src_memvid_root: str | None = None     # Module 26's storage root, as mounted where the tool runs
    dst_memvid_root: str | None = None
    dst_memvid_uid: int = 10026            # Module 26's user (memsvc), who must own what the tool writes
    src_redis_url: str | None = None       # redis://[:password@]host:port/db -- Module 26's session index
    dst_redis_url: str | None = None
    src_lakefs: dict[str, str] | None = None   # Module 04: lakeFS + the S3 under it (see objects.py)
    dst_lakefs: dict[str, str] | None = None


def _arcade(prefix: str, env: dict[str, str]) -> ArcadeEndpoint | None:
    url = env.get(f"{prefix}_ARCADEDB_URL")
    if not url:
        return None
    return ArcadeEndpoint(url.rstrip("/"), env.get(f"{prefix}_ARCADEDB_USER", "root"),
                          env.get(f"{prefix}_ARCADEDB_PASSWORD", ""))


def _pg(prefix: str, env: dict[str, str]) -> PgEndpoint | None:
    host = env.get(f"{prefix}_PG_HOST")
    if not host:
        return None
    return PgEndpoint(host, int(env.get(f"{prefix}_PG_PORT", "5432")), env.get(f"{prefix}_PG_USER", "raptor"),
                      env.get(f"{prefix}_PG_PASSWORD", ""), env.get(f"{prefix}_PG_DB_SUFFIX", ""))


def _keycloak(env: dict[str, str]) -> KeycloakEndpoint | None:
    url = env.get("DST_KEYCLOAK_URL")
    if not url:
        return None
    return KeycloakEndpoint(url.rstrip("/"), env.get("DST_KEYCLOAK_REALM", "dhtsolution"),
                            env.get("DST_KEYCLOAK_ADMIN_USER", ""), env.get("DST_KEYCLOAK_ADMIN_PASSWORD", ""),
                            env.get("DST_KEYCLOAK_ADMIN_REALM", "master"), env.get("DST_KEYCLOAK_ADMIN_CLIENT", "admin-cli"))


def _lakefs(prefix: str, env: dict[str, str]) -> dict[str, str] | None:
    if not env.get(f"{prefix}_LAKEFS_URL"):
        return None
    return {"url": env[f"{prefix}_LAKEFS_URL"], "access_key": env.get(f"{prefix}_LAKEFS_ACCESS_KEY", ""),
            "secret_key": env.get(f"{prefix}_LAKEFS_SECRET_KEY", ""),
            "repository": env.get(f"{prefix}_LAKEFS_REPOSITORY", "asset-management"),
            "s3_url": env.get(f"{prefix}_S3_URL", ""), "s3_access_key": env.get(f"{prefix}_S3_ACCESS_KEY", ""),
            "s3_secret_key": env.get(f"{prefix}_S3_SECRET_KEY", ""),
            "namespace": env.get(f"{prefix}_LAKEFS_NAMESPACE", "")}


def load(env: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ if env is None else env)
    return Settings(
        src_arcade=_arcade("SRC", env),
        dst_arcade=_arcade("DST", env),
        dst_personal_db_url=(env.get("DST_PERSONAL_DB_URL") or "").rstrip("/") or None,
        src_pg=_pg("SRC", env),
        dst_pg=_pg("DST", env),
        http_timeout=float(env.get("MIGRATION_HTTP_TIMEOUT", "120")),
        lakefs_task_timeout=float(env.get("MIGRATION_LAKEFS_TASK_TIMEOUT", "1800")),
        dst_keycloak=_keycloak(env),
        src_memvid_root=env.get("SRC_MEMVID_ROOT") or None,
        dst_memvid_root=env.get("DST_MEMVID_ROOT") or None,
        dst_memvid_uid=int(env.get("DST_MEMVID_UID") or 10026),
        src_redis_url=env.get("SRC_REDIS_URL") or None,
        dst_redis_url=env.get("DST_REDIS_URL") or None,
        src_lakefs=_lakefs("SRC", env),
        dst_lakefs=_lakefs("DST", env),
    )
