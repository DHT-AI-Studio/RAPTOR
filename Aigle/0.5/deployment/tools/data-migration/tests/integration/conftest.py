"""Rehearsal fixtures: a scrubbed synthetic v0.4 dataset in real ArcadeDB and PostgreSQL servers.

Needs a rehearsal environment -- never production -- given by:

    MIGRATION_IT_ARCADEDB_URL / _USER / _PASSWORD    ArcadeDB (source and target databases side by side)
    MIGRATION_IT_PERSONAL_DB_URL                     a Module 25 on that ArcadeDB (creates the schemas)
    MIGRATION_IT_PG_HOST / _PORT / _USER / _PASSWORD PostgreSQL (rehearsal databases are created on it)
    MIGRATION_IT_KEYCLOAK_URL / _ADMIN_USER / _ADMIN_PASSWORD   Keycloak, for the account tests only
    MIGRATION_IT_LAKEFS_URL / _ACCESS_KEY / _SECRET_KEY and MIGRATION_IT_S3_URL / _ACCESS_KEY / _SECRET_KEY
                                                     lakeFS and its S3, for the Module 04 tests only: a bucket
                                                     rh<tag> with repositories rh<tag>-src / rh<tag>-dst
    MIGRATION_IT_REDIS_URL                           Redis (redis://host:port), for the MemVID tests only:
                                                     databases 3 (source) and 4 (target), keys of rh<tag> only
                                                     (a realm rh<tag> is created on it and deleted)

Each test gets its own dataset: ArcadeDB databases user_rh<tag>_*, PostgreSQL databases
privacy_compliance_rh<tag>src/dst and personal_db_rh<tag>src/dst, all dropped afterwards.
Without these variables the tests skip.
"""
from __future__ import annotations

import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from app import rehearsal
from app.arcade import Arcade
from app.config import ArcadeEndpoint, KeycloakEndpoint, PgEndpoint
from app.personal_db import m25_provisioner

ENV = os.environ


def _configured() -> bool:
    return all(ENV.get(k) for k in ("MIGRATION_IT_ARCADEDB_URL", "MIGRATION_IT_PERSONAL_DB_URL", "MIGRATION_IT_PG_HOST"))


def _reachable() -> bool:
    try:
        httpx.get(f"{ENV['MIGRATION_IT_PERSONAL_DB_URL']}/health", timeout=3).raise_for_status()
        httpx.get(f"{ENV['MIGRATION_IT_ARCADEDB_URL']}/api/v1/databases", timeout=3,
                  auth=(ENV.get("MIGRATION_IT_ARCADEDB_USER", "root"), ENV.get("MIGRATION_IT_ARCADEDB_PASSWORD", "")),
                  ).raise_for_status()
        return True
    except Exception:          # noqa: BLE001
        return False




class Dataset:
    def __init__(self, tag: str, tmp: Path):
        self.tag = tag
        self.users = rehearsal.Users(tag)
        self.arcade = ArcadeEndpoint(ENV["MIGRATION_IT_ARCADEDB_URL"], ENV.get("MIGRATION_IT_ARCADEDB_USER", "root"),
                                     ENV.get("MIGRATION_IT_ARCADEDB_PASSWORD", ""))
        pg = (ENV["MIGRATION_IT_PG_HOST"], int(ENV.get("MIGRATION_IT_PG_PORT", "5432")),
              ENV.get("MIGRATION_IT_PG_USER", "raptor"), ENV.get("MIGRATION_IT_PG_PASSWORD", ""))
        self.src_pg = PgEndpoint(*pg, db_suffix=f"_rh{tag}src")
        self.dst_pg = PgEndpoint(*pg, db_suffix=f"_rh{tag}dst")
        self.mapping = tmp / "mapping.csv"
        self.mapping.write_text(self.users.mapping_csv(), encoding="utf-8")
        self.reports = tmp / "reports"

    def env(self) -> dict[str, str]:
        a, s, d = self.arcade, self.src_pg, self.dst_pg
        return {"SRC_ARCADEDB_URL": a.url, "SRC_ARCADEDB_USER": a.user, "SRC_ARCADEDB_PASSWORD": a.password,
                "DST_ARCADEDB_URL": a.url, "DST_ARCADEDB_USER": a.user, "DST_ARCADEDB_PASSWORD": a.password,
                "DST_PERSONAL_DB_URL": ENV["MIGRATION_IT_PERSONAL_DB_URL"],
                "SRC_PG_HOST": s.host, "SRC_PG_PORT": str(s.port), "SRC_PG_USER": s.user, "SRC_PG_PASSWORD": s.password,
                "SRC_PG_DB_SUFFIX": s.db_suffix,
                "DST_PG_HOST": d.host, "DST_PG_PORT": str(d.port), "DST_PG_USER": d.user, "DST_PG_PASSWORD": d.password,
                "DST_PG_DB_SUFFIX": d.db_suffix}

    def args(self, command: str, *extra: str) -> list[str]:
        return [command, "--mapping", str(self.mapping), "--source-db-prefix", self.users.source_prefix,
                "--report-dir", str(self.reports), *extra]


@pytest_asyncio.fixture
async def dataset(tmp_path, monkeypatch):
    if not _configured() or not _reachable():
        pytest.skip("no rehearsal environment (MIGRATION_IT_* not set or not reachable)")
    ds = Dataset(secrets.token_hex(3), tmp_path)
    for k, v in ds.env().items():
        monkeypatch.setenv(k, v)
    client = Arcade(ds.arcade)
    now = datetime.now(timezone.utc)
    try:
        await rehearsal.seed_arcade(client, m25_provisioner(ENV["MIGRATION_IT_PERSONAL_DB_URL"]), ds.users, now)
        await rehearsal.create_pg_databases(ds.src_pg)
        await rehearsal.create_pg_databases(ds.dst_pg)
        await rehearsal.seed_pg(ds.src_pg, ds.users, now)
        yield ds
    finally:
        await rehearsal.drop_arcade(client, ds.tag)
        await rehearsal.drop_pg_databases(ds.src_pg)
        await rehearsal.drop_pg_databases(ds.dst_pg)
        await client.close()


@pytest_asyncio.fixture
async def kc_dataset(dataset, tmp_path, monkeypatch):
    """The rehearsal dataset plus a v0.5 realm rh<tag> and a kc.sh-style export of the v0.4 users."""
    if not ENV.get("MIGRATION_IT_KEYCLOAK_URL"):
        pytest.skip("no rehearsal Keycloak (MIGRATION_IT_KEYCLOAK_URL)")
    ds = dataset
    ep = KeycloakEndpoint(ENV["MIGRATION_IT_KEYCLOAK_URL"].rstrip("/"), f"rh{ds.tag}",
                          ENV.get("MIGRATION_IT_KEYCLOAK_ADMIN_USER", "admin"),
                          ENV.get("MIGRATION_IT_KEYCLOAK_ADMIN_PASSWORD", ""))
    export = tmp_path / "export" / f"{ep.realm}-realm.json"
    export.parent.mkdir()
    export.write_text(json.dumps(rehearsal.keycloak_export(ds.users, ep.realm)), encoding="utf-8")
    for k, v in {"DST_KEYCLOAK_URL": ep.url, "DST_KEYCLOAK_REALM": ep.realm, "DST_KEYCLOAK_ADMIN_USER": ep.admin_user,
                 "DST_KEYCLOAK_ADMIN_PASSWORD": ep.admin_password}.items():
        monkeypatch.setenv(k, v)
    await rehearsal.create_realm(ep)
    try:
        yield ds, ep, export
    finally:
        await rehearsal.drop_realm(ep)


@pytest_asyncio.fixture
async def mv_dataset(dataset, tmp_path, monkeypatch):
    """The rehearsal dataset plus Module 26 user directories and their session index in Redis."""
    if not ENV.get("MIGRATION_IT_REDIS_URL"):
        pytest.skip("no rehearsal Redis (MIGRATION_IT_REDIS_URL)")
    import time

    import redis.asyncio as aioredis
    ds = dataset
    base = ENV["MIGRATION_IT_REDIS_URL"].rstrip("/")
    src_root, dst_root = tmp_path / "memvid-src", tmp_path / "memvid-dst"
    dst_root.mkdir()
    for k, v in {"SRC_MEMVID_ROOT": str(src_root), "DST_MEMVID_ROOT": str(dst_root),
                 "SRC_REDIS_URL": f"{base}/3", "DST_REDIS_URL": f"{base}/4",
                 "DST_MEMVID_UID": str(os.geteuid())}.items():    # tmp_path is ours, not Module 26's
        monkeypatch.setenv(k, v)
    src_redis = aioredis.from_url(f"{base}/3", decode_responses=True)
    dst_redis = aioredis.from_url(f"{base}/4", decode_responses=True)
    try:
        await rehearsal.seed_memvid_index(src_redis, ds.users, rehearsal.seed_memvid(src_root, ds.users, time.time()))
        yield ds, src_root, dst_root, src_redis, dst_redis
    finally:
        await rehearsal.drop_memvid_index(src_redis, ds.tag)
        await rehearsal.drop_memvid_index(dst_redis, ds.tag)
        await src_redis.aclose()
        await dst_redis.aclose()


@pytest_asyncio.fixture
async def obj_dataset(dataset, monkeypatch):
    """The rehearsal dataset plus a lakeFS repository of assets, its S3 bucket and asset_management tables."""
    if not ENV.get("MIGRATION_IT_LAKEFS_URL") or not ENV.get("MIGRATION_IT_S3_URL"):
        pytest.skip("no rehearsal lakeFS / S3 (MIGRATION_IT_LAKEFS_URL, MIGRATION_IT_S3_URL)")
    import boto3
    ds = dataset
    lf = rehearsal.RehearsalLakeFS(ENV["MIGRATION_IT_LAKEFS_URL"], ENV.get("MIGRATION_IT_LAKEFS_ACCESS_KEY", ""),
                                   ENV.get("MIGRATION_IT_LAKEFS_SECRET_KEY", ""), ds.tag)
    s3 = boto3.client("s3", endpoint_url=ENV["MIGRATION_IT_S3_URL"], region_name="us-east-1",
                      aws_access_key_id=ENV.get("MIGRATION_IT_S3_ACCESS_KEY", ""),
                      aws_secret_access_key=ENV.get("MIGRATION_IT_S3_SECRET_KEY", ""))
    for side in ("SRC", "DST"):
        monkeypatch.setenv(f"{side}_LAKEFS_URL", ENV["MIGRATION_IT_LAKEFS_URL"])
        monkeypatch.setenv(f"{side}_LAKEFS_ACCESS_KEY", ENV.get("MIGRATION_IT_LAKEFS_ACCESS_KEY", ""))
        monkeypatch.setenv(f"{side}_LAKEFS_SECRET_KEY", ENV.get("MIGRATION_IT_LAKEFS_SECRET_KEY", ""))
        monkeypatch.setenv(f"{side}_S3_URL", ENV["MIGRATION_IT_S3_URL"])
        monkeypatch.setenv(f"{side}_S3_ACCESS_KEY", ENV.get("MIGRATION_IT_S3_ACCESS_KEY", ""))
        monkeypatch.setenv(f"{side}_S3_SECRET_KEY", ENV.get("MIGRATION_IT_S3_SECRET_KEY", ""))
    monkeypatch.setenv("SRC_LAKEFS_REPOSITORY", lf.src_repo)
    monkeypatch.setenv("DST_LAKEFS_REPOSITORY", lf.dst_repo)
    monkeypatch.setenv("DST_LAKEFS_NAMESPACE", f"s3://{lf.bucket}/dst")
    s3.create_bucket(Bucket=lf.bucket)
    try:
        await lf.create()
        await rehearsal.create_asset_databases(ds.src_pg)
        await rehearsal.create_asset_databases(ds.dst_pg)
        versions = await rehearsal.seed_assets(lf, ds.src_pg, ds.users, datetime.now(timezone.utc))
        yield ds, lf, s3, versions
    finally:
        await lf.drop()
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=lf.bucket):
            for o in page.get("Contents", []):
                s3.delete_object(Bucket=lf.bucket, Key=o["Key"])
        s3.delete_bucket(Bucket=lf.bucket)
        await rehearsal.drop_asset_databases(ds.src_pg)
        await rehearsal.drop_asset_databases(ds.dst_pg)
