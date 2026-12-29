"""Volumes for the store inventory (`python -m app measure`): read-only counts and sizes of the v0.4
stores that have no plain row count -- Module 26 files, Module 04 objects, Keycloak accounts.
Only counts, sizes and attribute names leave this module; never ids, paths or content."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from app import keycloak as keycloak_mod
from app import postgres
from app.memvid import kind_of, session_of
from app.objects import S3, LakeFS, split_namespace


async def memvid(root: Path, redis_url: str | None) -> dict[str, Any]:
    users, files, size, sessions = 0, Counter(), Counter(), set()
    for user_dir in root.iterdir():
        if not (user_dir.is_dir() and user_dir.name.startswith("user_")):
            continue
        users += 1
        for p in user_dir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(user_dir).as_posix()
            kind = kind_of(rel)
            files[kind] += 1
            size[kind] += p.stat().st_size
            if kind == "session":
                sessions.add((user_dir.name, session_of(rel)))
    out: dict[str, Any] = {"user_directories": users, "files": dict(files), "bytes": dict(size),
                           "bytes_total": sum(size.values()), "sessions": len(sessions)}
    if redis_url:
        import redis.asyncio as aioredis
        client = aioredis.from_url(redis_url, decode_responses=True)
        try:
            out["indexed_users"] = len([k async for k in client.scan_iter(match="memory:sessions:*")])
        finally:
            await client.aclose()
    return out


async def objects(lakefs: LakeFS, s3: S3, pg) -> dict[str, Any]:
    info = await lakefs.info()
    if info is None:
        return {"repository": "absent"}
    bucket, prefix = split_namespace(info["storage_namespace"])
    data = await s3.keys(bucket, f"{prefix}data/")
    meta = await s3.keys(bucket, f"{prefix}_lakefs/")
    out: dict[str, Any] = {"data_objects": len(data), "data_bytes": sum(n for _, n in data),
                           "metadata_objects": len(meta), "metadata_bytes": sum(n for _, n in meta)}
    if pg is not None:
        conn = await postgres.connect(pg, "asset_management")
        try:
            out["commit_history_by_status"] = {r["status"] or "null": r["n"] for r in await conn.fetch(
                "SELECT status, count(*) AS n FROM commit_history GROUP BY status")}
        finally:
            await conn.close()
    return out


async def keycloak(export: Path, realm: str) -> dict[str, Any]:
    users = keycloak_mod.load_export(export, realm)
    people = [u for u in users if not u.get("serviceAccountClientId")]
    attributes = Counter(a for u in people for a in (u.get("attributes") or {}))
    return {"accounts": len(people), "service_accounts": len(users) - len(people),
            "with_password": sum(any(c.get("type") == "password" for c in u.get("credentials") or []) for u in people),
            "disabled": sum(not u.get("enabled", True) for u in people),
            "with_consent_attributes": sum(any(a.startswith("gdpr_consent_") for a in u.get("attributes") or {})
                                           for u in people),
            "attribute_names": dict(sorted(attributes.items()))}
