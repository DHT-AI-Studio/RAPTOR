"""Read-only queries against each store. Clients are imported lazily, so the pure helpers stay
importable with no third-party packages.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import time
from typing import Any

from app import hashing, settings


async def _redis_key_count(ep: settings.Endpoints) -> int | None:
    """Module 02's persistent-key count (INFO keyspace keys - expires, for the URL's db) — the
    spot-check the AC2 text pairs with the ArcadeDB digests. Keys with a TTL are left out: they
    expire on their own between baseline and verify, so counting them fails a faithful restore.
    Read-only."""
    import redis.asyncio as aioredis
    # no swallowing here: an unreachable Redis must reach capture_baseline's leg() recorder
    # (or phase_verify's check wrapper) like every other store, not vanish as a None
    r = aioredis.from_url(ep.redis_url)
    try:
        db = f"db{r.connection_pool.connection_kwargs.get('db', 0)}"
        return hashing.persistent_keys(await r.info("keyspace"), db)
    finally:
        await r.aclose()

async def _keycloak_headers(http, ep: settings.Endpoints) -> dict[str, str]:
    tok = await http.post(
        f"{ep.keycloak_url}/realms/master/protocol/openid-connect/token",
        data={"grant_type": "password", "client_id": "admin-cli",
              "username": ep.keycloak_admin_user, "password": ep.keycloak_admin_password})
    tok.raise_for_status()
    return {"Authorization": f"Bearer {tok.json()['access_token']}"}


async def _keycloak_realm_uuid(ep: settings.Endpoints) -> str | None:
    """GET /admin/realms/{realm} with an admin token -> the realm's `id` (UUID). The same
    admin base the migration keycloak.py uses (app/keycloak.py:123)."""
    import httpx
    async with httpx.AsyncClient(timeout=30) as http:
        r = await http.get(f"{ep.keycloak_url}/admin/realms/{ep.keycloak_realm}",
                           headers=await _keycloak_headers(http, ep))
        r.raise_for_status()
        return r.json().get("id")


async def _keycloak_users_digest(ep: settings.Endpoints) -> str:
    """"<count>:<sha256>" over the realm's users (id, username, created). The realm's UUID is
    fixed by the realm-import file, so a freshly bootstrapped realm has it too; user ids are
    random per creation and a bootstrap cannot reproduce them. Read-only."""
    import httpx
    users: list[str] = []
    async with httpx.AsyncClient(timeout=60) as http:
        headers = await _keycloak_headers(http, ep)
        first = 0
        while True:
            r = await http.get(f"{ep.keycloak_url}/admin/realms/{ep.keycloak_realm}/users",
                               params={"first": first, "max": 500, "briefRepresentation": "true"},
                               headers=headers)
            r.raise_for_status()
            page = r.json()
            users += [f"{u.get('id')}|{u.get('username')}|{u.get('createdTimestamp')}" for u in page]
            if len(page) < 500:
                break
            first += 500
    return f"{len(users)}:{hashlib.sha256(chr(10).join(sorted(users)).encode()).hexdigest()}"

_DIGEST_PAGE = 500    # keyset page size for the digest queries, as the sibling tools page

async def _arcade_type_digests(ep: settings.Endpoints) -> dict[str, str]:
    """Per-type record digests for the user databases, via the migration checksum shape
    (canonical JSON -> sha256 -> order-independent digest) over the STRIPPED record --
    @rid is a storage identifier, not content, so a restore that reassigns rids still
    compares equal. Every ISOLATION_KEYS type the database actually holds is digested
    (a database predating one would otherwise sink the whole leg). Read-only."""
    import httpx
    digests: dict[str, str] = {}
    async with httpx.AsyncClient(auth=(ep.arcade_user, ep.arcade_password), timeout=120) as http:
        resp = await http.get(f"{ep.arcade_url}/api/v1/databases")
        resp.raise_for_status()      # a 401/403 must not read as an empty server
        dbs = resp.json().get("result", [])
        for db in dbs:
            if not db.startswith("user_"):
                continue
            present = await _arcade_types(http, ep.arcade_url, db)
            for t in sorted(settings.ISOLATION_KEYS):
                if t not in present:
                    continue
                # keyset-paginated like the migration and rollback tools, hashing per page --
                # neither the result set nor the whole database is ever held in-process
                hashes: list[str] = []      # a list, not a set: a duplicated record must change the digest
                last: str | None = None
                while True:
                    where = "" if last is None else "WHERE @rid > :last"
                    page = await _arcade_query(http, ep.arcade_url, db,
                                               f"SELECT FROM `{t}` {where} ORDER BY @rid LIMIT {_DIGEST_PAGE}",  # nosec B608 -- names from settings constants, values bound
                                               {"last": last} if last is not None else None)
                    if not page:
                        break
                    hashes.extend(hashing.record_hash(hashing._strip(r)) for r in page)
                    last = str(page[-1]["@rid"])
                    if len(page) < _DIGEST_PAGE:
                        break
                if hashes:
                    digests[f"{db}:{t}"] = hashing.digest(hashes)
            for e in settings.EDGE_TYPES:
                if e in present and (hashes := await _edge_hashes(http, ep.arcade_url, db, e)):
                    digests[f"{db}:{e}"] = hashing.digest(hashes)
    return digests


async def _edge_hashes(http: Any, base: str, db: str, edge: str) -> list[str]:
    """One edge type's record hashes, keyset-paginated like the vertex types."""
    fields = sorted(set(settings.ISOLATION_KEYS.values()))
    ends = ", ".join(f"out.{f} AS _o_{f}, in.{f} AS _i_{f}" for f in fields)
    hashes: list[str] = []
    last: str | None = None
    while True:
        where = "" if last is None else "WHERE @rid > :last"
        page = await _arcade_query(http, base, db,
                                   f"SELECT *, out.@type AS _ot, in.@type AS _it, {ends} FROM `{edge}` "  # nosec B608 -- names from settings constants, values bound
                                   f"{where} ORDER BY @rid LIMIT {_DIGEST_PAGE}",
                                   {"last": last} if last is not None else None)
        if not page:
            break
        hashes.extend(hashing.record_hash(hashing.edge_record(r, settings.ISOLATION_KEYS)) for r in page)
        last = str(page[-1]["@rid"])
        if len(page) < _DIGEST_PAGE:
            break
    return hashes

async def _arcade_query(http: Any, base: str, db: str, sql: str,
                        params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run a read-only SQL query against one ArcadeDB database. Same body shape as the
    migration tool's arcade.py query(): {language, command, params}."""
    r = await http.post(f"{base}/api/v1/query/{db}",
                        json={"language": "sql", "command": sql, "params": params or {}})
    r.raise_for_status()
    return r.json().get("result", [])

async def _arcade_types(http: Any, base: str, db: str) -> set[str]:
    """The type names present in one database — via the migration tool's schema:types query,
    not an HTTP endpoint (arcade.py types(): SELECT name, type FROM schema:types)."""
    rows = await _arcade_query(http, base, db, "SELECT name, type FROM schema:types")
    return {r["name"] for r in rows}

async def _gdpr_counts(ep: settings.Endpoints) -> dict[str, int]:
    """Row counts for each GDPR legal-record table (privacy_compliance). Read-only."""
    import asyncpg
    conn = await asyncpg.connect(host=ep.pg_host, port=ep.pg_port, user=ep.pg_user,
                                 password=ep.pg_password, database="privacy_compliance")
    try:
        counts: dict[str, int] = {}
        for t in settings.GDPR_LEGAL_TABLES:
            # a table missing from this host is skipped individually -- one absent legal-record
            # table must not blank the counts of the others (and hide the absence)
            if await conn.fetchval("SELECT to_regclass($1)", f"public.{t}") is not None:
                counts[t] = await conn.fetchval(f"SELECT count(*) FROM public.{t}")  # nosec B608 -- t from GDPR_LEGAL_TABLES
        return counts
    finally:
        await conn.close()

async def _audio_sample_count(ep: settings.Endpoints, as_of: float) -> int:
    """Count of retrievable audio samples: rt_audio_recordings rows not erased and not past
    retention as of `as_of` (the baseline's capture time, on both sides -- with now() a sample
    expiring during the backup/restore would fail a faithful restore). Module 34's live_for_user
    filters only erased_at; the retention window is the complement of its expired(). A row the
    restored stack's sweeper erased after `as_of` (expired() stamps erased_at = now()) still counts:
    it was live at the baseline. Read-only."""
    import asyncpg
    conn = await asyncpg.connect(host=ep.pg_host, port=ep.pg_port, user=ep.pg_user,
                                 password=ep.pg_password, database="realtime_audio")
    try:
        return await conn.fetchval(
            "SELECT count(*) FROM rt_audio_recordings "
            "WHERE (erased_at IS NULL OR erased_at >= to_timestamp($1)) AND expires_at >= to_timestamp($1) "
            "AND created_at <= to_timestamp($1)",       # module 34 is not frozen: later recordings are not the baseline's
            as_of)
    finally:
        await conn.close()

async def _audio_sample_fid(ep: settings.Endpoints, as_of: float) -> str | None:
    """One retention-permitted sample's SeaweedFS fid (the same WHERE clause as the count)."""
    import asyncpg
    conn = await asyncpg.connect(host=ep.pg_host, port=ep.pg_port, user=ep.pg_user,
                                 password=ep.pg_password, database="realtime_audio")
    try:
        return await conn.fetchval(
            "SELECT fid FROM rt_audio_recordings WHERE erased_at IS NULL AND expires_at >= to_timestamp($1) "
            "AND created_at <= to_timestamp($1) "
            "ORDER BY expires_at DESC LIMIT 1",      # the furthest from the sweeper, whose delete may race the fetch
            as_of)
    finally:
        await conn.close()

# Runs inside module 34's container (its own python + httpx, its own RT_SEAWEEDFS_MASTER): the
# same lookup -> volume GET as blobstore.SeaweedFS.get. Prints the byte count only, never content.
_IN_CONTAINER_FETCH = """
import os, sys, httpx
fid, collection = sys.argv[1], sys.argv[2]
master = os.environ["RT_SEAWEEDFS_MASTER"].rstrip("/")
params = {"volumeId": fid.split(",", 1)[0], **({"collection": collection} if collection else {})}
with httpx.Client(timeout=30) as http:
    look = http.get(master + "/dir/lookup", params=params)
    look.raise_for_status()
    locations = look.json().get("locations") or []
    if not locations:
        sys.exit("volume not found")
    r = http.get("http://" + locations[0]["url"] + "/" + fid)
    r.raise_for_status()
    print(len(r.content))
"""

async def _seaweedfs_fetch_size(ep: settings.Endpoints, fid: str) -> int:
    """Bytes of the blob at `fid`. Through SEAWEEDFS_FETCH_CONTAINER when set (the tool runs on
    the host, the volume servers answer only on the docker network), else straight from
    SEAWEEDFS_MASTER_URL for a run that is itself on that network. Read-only."""
    if ep.seaweedfs_fetch_container:
        cmd = ["docker", "exec", ep.seaweedfs_fetch_container, "python", "-c", _IN_CONTAINER_FETCH,
               fid, ep.seaweedfs_collection]
        proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"in-container fetch exited {proc.returncode}: {proc.stderr.strip()[-200:]}")
        try:
            return int(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise RuntimeError("in-container fetch printed no byte count") from None
    return len(await _seaweedfs_get(ep, fid))

async def _seaweedfs_get(ep: settings.Endpoints, fid: str) -> bytes:
    """Fetch a blob's bytes by fid through the SeaweedFS MASTER api — the exact mechanism of
    module 34's blobstore.py SeaweedFS.get: {master}/dir/lookup?volumeId=<vid> -> the volume
    url -> GET http://<vol>/<fid>. Read-only; reachable only from the docker network."""
    import httpx
    vid = fid.split(",", 1)[0]
    params = {"collection": ep.seaweedfs_collection} if ep.seaweedfs_collection else {}
    async with httpx.AsyncClient(timeout=30) as http:
        look = await http.get(f"{ep.seaweedfs_master_url}/dir/lookup",
                              params={"volumeId": vid, **params})
        look.raise_for_status()
        locations = look.json().get("locations") or []
        if not locations:
            raise RuntimeError(f"{fid}: volume not found")
        r = await http.get(f"http://{locations[0]['url']}/{fid}")
        r.raise_for_status()
        return r.content

_MAX_HOLDERS = 50     # per type, and _MAX_CROSS cross-targets per sampled key: a few hundred

_MAX_CROSS = 5        # user databases would mean hundreds of thousands of sequential queries.

                      # Capped coverage is named in the check's detail; the budget below is
                      # the wall-clock backstop.
def _iso_budget() -> float:
    raw = os.environ.get("RESTORE_VERIFY_ISOLATION_TIMEOUT", "")
    if not raw:
        return 600.0
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"RESTORE_VERIFY_ISOLATION_TIMEOUT={raw!r} is not a number -- fix the env file") from None

async def _tenant_isolation(ep: settings.Endpoints, per_type: int = 3, seed: int = 0) -> dict[str, Any]:
    """Spot-check tenant isolation on the restored ArcadeDB: a record sampled from one user's
    database must NOT also appear (same unique key AND same content hash) in another user's
    database. Adapted from the migration tool's personal_db.sample_access, minus its
    MigrationLedger claim (that is migration provenance, not a restore concern). A key alone is
    not a leak — an Entity's key is its name, so two users may each legitimately have one."""
    import random

    import httpx
    rng = random.Random(seed)
    checks, failures, sampleable = 0, [], False
    async with httpx.AsyncClient(auth=(ep.arcade_user, ep.arcade_password), timeout=120) as http:
        resp = await http.get(f"{ep.arcade_url}/api/v1/databases")
        resp.raise_for_status()      # a 401/403 must not read as an empty server
        dbs = [d for d in resp.json().get("result", []) if d.startswith("user_")]
        types_present = {d: await _arcade_types(http, ep.arcade_url, d) for d in dbs}
        capped = budget_exceeded = False
        deadline = time.time() + _iso_budget()
        for t, key in settings.ISOLATION_KEYS.items():
            if t in settings._SHARED_KEY_TYPES:
                continue
            holders = [d for d in dbs if t in types_present.get(d, ())]
            if len(holders) > _MAX_HOLDERS:
                holders = rng.sample(holders, _MAX_HOLDERS)
                capped = True
            for db in holders:
                rows = await _arcade_query(http, ep.arcade_url, db, f"SELECT {key} FROM `{t}` LIMIT 200")  # nosec B608 -- names from settings constants, values bound
                keys = [r[key] for r in rows if r.get(key) is not None]
                if keys:
                    sampleable = True
                for k in rng.sample(keys, min(per_type, len(keys))):
                    mine = {hashing._content_hash(t, hashing._strip(r)) for r in await _arcade_query(
                        http, ep.arcade_url, db, f"SELECT FROM `{t}` WHERE {key} = :k", {"k": k})}  # nosec B608 -- names from settings constants, values bound
                    others = [d for d in holders if d != db]
                    if len(others) > _MAX_CROSS:
                        capped = True
                    for other in (rng.sample(others, _MAX_CROSS) if len(others) > _MAX_CROSS else others):
                        if time.time() > deadline:
                            budget_exceeded = True
                            break
                        checks += 1
                        there = await _arcade_query(http, ep.arcade_url, other,
                                                    f"SELECT FROM `{t}` WHERE {key} = :k", {"k": k})  # nosec B608 -- names from settings constants, values bound
                        if any(hashing._content_hash(t, hashing._strip(r)) in mine for r in there):
                            failures.append(f"{t} {k} is also in {other}")
                    if budget_exceeded:
                        break
            if budget_exceeded:
                break
    return {"checks": checks, "failures": failures, "databases": len(dbs), "sampleable": sampleable,
            "capped": capped, "budget_exceeded": budget_exceeded}


_ASSET_ROWS = ("SELECT asset_path, version_id, primary_filename, checksum FROM commit_history "
               "WHERE status = 'active'")


async def _active_assets(ep: settings.Endpoints) -> list[tuple[str, str, str, str | None]]:
    import asyncpg
    conn = await asyncpg.connect(host=ep.pg_host, port=ep.pg_port, user=ep.pg_user,
                                 password=ep.pg_password, database="asset_management")
    try:
        # sorted here, not by ORDER BY: the two hosts' collations can order the same rows differently
        return sorted((tuple(r) for r in await conn.fetch(_ASSET_ROWS)), key=lambda r: tuple(str(v) for v in r))
    finally:
        await conn.close()


def _assets_key(rows: list[tuple[str, str, str, str | None]]) -> str:
    lines = "\n".join("|".join(str(v) for v in r) for r in rows)
    return f"{len(rows)}:{hashlib.sha256(lines.encode()).hexdigest()}"


async def _assets_digest(ep: settings.Endpoints) -> str:
    """"<count>:<sha256>" over the active commit_history rows (path, version, file, checksum). Read-only."""
    return _assets_key(await _active_assets(ep))


_ASSET_RETRY_DELAYS = (3.0, 6.0, 12.0, 24.0, 48.0)   # ~90 s per file for a transient 5xx
_ASSET_RETRY_GIVE_UP = 3      # files in a row failing every retry: not transient, read the rest once


async def _asset_md5s(ep: settings.Endpoints, rows: list[tuple[str, str, str, str | None]]) -> dict[str, Any]:
    """Read each asset's primary file through lakeFS (its bytes come from SeaweedFS on 01) and
    compare its md5 with the checksum 03 recorded. Counts and short names only, never content.
    A 5xx/429 or a transport error is retried with backoff: the check runs right after 01's restore
    restarts SeaweedFS, which lakeFS surfaces as a 500 until a volume answers."""
    import httpx
    out: dict[str, Any] = {"ok": 0, "differs": 0, "unreadable": 0, "no_checksum": 0, "no_file": 0, "bytes": 0,
                           "retried": 0, "not_read": 0, "failures": []}
    deadline = time.monotonic() + ep.asset_files_budget
    # read= is between bytes, not the whole file: a stalled server (a hung NFS behind SeaweedFS)
    # costs a minute an attempt, not five
    timeout = httpx.Timeout(60.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout, auth=(ep.lakefs_access_key, ep.lakefs_secret_key)) as http:

        async def read(path: str, version: str) -> tuple[str | None, int, str, bool]:
            """(md5 hex or None, bytes read, failure text, retryable)."""
            h, n = hashlib.md5(usedforsecurity=False), 0   # lakeFS's checksum, not security
            try:
                async with http.stream("GET", f"{ep.lakefs_url}/api/v1/repositories/{ep.lakefs_repository}"
                                              f"/refs/{version}/objects", params={"path": path}) as r:
                    if r.status_code != 200:
                        return None, 0, f"HTTP {r.status_code}", r.status_code >= 500 or r.status_code == 429
                    async for chunk in r.aiter_bytes(1 << 20):
                        h.update(chunk)
                        n += len(chunk)
            except httpx.HTTPError as exc:
                return None, 0, type(exc).__name__, True
            return h.hexdigest(), n, "", False

        async def read_in_budget(path: str, version: str) -> tuple[str | None, int, str, bool]:
            # the 60 s timeout is between bytes: a server trickling a large file needs this cap too
            try:
                return await asyncio.wait_for(read(path, version), max(1.0, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                return None, 0, "budget", False

        exhausted = 0                   # consecutive files that failed every retry
        for i, (base, version, primary, checksum) in enumerate(rows):
            if not primary:             # a row with no primary file: nothing to read back
                out["no_file"] += 1
                continue
            if time.monotonic() > deadline:
                out["not_read"] += sum(1 for r in rows[i:] if r[2])
                out["no_file"] += sum(1 for r in rows[i:] if not r[2])
                break
            path = f"{base}/{primary}"
            digest, n, why, retry = await read_in_budget(path, version)
            delays = _ASSET_RETRY_DELAYS if exhausted < _ASSET_RETRY_GIVE_UP else ()
            for delay in delays:
                if digest is not None or not retry:
                    break
                if time.monotonic() + delay > deadline:
                    why = "budget"      # left unverified, not lost
                    break
                out["retried"] += 1
                await asyncio.sleep(delay)
                digest, n, why, retry = await read_in_budget(path, version)
            if digest is not None:
                exhausted = 0
            elif retry and delays:      # a 404 neither resets nor counts
                exhausted += 1
            if why == "budget":         # cut off by the budget, not a read failure
                out["not_read"] += 1 + sum(1 for r in rows[i + 1:] if r[2])
                out["no_file"] += sum(1 for r in rows[i + 1:] if not r[2])
                break
            if digest is None:
                out["unreadable"] += 1
                out["failures"].append(f"{why} {path[:48]}@{version[:12]}")
                continue
            out["bytes"] += n
            if not checksum:
                out["no_checksum"] += 1
            elif digest == checksum:
                out["ok"] += 1
            else:
                out["differs"] += 1
                out["failures"].append(f"md5 differs {path[:48]}@{version[:12]}")
    return out
