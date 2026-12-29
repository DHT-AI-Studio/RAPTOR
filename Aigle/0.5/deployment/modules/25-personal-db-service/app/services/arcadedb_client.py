"""
Async ArcadeDB HTTP API client wrapper (Module 24).

Verified against arcadedata/arcadedb:latest (26.6.1):
  - create/drop database : POST /api/v1/server  {"command": "create database <db>"}
  - list databases       : GET  /api/v1/databases  -> {"result": [<names>]}
  - SQL query (read)     : POST /api/v1/query/<db>    {"language":"sql","command": "..."}
  - SQL command (write)  : POST /api/v1/command/<db>  {"language":"sql","command": "..."}
  - creating an existing database returns an error -> callers check existence first.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import weakref
from typing import Any

import httpx

from app.core.config import settings

try:
    from opentelemetry.instrumentation.utils import (
        suppress_http_instrumentation as _no_http_span,
    )
except ImportError:  # tracing extras not installed
    from contextlib import nullcontext as _no_http_span
try:
    from opentelemetry import trace as _trace
except ImportError:
    _trace = None

logger = logging.getLogger("personal_db.arcadedb")


def db_name_for(branch_id: str) -> str:
    """Map a user id (the JWT `sub`, often a UUID) to its per-user database name.

    Alphanumeric + underscore only. The database name is interpolated into SQL /
    Gremlin statements and into the ArcadeDB REST path, so anything outside
    [A-Za-z0-9_] — including the dashes a UUID `sub` carries — is collapsed to
    `_`. That leaves no character that could terminate a string, a statement, or
    a path segment, so no injection is possible via the identifier.

    The mapping is not injective (`a-b` and `a_b` both give `user_a_b`), which is
    safe only because `sub` is a Keycloak UUID — fixed-position dashes, hex
    elsewhere, so no two real subs collide.
    """
    s = re.sub(r"[^A-Za-z0-9_]", "_", (branch_id or "").strip())
    s = s.strip("_") or "anon"
    return f"user_{s}"


# One pooled httpx client per running loop, shared by every ArcadeDBClient. A new client per
# call cost ~20 ms (client setup, DNS, TCP connect) on every ArcadeDB round trip.
_pools: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = weakref.WeakKeyDictionary()
# keepalive_expiry under ArcadeDB's 30 s idle close, so idle connections close on this side first.
_LIMITS = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=20.0)


def _pool() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    c = _pools.get(loop)
    if c is None or c.is_closed:
        c = _pools[loop] = httpx.AsyncClient(limits=_LIMITS)
    return c


async def close_arcadedb_pool() -> None:
    c = _pools.pop(asyncio.get_running_loop(), None)
    if c is not None:
        await c.aclose()


def _count_on_span(t0: float) -> None:
    if _trace is None:
        return
    span = _trace.get_current_span()
    if not span.is_recording():
        return
    attrs = getattr(span, "attributes", None) or {}
    span.set_attribute("arcadedb.calls", int(attrs.get("arcadedb.calls", 0)) + 1)
    ms = float(attrs.get("arcadedb.ms", 0.0)) + (time.perf_counter() - t0) * 1000
    span.set_attribute("arcadedb.ms", round(ms, 1))


class ArcadeDBClient:
    def __init__(self) -> None:
        self.base = settings.arcadedb_url.rstrip("/")
        self.auth = (settings.arcadedb_user, settings.arcadedb_password)
        self.timeout = settings.http_timeout

    # No client span per ArcadeDB request (one long video made ~6000 and pushed its trace past Tempo's size cap);
    # the enclosing span gets arcadedb.calls / arcadedb.ms totals instead.
    async def _get(self, url: str) -> httpx.Response:
        t0 = time.perf_counter()
        try:
            with _no_http_span():
                return await _pool().get(url, auth=self.auth, timeout=self.timeout)
        finally:
            _count_on_span(t0)

    async def _post(self, url: str, payload: dict[str, Any]) -> httpx.Response:
        t0 = time.perf_counter()
        try:
            with _no_http_span():
                return await _pool().post(url, json=payload, auth=self.auth, timeout=self.timeout)
        finally:
            _count_on_span(t0)

    # ---------------------------------------------------------------- server
    async def list_databases(self) -> list[str]:
        r = await self._get(f"{self.base}/api/v1/databases")
        r.raise_for_status()
        return r.json().get("result", [])

    async def database_exists(self, db: str) -> bool:
        return db in await self.list_databases()

    async def create_database(self, db: str) -> None:
        r = await self._post(f"{self.base}/api/v1/server", {"command": f"create database {db}"})
        if r.status_code >= 400 and "already exists" not in r.text.lower():
            r.raise_for_status()

    async def drop_database(self, db: str) -> None:
        r = await self._post(f"{self.base}/api/v1/server", {"command": f"drop database {db}"})
        low = r.text.lower()
        if r.status_code >= 400 and "not found" not in low and "does not exist" not in low:
            r.raise_for_status()

    # ---------------------------------------------------------------- db ops
    async def command(self, db: str, sql: str,
                      params: dict[str, Any] | None = None,
                      ignore_exists: bool = False) -> list[dict[str, Any]]:
        """Run a write SQL statement.

        Pass ``params`` to use named bindings (``:name`` in the SQL) instead of
        interpolating values into the string — this is injection-safe and the
        required way to store untrusted content (document text, ASR transcripts).
        """
        payload: dict[str, Any] = {"language": "sql", "command": sql}
        if params:
            payload["params"] = params
        r = await self._post(f"{self.base}/api/v1/command/{db}", payload)
        if r.status_code >= 400:
            if ignore_exists and "already exists" in r.text.lower():
                return []
            logger.warning(f"[arcade] command failed on {db}: {sql[:60]}… → {r.text[:160]}")
            r.raise_for_status()
        return r.json().get("result", [])

    async def query(self, db: str, sql: str,
                    params: dict[str, Any] | None = None,
                    language: str = "sql") -> list[dict[str, Any]]:
        """Run a read query. Supports the same named-binding mechanism for both
        languages -- SQL uses ``:name`` in the query text, Cypher uses ``$name``
        -- either way, bindings go in ``params`` (e.g. for vector-search query
        vectors, or Cypher subgraph traversal in graph_query.py).

        language="cypher": ArcadeDB's own Cypher dialect, used for multi-edge-
        type variable-length subgraph patterns (verified live: `[:A|B*1..n]`,
        `path`/`relationships(path)`, `OPTIONAL MATCH` + `collect(DISTINCT ...)`
        all work) -- no APOC-equivalent SQL rewrite needed for that."""
        payload: dict[str, Any] = {"language": language, "command": sql}
        if params:
            payload["params"] = params
        r = await self._post(f"{self.base}/api/v1/query/{db}", payload)
        r.raise_for_status()
        return r.json().get("result", [])
