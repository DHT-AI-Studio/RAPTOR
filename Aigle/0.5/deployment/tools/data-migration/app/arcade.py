"""Minimal async ArcadeDB HTTP client for one server (source or target).

Same REST calls as Module 25's client (arcadedb_client.py). Writes go through `script()`: one
sqlscript request wrapped in BEGIN/COMMIT, which ArcadeDB applies atomically -- a failing statement
rolls the whole batch back (checked on 26.x: a duplicate key in the last statement leaves none of the
earlier upserts behind).

Error messages keep ArcadeDB's exception text but never the request body, which holds record content.
"""
from __future__ import annotations

import re
from typing import Any

import httpx

from app.config import ArcadeEndpoint


class ArcadeError(RuntimeError):
    pass


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def ident(name: str) -> str:
    """A type or property name for SQL text, backquoted. Names come from the type registry or from a
    database's schema; anything outside [A-Za-z0-9_] is refused rather than escaped."""
    if not _IDENT.fullmatch(name or ""):
        raise ValueError(f"not a plain identifier: {name!r}")
    return f"`{name}`"


class Arcade:
    def __init__(self, endpoint: ArcadeEndpoint, timeout: float = 120.0):
        self.base = endpoint.url
        self._http = httpx.AsyncClient(auth=(endpoint.user, endpoint.password), timeout=timeout)

    async def close(self) -> None:
        await self._http.aclose()

    async def _post(self, path: str, payload: dict[str, Any]) -> Any:
        r = await self._http.post(f"{self.base}{path}", json=payload)
        if r.status_code >= 400:
            try:
                body = r.json()
                detail = f"{body.get('exception', '')}: {body.get('error', '')}"
            except ValueError:
                detail = r.text[:200]
            raise ArcadeError(f"ArcadeDB {path.split('/')[3]} -> HTTP {r.status_code} {detail}")
        return r.json().get("result")

    async def list_databases(self) -> list[str]:
        r = await self._http.get(f"{self.base}/api/v1/databases")
        r.raise_for_status()
        return list(r.json().get("result", []))

    async def database_exists(self, db: str) -> bool:
        return db in await self.list_databases()

    async def query(self, db: str, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return await self._post(f"/api/v1/query/{db}", {"language": "sql", "command": sql, "params": params or {}})

    async def command(self, db: str, sql: str, params: dict[str, Any] | None = None) -> Any:
        return await self._post(f"/api/v1/command/{db}", {"language": "sql", "command": sql, "params": params or {}})

    async def script(self, db: str, statements: list[str], params: dict[str, Any]) -> None:
        if statements:
            await self._post(f"/api/v1/command/{db}", {"language": "sqlscript", "params": params,
                                                       "command": "BEGIN;\n" + ";\n".join(statements) + ";\nCOMMIT;"})

    async def types(self, db: str) -> dict[str, str]:
        """Type name -> vertex | edge | document."""
        return {r["name"]: r["type"] for r in await self.query(db, "SELECT name, type FROM schema:types")}

    async def count(self, db: str, type_name: str) -> int:
        rows = await self.query(db, f"SELECT count(*) AS n FROM {ident(type_name)}")  # nosec B608 -- ident()
        return int(rows[0]["n"]) if rows else 0
