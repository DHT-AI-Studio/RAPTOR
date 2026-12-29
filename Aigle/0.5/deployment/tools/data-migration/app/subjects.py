"""Who may be migrated: the GDPR state of every data subject, read from v0.4's privacy_compliance.

- erased: the user has an erasure job (GD-1, type 'erasure') in any state -- requested, running,
  done or partially failed. Their data is prohibited content: none of it is migrated, even if the
  mapping lists them. Legal records about them (consent history, the erasure job itself, access log)
  are kept, with their original id, because no v0.5 account will ever exist for them.
- restricted: an Art. 18 restriction is in force (gdpr_restriction_log row with lifted_at NULL). Their
  personal data is held back unless the operator passes --allow-restricted; legal records still move.

Fail closed: if privacy_compliance or gdpr_erasure_jobs cannot be read, nothing is migrated.

Older v0.4 deployments lack later GDPR tables (seen on the v0.4 host on 2026-10-29: 006/008 never
applied). gdpr_restriction_log missing means no restriction was ever recorded, so nobody is restricted;
gdpr_erasure_jobs without its `type` column predates exports (003), so every job in it is an erasure.
What was missing is reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import asyncpg

from app.config import PgEndpoint
from app.mapping import Mapping, db_name_for


@dataclass(frozen=True)
class Subjects:
    erased: frozenset[str] = field(default_factory=frozenset)
    restricted: frozenset[str] = field(default_factory=frozenset)
    missing: tuple[str, ...] = ()               # GDPR tables/columns the source does not have

    def erased_db_names(self) -> dict[str, str]:
        return {db_name_for(u): u for u in self.erased}


@dataclass(frozen=True)
class Decision:
    action: str                  # migrate | prohibited | blocked | excluded | unresolved
    target: str | None = None
    reason: str | None = None


async def load(pg: PgEndpoint) -> Subjects:
    conn = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database=pg.database("privacy_compliance"))
    missing: list[str] = []
    try:
        if not await has_table(conn, "gdpr_erasure_jobs"):
            raise RuntimeError("privacy_compliance has no gdpr_erasure_jobs: cannot tell who asked to be erased")
        if await has_column(conn, "gdpr_erasure_jobs", "type"):
            erased = await conn.fetch("SELECT DISTINCT user_id FROM gdpr_erasure_jobs WHERE type = 'erasure'")
        else:
            missing.append("gdpr_erasure_jobs.type")
            erased = await conn.fetch("SELECT DISTINCT user_id FROM gdpr_erasure_jobs")
        restricted = []
        if await has_table(conn, "gdpr_restriction_log"):
            restricted = await conn.fetch("SELECT DISTINCT user_id FROM gdpr_restriction_log WHERE lifted_at IS NULL")
        else:
            missing.append("gdpr_restriction_log")
    finally:
        await conn.close()
    return Subjects(frozenset(r["user_id"] for r in erased), frozenset(r["user_id"] for r in restricted),
                    tuple(missing))


async def has_table(conn: asyncpg.Connection, table: str) -> bool:
    return await conn.fetchval("SELECT to_regclass($1)", f"public.{table}") is not None


async def has_column(conn: asyncpg.Connection, table: str, column: str) -> bool:
    return bool(await conn.fetchval("SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' "
                                    "AND table_name = $1 AND column_name = $2", table, column))


def decide(user_id: str, mapping: Mapping, subjects: Subjects, allow_restricted: bool = False) -> Decision:
    if user_id in subjects.erased:
        return Decision("prohibited", reason="erasure requested")
    if user_id in mapping.excluded:
        return Decision("excluded", reason=f"left out by decision: {mapping.excluded[user_id]}")
    target = mapping.target(user_id)
    if target is None:
        return Decision("unresolved", reason="not in the mapping")
    if user_id in subjects.restricted and not allow_restricted:
        return Decision("blocked", target, "processing restricted (GDPR Art. 18)")
    return Decision("migrate", target)
