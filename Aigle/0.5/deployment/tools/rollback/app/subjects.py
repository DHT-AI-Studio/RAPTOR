"""What v0.5 records about its data subjects, read from v0.5's privacy_compliance.

The same two states as the forward tool, read off v0.5 now (SRC is the v0.5 host for rollback):

- erased: the user has an erasure job (GD-1, type 'erasure') that erases: confirmed and queued,
  running, or done (ERASING_STATES). Not v0.5's pending_confirmation / expired (never confirmed)
  or deferred (a legal hold: the data must be kept). Their data is prohibited content: none of it
  is rolled back, even if the mapping lists them.
- awaiting: an erasure requested but not in effect -- deferred under a legal hold, or awaiting the
  user's confirmation. Their data IS rolled back, but v0.4 cannot hold the request (its job enum
  has neither state), so the run lists them for the operator to re-submit on v0.4 later.
- withdrawn: a consent withdrawal (type 'consent_withdrawal', in ERASING_STATES) erased one
  purpose's store on v0.5. v0.4 still holds its pre-cutover copy of that store, and has no partial
  erasure of its own, so the run lists (user, store) for the operator to clear on v0.4 before the
  data step writes v0.5's current state. A withdrawal v0.5 has not finished (its store not yet
  `deleted` / `skipped`) still has the data on v0.5, which the data step would copy back: listed
  as unfinished, and the data step holds that store back for the user (app/rules.py).
- restricted: an Art. 18 restriction is in force (gdpr_restriction_log row with lifted_at NULL).
  Their personal data is held back unless the operator passes --allow-restricted.

Fail closed: if privacy_compliance or gdpr_erasure_jobs cannot be read, nothing is rolled back.

What the run does with each state is in app/rules.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import asyncpg

from app.config import PgEndpoint

# module 33's JobStatus values under which an erasure takes effect
ERASING_STATES = ("pending", "in_progress", "completed", "partial_failure", "already_erased")
# requested, not in effect: a legal hold defers it, or the user has not confirmed yet
AWAITING_STATES = ("deferred", "pending_confirmation")


@dataclass(frozen=True)
class Subjects:
    erased: frozenset[str] = field(default_factory=frozenset)
    restricted: frozenset[str] = field(default_factory=frozenset)
    missing: tuple[str, ...] = ()               # GDPR tables/columns the source does not have
    awaiting: dict[str, str] = field(default_factory=dict)   # user -> deferred | pending_confirmation
    withdrawn: dict[str, frozenset[str]] = field(default_factory=dict)   # user -> {module_26, ...}
    unfinished: dict[str, frozenset[str]] = field(default_factory=dict)  # withdrawals v0.5 has not completed
    held: frozenset[str] = field(default_factory=frozenset)   # an open legal hold (v0.4 has no such table)
    objections: frozenset[tuple[str, str]] = frozenset()   # (user, purpose) Art. 21 objections
    ccpa: frozenset[tuple[str, str]] = frozenset()         # (user, request_type) CCPA opt-out / limit


async def load(pg: PgEndpoint) -> Subjects:
    conn = await asyncpg.connect(host=pg.host, port=pg.port, user=pg.user, password=pg.password,
                                 database="privacy_compliance")
    missing: list[str] = []
    try:
        if not await has_table(conn, "gdpr_erasure_jobs"):
            raise RuntimeError("v0.5 privacy_compliance has no gdpr_erasure_jobs: cannot tell who was erased")
        if await has_column(conn, "gdpr_erasure_jobs", "type"):
            erased = await conn.fetch("SELECT DISTINCT user_id FROM gdpr_erasure_jobs "
                                      "WHERE type = 'erasure' AND status = ANY($1::text[])", list(ERASING_STATES))
            awaiting = await conn.fetch("SELECT DISTINCT ON (user_id) user_id, status FROM gdpr_erasure_jobs "
                                        "WHERE type = 'erasure' AND status = ANY($1::text[]) "
                                        "ORDER BY user_id, requested_at DESC", list(AWAITING_STATES))
            withdrawals = await conn.fetch("SELECT user_id, status, store_statuses FROM gdpr_erasure_jobs "
                                           "WHERE type = 'consent_withdrawal' AND status = ANY($1::text[]) "
                                           "ORDER BY requested_at",
                                           list(ERASING_STATES))
        else:
            awaiting, withdrawals = [], []
            missing.append("gdpr_erasure_jobs.type")
            erased = await conn.fetch("SELECT DISTINCT user_id FROM gdpr_erasure_jobs")
        # both tables come from the same 002_gdpr migration: a source holding one but not the
        # other is hand-altered drift and the restriction state is unknown -- fail closed like
        # the erasure table does, rather than rolling restricted users' data back silently
        if not await has_table(conn, "gdpr_restriction_log"):
            raise RuntimeError("v0.5 privacy_compliance has no gdpr_restriction_log: cannot tell "
                               "who is restricted (fail closed)")
        restricted = await conn.fetch("SELECT DISTINCT user_id FROM gdpr_restriction_log WHERE lifted_at IS NULL")
        held = (await conn.fetch("SELECT DISTINCT user_id FROM gdpr_legal_holds WHERE released_at IS NULL")
                if await has_table(conn, "gdpr_legal_holds") else [])
        # Art. 21: stops processing for a purpose without deleting data -- no withdrawal job
        objections = (await conn.fetch("SELECT DISTINCT user_id, processing_purpose FROM gdpr_objection_log")
                      if await has_table(conn, "gdpr_objection_log") else [])
        # CCPA opt-out of sale / limit sensitive: v0.4 has neither the request log nor a gate
        ccpa = (await conn.fetch("SELECT DISTINCT user_id, request_type FROM ccpa_request_log "
                                 "WHERE request_type IN ('opt_out_of_sale', 'limit_sensitive')")
                if await has_table(conn, "ccpa_request_log") else [])
    finally:
        await conn.close()
    erased_ids = frozenset(r["user_id"] for r in erased)
    withdrawn, unfinished = split_withdrawals(withdrawals, erased_ids)
    return Subjects(erased_ids, frozenset(r["user_id"] for r in restricted), tuple(missing),
                    {r["user_id"]: r["status"] for r in awaiting if r["user_id"] not in erased_ids},
                    withdrawn, unfinished, frozenset(r["user_id"] for r in held),
                    frozenset((r["user_id"], r["processing_purpose"]) for r in objections),
                    frozenset((r["user_id"], r["request_type"]) for r in ccpa))


def split_withdrawals(rows, erased_ids) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]]]:
    """(withdrawn, unfinished): user -> stores, decided by the newest job per (user, store) --
    rows come oldest first, so a later completed withdrawal settles an older failed or stuck one.
    Done means a completed job that deleted the store; `skipped` counts only for 34 / 35 (module
    not run). A 22 / 25 / 26 `skipped` comes from the full-erasure retry, which deletes nothing there."""
    latest: dict[tuple[str, str], bool] = {}
    for r in rows:
        if r["user_id"] in erased_ids:
            continue
        stores = r["store_statuses"]
        stores = json.loads(stores) if isinstance(stores, str) else (stores or {})
        for store, st in stores.items():
            latest[(r["user_id"], store)] = r["status"] == "completed" and (
                st == "deleted" or (st == "skipped" and store in ("module_34", "module_35")))
    done: dict[str, set[str]] = {}
    open_: dict[str, set[str]] = {}
    for (u, store), finished in latest.items():
        (done if finished else open_).setdefault(u, set()).add(store)
    return ({u: frozenset(s) for u, s in done.items()}, {u: frozenset(s) for u, s in open_.items()})


async def has_table(conn: asyncpg.Connection, table: str) -> bool:
    return await conn.fetchval("SELECT to_regclass($1)", f"public.{table}") is not None


async def has_column(conn: asyncpg.Connection, table: str, column: str) -> bool:
    return bool(await conn.fetchval("SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' "
                                    "AND table_name = $1 AND column_name = $2", table, column))


async def personal_db_deletions(src_pg) -> frozenset[str]:
    """v0.5 users whose whole personal database v0.5 deleted: Module 25 logs every such delete in
    personal_db_audit (action 'delete') and refuses the delete when it cannot."""
    if src_pg is None:
        return frozenset()
    try:
        conn = await _connect(src_pg, "personal_db")
    except asyncpg.InvalidCatalogNameError:
        return frozenset()
    try:
        if await conn.fetchval("SELECT to_regclass('public.personal_db_audit')") is None:
            return frozenset()
        rows = await conn.fetch("SELECT DISTINCT user_id FROM personal_db_audit WHERE action = 'delete'")
        return frozenset(r["user_id"] for r in rows)
    finally:
        await conn.close()


async def _connect(pg: PgEndpoint, database: str) -> asyncpg.Connection:
    from app.reverse_postgres import connect
    return await connect(pg, database)
