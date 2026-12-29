"""Creates the personal_db database and its tables when PostgreSQL predates them (same DDL as module 03's 001_init.sql)."""
from __future__ import annotations

import logging
from urllib.parse import urlparse

import asyncpg

logger = logging.getLogger("personal_db.pg_schema")

# Must match 001_init.sql's personal_db section; tests/unit/test_pg_schema.py compares the two.
DDL = """
CREATE TABLE IF NOT EXISTS personal_db_audit (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       TEXT NOT NULL,
    database      TEXT NOT NULL,
    action        TEXT NOT NULL,
    record_counts JSONB,
    deleted_at    TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_pda_user ON personal_db_audit (user_id);
CREATE INDEX IF NOT EXISTS idx_pda_deleted ON personal_db_audit (deleted_at DESC);

CREATE TABLE IF NOT EXISTS personal_index_events (
    event_id     CHAR(64) PRIMARY KEY,
    user_id      TEXT NOT NULL,
    asset_path   TEXT,
    version_id   TEXT,
    source_module TEXT,
    status       TEXT NOT NULL DEFAULT 'processed',
    error        TEXT,
    processed_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
ALTER TABLE personal_index_events ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'processed';
ALTER TABLE personal_index_events ADD COLUMN IF NOT EXISTS error TEXT;
CREATE INDEX IF NOT EXISTS idx_pie_user ON personal_index_events (user_id);
CREATE INDEX IF NOT EXISTS idx_pie_processed ON personal_index_events (processed_at DESC);
"""


async def ensure_schema(dsn: str) -> None:
    try:
        conn = await asyncpg.connect(dsn, timeout=10)
    except asyncpg.InvalidCatalogNameError:
        database = urlparse(dsn).path.lstrip("/")
        admin = await asyncpg.connect(dsn, database="postgres", timeout=10)
        try:
            await admin.execute(f'CREATE DATABASE "{database}"')
            logger.info("created PostgreSQL database %s", database)
        except asyncpg.DuplicateDatabaseError:
            pass
        finally:
            await admin.close()
        conn = await asyncpg.connect(dsn, timeout=10)
    try:
        await conn.execute(DDL)
    finally:
        await conn.close()
