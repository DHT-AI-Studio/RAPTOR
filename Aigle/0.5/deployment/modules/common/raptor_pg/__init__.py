"""Startup self-repair: create a module's database and run its sections of module 03's init SQL."""
from __future__ import annotations

import logging
import re
from pathlib import Path

import asyncpg

logger = logging.getLogger("raptor_pg")

_CONNECT = re.compile(r"^\\c(?:onnect)?[ \t]+(\w+)[ \t]*$", re.MULTILINE)


def sections_for(sql: str, database: str) -> list[str]:
    """The parts of one psql script that run after `\\connect <database>`, minus psql meta-commands."""
    parts = _CONNECT.split(sql)
    return [
        "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("\\")).strip()
        for db, body in zip(parts[1::2], parts[2::2])
        if db == database
    ]


async def ensure_database(*, host: str, port: int, user: str, password: str, database: str) -> bool:
    """Create `database` if it does not exist. Returns whether it was created."""
    try:
        conn = await asyncpg.connect(host=host, port=port, user=user, password=password, database=database)
    except asyncpg.InvalidCatalogNameError:
        pass
    else:
        await conn.close()
        return False
    admin = await asyncpg.connect(host=host, port=port, user=user, password=password, database="postgres")
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
    except asyncpg.DuplicateDatabaseError:
        return False  # another replica created it first
    finally:
        await admin.close()
    logger.info("created PostgreSQL database %s", database)
    return True


async def apply_sql_dir(conn: asyncpg.Connection, sql_dir: Path | str, database: str) -> int:
    """Run every `database` section of sql_dir/*.sql in filename order. Returns how many ran."""
    sql_dir = Path(sql_dir)
    if not sql_dir.is_dir():
        logger.warning("schema SQL directory %s not found; skipping", sql_dir)
        return 0
    ran = 0
    for path in sorted(sql_dir.glob("*.sql")):
        for body in sections_for(path.read_text(encoding="utf-8"), database):
            await conn.execute(body)
            ran += 1
    return ran
