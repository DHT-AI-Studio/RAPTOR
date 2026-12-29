"""Tenants without a SourceExpiry type are never queried for it (ArcadeDB logs SEVERE on a missing type)."""
import pytest
from app.services import source_expiry


class _Client:
    def __init__(self, typed: set[str]):
        self.typed, self.calls = typed, []

    async def list_databases(self):
        return ["user_a", "user_b", "system"]

    async def query(self, db, sql, params=None):
        self.calls.append((db, sql))
        if "schema:types" in sql:
            return [{"name": "SourceExpiry"}] if db in self.typed else []
        return []

    async def command(self, db, sql, params=None):
        self.calls.append((db, sql))
        return []


def _expiry_calls(client, db):
    return [sql for d, sql in client.calls if d == db and ("FROM SourceExpiry" in sql or "UPDATE SourceExpiry" in sql)]


@pytest.mark.asyncio
async def test_sweep_skips_tenants_without_the_type():
    client = _Client(typed={"user_a"})
    assert await source_expiry.sweep(client) == 0
    assert _expiry_calls(client, "user_a")
    assert not [sql for d, sql in client.calls if d == "user_b" and "schema:types" not in sql]


@pytest.mark.asyncio
async def test_is_expired_and_mark_deleted_do_not_touch_a_missing_type():
    client = _Client(typed=set())
    assert await source_expiry.is_expired(client, "user_b", "v1") is False
    await source_expiry.mark_deleted(client, "user_b", "v1")
    assert all("schema:types" in sql for _, sql in client.calls)
