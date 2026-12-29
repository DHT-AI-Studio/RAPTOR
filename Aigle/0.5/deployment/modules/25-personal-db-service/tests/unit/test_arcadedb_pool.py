"""Pooled ArcadeDB client, and the face schema applied once per database."""
import asyncio

import pytest
from app.services import arcadedb_client, identity_store
from app.services.arcadedb_client import ArcadeDBClient


class _Resp:
    status_code = 200
    text = ""

    def __init__(self, result):
        self._result = result

    def raise_for_status(self):
        pass

    def json(self):
        return {"result": self._result}


def test_one_pooled_client_per_loop(monkeypatch):
    made = []

    class _Http:
        is_closed = False

        def __init__(self, *a, **kw):
            made.append(self)

        async def get(self, url, **kw):
            assert kw["auth"] and kw["timeout"]
            return _Resp(["user_a"])

        async def post(self, url, json=None, **kw):
            assert kw["auth"] and kw["timeout"]
            return _Resp([])

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(arcadedb_client.httpx, "AsyncClient", _Http)

    async def _calls():
        c1, c2 = ArcadeDBClient(), ArcadeDBClient()
        await c1.list_databases()
        await c1.query("user_a", "SELECT 1")
        await c2.command("user_a", "SELECT 1")
        await arcadedb_client.close_arcadedb_pool()

    asyncio.run(_calls())
    assert len(made) == 1 and made[0].is_closed
    asyncio.run(_calls())
    assert len(made) == 2


class _FakeArcade:
    def __init__(self, dbs, with_faces, broken=()):
        self.dbs, self.with_faces, self.broken = dbs, set(with_faces), set(broken)

    async def list_databases(self):
        return self.dbs

    async def query(self, db, sql, params=None):
        if db in self.broken:
            raise RuntimeError("boom")
        return [{"name": "FaceTrace"}] if db in self.with_faces else []


@pytest.fixture
def ddl_runs(monkeypatch):
    runs = []

    async def _init(client, db):
        runs.append(db)
        await asyncio.sleep(0.01)

    monkeypatch.setattr(identity_store, "initialize_face_schema", _init)
    monkeypatch.setattr(identity_store, "_face_schema_ready", set())
    monkeypatch.setattr(identity_store, "_face_schema_locks", {})
    return runs


def test_concurrent_first_requests_apply_ddl_once(ddl_runs):
    async def _many():
        await asyncio.gather(*(identity_store.ensure_face_schema(None, "user_a") for _ in range(10)))

    asyncio.run(_many())
    assert ddl_runs == ["user_a"]


def test_warm_up_covers_only_user_dbs_that_have_the_face_layer(ddl_runs):
    fake = _FakeArcade(["user_a", "user_b", "user_c", "other"], with_faces={"user_a", "user_c", "other"}, broken={"user_c"})
    assert asyncio.run(identity_store.warm_face_schemas(fake)) == 1
    assert ddl_runs == ["user_a"]
    assert identity_store._face_schema_ready == {"user_a"}
