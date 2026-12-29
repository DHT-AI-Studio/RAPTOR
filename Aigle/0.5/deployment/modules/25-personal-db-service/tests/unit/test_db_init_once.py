"""POST /internal/db/init runs the schema init once per database per process, again after a drop."""
import pytest
from app.routers import database


class _Client:
    def __init__(self):
        self.dbs: set[str] = set()

    async def database_exists(self, db):
        return db in self.dbs

    async def create_database(self, db):
        self.dbs.add(db)

    async def drop_database(self, db):
        self.dbs.discard(db)


@pytest.fixture
def env(monkeypatch):
    fake, inits = _Client(), []

    async def _init(client, db):
        inits.append(db)

    monkeypatch.setattr(database, "client", fake)
    monkeypatch.setattr(database, "initialize_schema", _init)
    monkeypatch.setattr(database, "_schema_ready", set())
    return fake, inits


async def test_schema_is_initialized_once_per_database(env):
    _, inits = env
    first = await database.init_db(x_user_id="u1", x_branch_id="u1")
    second = await database.init_db(x_user_id="u1", x_branch_id="u1")
    await database.init_db(x_user_id="u2", x_branch_id="u2")
    assert (first.created, second.created) == (True, False)
    assert inits == [first.database, database.db_name_for("u2")]


async def test_a_dropped_database_is_recreated_and_reinitialized(env):
    fake, inits = env
    r = await database.init_db(x_user_id="u1", x_branch_id="u1")
    fake.dbs.discard(r.database)  # dropped elsewhere, e.g. a GDPR erasure
    again = await database.init_db(x_user_id="u1", x_branch_id="u1")
    assert again.created is True and inits == [r.database, r.database]


async def test_concurrent_first_calls_initialize_once(env, monkeypatch):
    import asyncio

    _, inits = env
    monkeypatch.setattr(database, "_schema_locks", {}, raising=False)

    async def _slow_init(client, db):
        await asyncio.sleep(0.05)
        inits.append(db)

    monkeypatch.setattr(database, "initialize_schema", _slow_init)
    results = await asyncio.gather(*(database.init_db(x_user_id="u1", x_branch_id="u1") for _ in range(3)))
    assert inits == [results[0].database]
    assert sorted(r.created for r in results) == [False, False, True]
