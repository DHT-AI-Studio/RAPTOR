"""PRIV-X5: exporting the erasure ledger and re-applying erasures after a
backup restore, against a real PostgreSQL.

A "restore" here is deleting the job rows completed after the backup, which
is what restoring 03 does to gdpr_erasure_jobs. Keycloak, Kafka and the data
stores are stubbed, as in tests/test_jobs_postgres.py (whose fixtures this
reuses); the job table, audit_events and every query are real.

Skips unless TEST_PG_DSN is set. Run from the 33-privacy-compliance-service/
directory, e.g.:
    TEST_PG_DSN=postgresql://postgres:pw@127.0.0.1:55432/postgres \
        python -m pytest tests/test_erasure_reapply_postgres.py -v
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from app.models.job import JobStatus
from app.routers import restore
from fastapi import FastAPI
from tests.test_jobs_postgres import DSN, _orchestrator, pool  # noqa: F401 -- pool is a fixture

pytestmark = pytest.mark.skipif(not DSN, reason="requires TEST_PG_DSN (a throwaway PostgreSQL)")

ADMIN = "dpo-admin"


def _app(pool, orch) -> FastAPI:  # noqa: F811 -- the imported fixture's value
    app = FastAPI()
    app.state.pool = pool
    app.state.orchestrator = orch
    app.state.background_tasks = set()
    app.include_router(restore.router)
    return app


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://m33")


async def _erase(orch, user) -> str:
    job = await orch.create_job(user, ADMIN)
    await orch.run(job.job_id)
    return job.job_id


async def _drain():
    while restore._runs:
        await asyncio.gather(*restore._runs)


async def _jobs(pool, user) -> list:  # noqa: F811
    async with pool.acquire() as conn:
        return await conn.fetch(
            "SELECT * FROM gdpr_erasure_jobs WHERE user_id = $1 ORDER BY requested_at", user,
        )


@pytest.mark.asyncio
async def test_ledger_restores_lost_records_and_erases_again(pool, monkeypatch):  # noqa: F811
    orch = _orchestrator(pool, monkeypatch)
    before = await _erase(orch, "erased-before-backup")
    backup_taken = datetime.now(timezone.utc)
    after = await _erase(orch, "erased-after-backup")
    app = _app(pool, orch)

    async with _client(app) as c:
        # 1. Before restoring: export what was erased since the backup.
        ledger = (await c.get("/admin/erasure/ledger", params={"since": backup_taken.isoformat()})).json()
        assert [e["job_id"] for e in ledger["erasures"]] == [after]
        assert ledger["erasures"][0]["evidence"]["backup_expiry_date"]

        # 2. The restore rolls gdpr_erasure_jobs back to the backup.
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM gdpr_erasure_jobs WHERE job_id = $1", after)

        # 3. Re-apply with the exported ledger.
        resp = await c.post("/admin/erasure/reapply", json={"erasures": ledger["erasures"]},
                            headers={"X-Requested-By": ADMIN})
        assert resp.status_code == 202
        body = resp.json()
        await _drain()

    assert body["records_restored"] == 1 and body["skipped"] == []
    [job] = body["jobs"]
    assert job["user_id"] == "erased-after-backup"
    original, again = await _jobs(pool, "erased-after-backup")
    assert str(original["job_id"]) == after and original["status"] == "completed"
    assert original["completed_at"].isoformat() == ledger["erasures"][0]["completed_at"].replace("Z", "+00:00")
    assert str(again["job_id"]) == job["job_id"] and again["status"] == JobStatus.COMPLETED.value
    assert again["requested_by"] == ADMIN and again["evidence"] is not None
    # The user erased before the backup is untouched.
    assert [str(r["job_id"]) for r in await _jobs(pool, "erased-before-backup")] == [before]
    assert app.state.background_tasks == set()


@pytest.mark.asyncio
async def test_since_re_erases_from_the_jobs_still_in_the_database(pool, monkeypatch):  # noqa: F811
    """03 was not restored (say only Keycloak was): its own records are enough."""
    orch = _orchestrator(pool, monkeypatch)
    await _erase(orch, "old")
    since = datetime.now(timezone.utc)
    await _erase(orch, "recent")
    await _erase(orch, "recent")  # erased twice: re-applied once

    async with _client(_app(pool, orch)) as c:
        body = (await c.post("/admin/erasure/reapply", json={"since": since.isoformat()},
                             headers={"X-Requested-By": ADMIN})).json()
        await _drain()

    assert body["records_restored"] == 0
    assert [j["user_id"] for j in body["jobs"]] == ["recent"]
    assert len(await _jobs(pool, "recent")) == 3 and len(await _jobs(pool, "old")) == 1


@pytest.mark.asyncio
async def test_running_and_held_erasures_are_skipped_but_orphaned_ones_are_not(pool, monkeypatch):  # noqa: F811
    orch = _orchestrator(pool, monkeypatch)
    since = datetime.now(timezone.utc) - timedelta(minutes=1)
    for user in ("running", "held", "orphaned"):
        await _erase(orch, user)
    running = await orch.create_job("running", ADMIN)
    await orch.create_job("held", ADMIN, status=JobStatus.DEFERRED)
    await orch.create_job("orphaned", ADMIN)  # pending, but nothing runs it (a restart)
    app = _app(pool, orch)
    app.state.background_tasks.add(running.job_id)

    async with _client(app) as c:
        body = (await c.post("/admin/erasure/reapply", json={"since": since.isoformat()},
                             headers={"X-Requested-By": ADMIN})).json()
        await _drain()

    assert {(s["user_id"], s["reason"]) for s in body["skipped"]} == {
        ("running", "erasure_running"), ("held", "legal_hold"),
    }
    assert [j["user_id"] for j in body["jobs"]] == ["orphaned"]


@pytest.mark.asyncio
async def test_reapply_needs_exactly_one_source_and_the_admin(pool, monkeypatch):  # noqa: F811
    async with _client(_app(pool, _orchestrator(pool, monkeypatch))) as c:
        admin = {"X-Requested-By": ADMIN}
        assert (await c.post("/admin/erasure/reapply", json={}, headers=admin)).status_code == 422
        both = {"since": datetime.now(timezone.utc).isoformat(), "erasures": []}
        assert (await c.post("/admin/erasure/reapply", json=both, headers=admin)).status_code == 422
        assert (await c.post("/admin/erasure/reapply", json={"erasures": []})).status_code == 400
