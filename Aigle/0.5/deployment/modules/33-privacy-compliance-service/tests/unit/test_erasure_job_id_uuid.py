"""BF05-9: erasure job ids are UUIDs in Module 33 too.

A malformed id is answered 422 before the orchestrator (and asyncpg's UUID
column) is touched -- it used to come back as a 500 carrying the driver's text.
"""
from __future__ import annotations

import uuid

import pytest
from app.core.config import settings
from app.models.job import JobStatus
from fastapi.testclient import TestClient

JOB = "3f2b8c1e-9d4a-4e6b-8f1a-2c3d4e5f6a7b"


class _Job:
    def __init__(self, status: JobStatus):
        self.job_id, self.user_id, self.status = JOB, "u-1", status


class _Orchestrator:
    def __init__(self):
        self.lookups: list = []
        self.jobs: dict = {}

    async def get_job(self, job_id):
        self.lookups.append(job_id)
        return self.jobs.get(job_id)


@pytest.fixture
def api():
    from app.main import app
    orch = _Orchestrator()
    saved = getattr(app.state, "orchestrator", None)
    app.state.orchestrator = orch
    yield TestClient(app, headers={"X-Internal-Token": settings.internal_token}), orch
    app.state.orchestrator = saved


@pytest.mark.parametrize("raw", ["not-a-uuid", "%2e%2e", f"{JOB}x", "1"])
@pytest.mark.parametrize("method,suffix", [("GET", ""), ("POST", "/retry")])
def test_non_uuid_id_is_422_without_a_lookup(api, raw, method, suffix):
    client, orch = api
    assert client.request(method, f"/erasure/jobs/{raw}{suffix}").status_code == 422
    assert orch.lookups == []


def test_valid_uuid_reaches_the_orchestrator_as_its_canonical_string(api):
    client, orch = api
    r = client.get(f"/erasure/jobs/{JOB.upper()}")
    assert r.status_code == 404 and r.json() == {"detail": "Job not found"}
    assert orch.lookups == [JOB]


def test_retry_with_a_valid_uuid_still_applies_its_status_check(api):
    client, orch = api
    orch.jobs[JOB] = _Job(JobStatus.COMPLETED)
    r = client.post(f"/erasure/jobs/{uuid.UUID(JOB)}/retry")
    assert r.status_code == 409 and orch.lookups == [JOB]


# ── BF05-9 follow-up: export and DSAR job ids are UUIDs too ─────────────────

@pytest.fixture
def services():
    from app.main import app
    export, dsar = _Orchestrator(), _Orchestrator()
    saved = {name: getattr(app.state, name, None) for name in ("export_orchestrator", "dsar_assembler")}
    app.state.export_orchestrator, app.state.dsar_assembler = export, dsar
    yield TestClient(app, headers={"X-Internal-Token": settings.internal_token}), {"export": export, "dsar": dsar}
    for name, value in saved.items():
        setattr(app.state, name, value)


@pytest.mark.parametrize("kind", ["export", "dsar"])
@pytest.mark.parametrize("raw", ["not-a-uuid", "%2e%2e", f"{JOB}x"])
def test_export_and_dsar_non_uuid_id_is_422_without_a_lookup(services, kind, raw):
    client, svc = services
    assert client.get(f"/{kind}/jobs/{raw}").status_code == 422
    assert svc[kind].lookups == []


@pytest.mark.parametrize("kind", ["export", "dsar"])
def test_export_and_dsar_valid_uuid_reaches_the_service_canonically(services, kind):
    client, svc = services
    r = client.get(f"/{kind}/jobs/{JOB.upper()}")
    assert r.status_code == 404 and r.json() == {"detail": "Job not found"}
    assert svc[kind].lookups == [JOB]
