"""PRIV-X5: a COMPLETED erasure records its evidence -- lakefs_gc_run_id,
mlflow_artifacts_deleted, backup_expiry_date and unresolvable_items.

Mocked -- reuses tests/unit/test_audit_events.py's orchestrator fixture. Run
from the 33-privacy-compliance-service/ directory:
    python -m pytest tests/unit/test_erasure_evidence.py -v
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from app.core.config import settings
from app.models.job import ErasureEvidence, JobStatus
from app.services import erasure_orchestrator as orch_mod
from app.services.erasure_orchestrator import ERASURE_EVIDENCE_DDL
from tests.unit.test_audit_events import _job, make_orchestrator  # noqa: F401 -- a fixture, used as a parameter

INIT_SQL = Path(__file__).resolve().parents[3] / "03-database" / "init" / "postgresql"


def _evidence(calls) -> list[ErasureEvidence]:
    return [u["evidence"] for u in calls["updates"] if u.get("evidence") is not None]


@pytest.mark.asyncio
async def test_completed_erasure_records_its_evidence(make_orchestrator, monkeypatch):  # noqa: F811 -- the imported fixture
    monkeypatch.setattr(settings, "backup_retention_days", 45)
    orch, calls = make_orchestrator(_job())
    await orch.run("job-1")

    [evidence] = _evidence(calls)
    [completed] = [u for u in calls["updates"] if u.get("status") == JobStatus.COMPLETED]
    assert completed["evidence"] is evidence
    assert evidence.lakefs_gc_run_id is None
    assert evidence.mlflow_artifacts_deleted == "not_applicable"
    assert evidence.backup_expiry_date == (completed["completed_at"] + timedelta(days=45)).date()
    assert [i.item for i in evidence.unresolvable_items] == [item for item, _ in orch_mod._UNRESOLVABLE]
    assert all(i.reason for i in evidence.unresolvable_items)


@pytest.mark.asyncio
async def test_a_failed_keycloak_hard_delete_is_an_unresolvable_item(make_orchestrator, monkeypatch):  # noqa: F811 -- the imported fixture
    orch, calls = make_orchestrator(_job())

    async def keycloak_down(user_id):
        raise ConnectionError("keycloak unreachable")

    monkeypatch.setattr(orch, "_hard_delete_keycloak_account", keycloak_down)
    await orch.run("job-1")

    [evidence] = _evidence(calls)
    first = evidence.unresolvable_items[0]
    assert first.item == "keycloak_account"
    assert "ConnectionError" in first.reason
    assert "unreachable" not in first.reason  # the exception text stays in the log


@pytest.mark.asyncio
async def test_no_evidence_without_completion(make_orchestrator):  # noqa: F811 -- the imported fixture
    orch, calls = make_orchestrator(_job(), failing_store="04")
    await orch.run("job-1")
    assert _evidence(calls) == []

    orch, calls = make_orchestrator(_job(), audit_fails=True)
    await orch.run("job-1")
    assert _evidence(calls) == []


def test_evidence_round_trips_from_a_row():
    evidence = ErasureEvidence(backup_expiry_date=date(2027, 1, 15))
    row = {
        "job_id": "job-1", "user_id": "u", "requested_at": datetime.now(timezone.utc), "requested_by": "u",
        "status": "completed", "store_statuses": "{}", "completed_at": None, "notes": None,
    }
    assert orch_mod._row_to_job({**row, "evidence": None}).evidence is None
    # asyncpg returns JSONB as text unless a codec is set.
    assert orch_mod._row_to_job({**row, "evidence": evidence.model_dump_json()}).evidence == evidence
    assert orch_mod._row_to_job({**row, "evidence": evidence.model_dump(mode="json")}).evidence == evidence


def test_startup_ddl_matches_the_init_sql():
    sql = (INIT_SQL / "013_gdpr_erasure_evidence.sql").read_text(encoding="utf-8")
    statements = [" ".join(s.split()) for s in re.sub(r"--[^\n]*|^\\[^\n]*", "", sql, flags=re.MULTILINE).split(";")]
    assert [s for s in statements if s] == [ERASURE_EVIDENCE_DDL]
