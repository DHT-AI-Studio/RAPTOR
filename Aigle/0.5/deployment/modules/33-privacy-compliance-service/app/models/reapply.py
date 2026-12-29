"""PRIV-X5: the erasure ledger and re-applying erasures after a backup restore."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, model_validator

from app.models.job import ErasureEvidence

# A restore is a rare, deliberate operation; this bounds one request, not
# the platform -- a larger ledger is sent in parts.
MAX_LEDGER_ENTRIES = 1_000


class LedgerEntry(BaseModel):
    """One completed erasure job, as gdpr_erasure_jobs holds it."""
    job_id: str = Field(pattern=r"^[0-9a-fA-F-]{36}$")
    user_id: str = Field(min_length=1, max_length=255)
    requested_at: datetime
    requested_by: str = Field(min_length=1, max_length=255)
    completed_at: datetime
    store_statuses: dict[str, str] = Field(default_factory=dict)
    notes: str | None = None
    evidence: ErasureEvidence | None = None


class Ledger(BaseModel):
    exported_at: datetime
    since: datetime | None = None
    erasures: list[LedgerEntry]


class ReapplyRequest(BaseModel):
    """Exactly one of: `erasures`, the ledger exported before the restore, or
    `since`, to use the completed erasures still in the database."""
    since: datetime | None = None
    erasures: list[LedgerEntry] | None = Field(None, max_length=MAX_LEDGER_ENTRIES)

    @model_validator(mode="after")
    def _one_source(self) -> ReapplyRequest:
        if (self.since is None) == (self.erasures is None):
            raise ValueError("give exactly one of `since` or `erasures`")
        return self


class ReapplyJob(BaseModel):
    user_id: str
    job_id: str


class ReapplySkip(BaseModel):
    user_id: str
    job_id: str
    reason: str


class ReapplyResponse(BaseModel):
    # Job rows from the ledger the restore had lost, now put back.
    records_restored: int
    # New erasure jobs, run one at a time in the background.
    jobs: list[ReapplyJob]
    skipped: list[ReapplySkip]
