"""PRIV-X2: CCPA authorized-agent requests (Cal. Code Regs. tit. 11 § 7063)."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

AgentRequestType = Literal["erasure", "export"]


class AgentRequestStatus(str, Enum):
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class AgentSubmitBody(BaseModel):
    """What Module 13 forwards: the form fields, and the uploaded PDF as base64."""
    subject_email: str = Field(..., min_length=3, max_length=320)
    request_type: AgentRequestType
    document_base64: str = Field(..., min_length=1)


class AgentRequest(BaseModel):
    """What the agent sees of their own request. Never whether the email
    matched an account -- that would tell anyone which emails have one."""
    request_id: str
    request_type: AgentRequestType
    subject_email: str
    status: AgentRequestStatus
    submitted_at: datetime
    review_due_at: datetime
    reviewed_at: datetime | None = None
    job_id: str | None = None


class AgentRequestList(BaseModel):
    requests: list[AgentRequest]


class AgentRequestReview(AgentRequest):
    """What a gdpr-admin sees."""
    agent_id: str
    subject_user_id: str | None = None
    subject_found: bool
    document_bytes: int
    document_sha256: str
    reviewed_by: str | None = None
    review_note: str | None = None
    power_of_attorney: bool = False
    overdue: bool = False


class AgentRequestReviewList(BaseModel):
    requests: list[AgentRequestReview]


class ApproveBody(BaseModel):
    # A power of attorney (Cal. Prob. Code §§ 4121-4130) lets the agent act
    # without the data subject confirming; otherwise they get the emailed link.
    power_of_attorney: bool = False
    note: str | None = Field(None, max_length=2000)


class RejectBody(BaseModel):
    note: str = Field(..., min_length=1, max_length=2000)


class ApproveResponse(BaseModel):
    request: AgentRequestReview
    job_id: str
    job_status: str
    confirmation_expires_at: datetime | None = None
