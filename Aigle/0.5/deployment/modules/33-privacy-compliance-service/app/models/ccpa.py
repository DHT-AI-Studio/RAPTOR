"""PRIV-X6: CCPA/CPRA consumer rights -- correction (§ 1798.106), limiting the
use of sensitive personal information (§ 1798.121) and opting out of sale or
sharing (§ 1798.120).

State lives where GD-5 keeps consent: Keycloak user attributes
(ccpa_sensitive_limit, ccpa_opt_out_of_sale) for the current value, plus a
gdpr_consent_history row for every change. ccpa_request_log records each
request with its 45-day response deadline (§ 1798.130(a)(2)).
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

from app.models.consent import ConsentPurposeId
from app.models.rights import RectifiableField

SENSITIVE_LIMIT_ATTRIBUTE = "ccpa_sensitive_limit"
OPT_OUT_OF_SALE_ATTRIBUTE = "ccpa_opt_out_of_sale"
# gdpr_consent_history.purpose values for the two CCPA choices (not GD-5 purposes).
SENSITIVE_LIMIT_HISTORY_PURPOSE = "ccpa_sensitive_limit"
OPT_OUT_HISTORY_PURPOSE = "ccpa_sale_sharing"

# Consent purposes a sensitive-data limit withdraws, and which can't be granted
# again while the limit is on. The biometric ones are the CPRA's sensitive
# personal information; benchmark is excluded too, as the ticket asks.
LIMITED_PURPOSES: tuple[ConsentPurposeId, ...] = (
    ConsentPurposeId.VOICE_RECORDING,
    ConsentPurposeId.FACE_DETECTION,
    ConsentPurposeId.VOICE_CLONE,
    ConsentPurposeId.BENCHMARK,
)


class SensitiveCategory(BaseModel):
    category: str
    stores: str
    # limited: stopped by the limit; not_collected: RAPTOR has none;
    # necessary: only used to provide the service, which § 1798.121(a) allows.
    handling: str
    purposes: list[ConsentPurposeId] = []


# CPRA § 1798.140(ae) categories RAPTOR holds or could be asked about.
SENSITIVE_CATEGORIES: tuple[SensitiveCategory, ...] = (
    SensitiveCategory(
        category="biometric: voice",
        stores="Module 34 voice recordings; Module 35 voice-clone speaker embeddings",
        handling="limited",
        purposes=[ConsentPurposeId.VOICE_RECORDING, ConsentPurposeId.VOICE_CLONE],
    ),
    SensitiveCategory(
        category="biometric: face",
        stores="Module 25 Face, FaceTrace, FaceGroup and Identity (face embeddings)",
        handling="limited",
        purposes=[ConsentPurposeId.FACE_DETECTION],
    ),
    SensitiveCategory(
        category="precise geolocation",
        stores="none -- RAPTOR does not collect location",
        handling="not_collected",
    ),
    SensitiveCategory(
        category="account credentials",
        stores="Keycloak (username, password hash)",
        handling="necessary",
    ),
)


class CcpaRequestType(str, Enum):
    CORRECTION = "correction"
    LIMIT_SENSITIVE = "limit_sensitive"
    OPT_OUT_OF_SALE = "opt_out_of_sale"


class CcpaRequestStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    REJECTED = "rejected"   # refused by the rules (e.g. invalid email) -- nothing changed
    FAILED = "failed"
    PARTIAL = "partial"     # failed after some changes had already committed (see detail)


class CorrectRequest(BaseModel):
    field: RectifiableField
    value: str = Field(min_length=1, max_length=255)  # same bounds as RectifyRequest


class CorrectResponse(BaseModel):
    request_id: int
    request_type: CcpaRequestType = CcpaRequestType.CORRECTION
    status: CcpaRequestStatus
    fields_corrected: list[str]
    requested_at: datetime
    response_due_by: datetime
    completed_at: datetime | None = None


class LimitSensitiveRequest(BaseModel):
    # false lifts the limit; the purposes it withdrew stay withdrawn until the
    # user grants them again.
    limit: bool = True


class LimitSensitiveResponse(BaseModel):
    sensitive_limit: bool
    changed: bool
    purposes_stopped: list[ConsentPurposeId]
    data_deleted: bool = False
    categories: list[SensitiveCategory]


class SensitiveLimitStatus(BaseModel):
    sensitive_limit: bool


class OptOutResponse(BaseModel):
    opted_out: bool = True
    changed: bool
    sells_data: bool = False
    shares_data_for_cross_context_behavioral_advertising: bool = False


class CcpaRequestRecord(BaseModel):
    request_id: int
    request_type: CcpaRequestType
    status: CcpaRequestStatus
    requested_at: datetime
    response_due_by: datetime
    completed_at: datetime | None = None
    detail: dict = {}


class DsarRecord(BaseModel):
    job_id: str
    type: str
    status: str
    requested_at: datetime
    completed_at: datetime | None = None


class PrivacyRightsResponse(BaseModel):
    user_id: str
    sells_data: bool = False
    shares_data_for_cross_context_behavioral_advertising: bool = False
    opted_out_of_sale: bool
    sensitive_limit: bool
    limited_purposes: dict[str, bool]   # current consent of each LIMITED_PURPOSES purpose
    sensitive_categories: list[SensitiveCategory]
    requests: list[CcpaRequestRecord]   # corrections, limits and opt-outs, newest first
    dsar_requests: list[DsarRecord]     # erasure / export / DSAR jobs, newest first
