"""PRIV-X6: CCPA/CPRA consumer rights.

- Correction (§ 1798.106): GDPR rectification (RightsService.rectify) with a
  ccpa_request_log row and a ccpa.correction audit event instead of
  gdpr.rectification.
- Limit sensitive personal information (§ 1798.121): Keycloak attribute
  ccpa_sensitive_limit, and LIMITED_PURPOSES withdrawn like an objection --
  future processing stops, past data stays (deleting it is GD-1 erasure).
  Each module already enforces those purposes per request: Module 34 checks
  voice_recording before recording (and the gdpr:voice_recording_disabled flag
  the withdrawal sets), Module 11 and Module 13 check face_detection, Module 35
  checks voice_clone. While the limit is on, ConsentStore refuses to grant them.
- Opt-out of sale/sharing (§ 1798.120): RAPTOR sells and shares nothing (GD-9);
  the per-user choice is recorded anyway (Keycloak attribute
  ccpa_opt_out_of_sale + gdpr_consent_history) as audit evidence.
- GET privacy-rights: all of the above for one user, plus their DSAR jobs.

Every request leaves a ccpa_request_log row (45-day deadline) and a CF-4
audit event, success or failure. Identity is the X-User-ID Module 13 injects.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import asyncpg

from app.models.ccpa import (
    LIMITED_PURPOSES,
    OPT_OUT_HISTORY_PURPOSE,
    OPT_OUT_OF_SALE_ATTRIBUTE,
    SENSITIVE_CATEGORIES,
    SENSITIVE_LIMIT_ATTRIBUTE,
    SENSITIVE_LIMIT_HISTORY_PURPOSE,
    CcpaRequestRecord,
    CcpaRequestStatus,
    CcpaRequestType,
    CorrectResponse,
    DsarRecord,
    LimitSensitiveResponse,
    OptOutResponse,
    PrivacyRightsResponse,
)
from app.models.consent import ConsentSource
from app.models.job import JobType
from app.models.rights import RectifiableField
from app.services.audit_events import PrivacyEventType, audit_writer, privacy_event
from app.services.consent_store import DEFAULTS, ConsentStore, parse_consent
from app.services.rights_service import RightsError, RightsService

logger = logging.getLogger("privacy_compliance.ccpa")

_DSAR_TYPES = (JobType.ERASURE.value, JobType.EXPORT.value, JobType.DSAR.value)
_MAX_LISTED = 100  # newest requests shown by privacy-rights
_EVENT: dict[CcpaRequestType, PrivacyEventType] = {
    CcpaRequestType.CORRECTION: "ccpa.correction",
    CcpaRequestType.LIMIT_SENSITIVE: "ccpa.limit_sensitive",
    CcpaRequestType.OPT_OUT_OF_SALE: "ccpa.opt_out",
}


class _PartialFailure(Exception):
    """A request that failed after part of it had committed; ``done`` says what."""

    def __init__(self, cause: Exception, done: dict[str, Any]) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.done = done


class CcpaService:
    def __init__(self, pool: asyncpg.Pool, consent_store: ConsentStore, rights: RightsService) -> None:
        self.pool = pool
        self.consent_store = consent_store
        self.rights = rights
        self.audit = audit_writer(pool)

    # ── Correction (§ 1798.106) ─────────────────────────────────────────────

    async def correct(self, user_id: str, field: RectifiableField, value: str) -> CorrectResponse:
        row = await self._log_start(user_id, CcpaRequestType.CORRECTION, {"field": field.value})
        try:
            # rectify() writes the ccpa.correction event once it tries Keycloak.
            await self.rights.rectify(user_id, field, value, event_type="ccpa.correction")
        except RightsError as exc:
            # Refused before Keycloak was tried, so rectify() wrote no event; every
            # CCPA request is counted, so record it here. A 5xx (e.g. the realm's
            # email settings couldn't be read) is a failure to retry, not a refusal.
            failed = exc.status_code >= 500
            await self._log_finish(row["id"], CcpaRequestStatus.FAILED if failed else CcpaRequestStatus.REJECTED)
            await self.audit.emit(privacy_event(
                "ccpa.correction", user_id=user_id, action="rectify", ok=False, requested_by=user_id,
                metadata={"field": field.value, "rejected": not failed, "status_code": exc.status_code}))
            raise
        except Exception:
            await self._log_finish(row["id"], CcpaRequestStatus.FAILED)
            raise
        row = await self._log_finish(row["id"], CcpaRequestStatus.COMPLETED) or row
        return CorrectResponse(
            request_id=row["id"], status=CcpaRequestStatus.COMPLETED, fields_corrected=[field.value],
            requested_at=row["requested_at"], response_due_by=row["response_due_at"],
            completed_at=row["completed_at"],
        )

    # ── Limit sensitive personal information (§ 1798.121) ───────────────────

    async def limit_sensitive(self, user_id: str, limit: bool, ip_hash: str | None) -> LimitSensitiveResponse:
        async def run() -> tuple[LimitSensitiveResponse, dict[str, Any]]:
            stopped = []
            if limit:
                # Withdraw first: the purposes stop even if the flag write then fails.
                stopped = await self.consent_store.withdraw_without_cascade(
                    user_id, list(LIMITED_PURPOSES), ConsentSource.CCPA_SENSITIVE_LIMIT, ip_hash)
            try:
                changed = await self.consent_store.set_flag(
                    user_id, SENSITIVE_LIMIT_ATTRIBUTE, SENSITIVE_LIMIT_HISTORY_PURPOSE, limit,
                    ConsentSource.CCPA_SENSITIVE_LIMIT, ip_hash)
            except Exception as exc:
                if stopped:  # those withdrawals are committed: say so, not a plain failure
                    raise _PartialFailure(exc, {"purposes_stopped": [p.value for p in stopped],
                                                "flag_written": False}) from exc
                raise
            resp = LimitSensitiveResponse(sensitive_limit=limit, changed=changed or bool(stopped),
                                          purposes_stopped=stopped, categories=list(SENSITIVE_CATEGORIES))
            return resp, {"limit": limit, "changed": resp.changed,
                          "purposes_stopped": [p.value for p in stopped]}

        return await self._logged(user_id, CcpaRequestType.LIMIT_SENSITIVE, {"limit": limit}, run)

    # ── Opt-out of sale / sharing (§ 1798.120) ──────────────────────────────

    async def opt_out_of_sale(self, user_id: str, ip_hash: str | None) -> OptOutResponse:
        async def run() -> tuple[OptOutResponse, dict[str, Any]]:
            changed = await self.consent_store.set_flag(
                user_id, OPT_OUT_OF_SALE_ATTRIBUTE, OPT_OUT_HISTORY_PURPOSE, True,
                ConsentSource.CCPA_OPT_OUT, ip_hash)
            return OptOutResponse(changed=changed), {"changed": changed}

        return await self._logged(user_id, CcpaRequestType.OPT_OUT_OF_SALE, {}, run)

    # ── Status ──────────────────────────────────────────────────────────────

    async def is_limited(self, user_id: str) -> bool:
        """The Keycloak attribute itself -- what Module 13 asks before a benchmark
        schema upload, run or optimization (it has no Keycloak admin access)."""
        user = await self.consent_store.get_user(user_id)
        return (user.get("attributes") or {}).get(SENSITIVE_LIMIT_ATTRIBUTE) == ["true"]

    async def privacy_rights(self, user_id: str) -> PrivacyRightsResponse:
        user = await self.consent_store.get_user(user_id)
        attributes = user.get("attributes") or {}
        # Unset purposes read as their GD-5 default, as GET /consent reports them.
        consent = {p: DEFAULTS[p] if v is None else v for p, v in parse_consent(user).items()}
        async with self.pool.acquire() as conn:
            requests = await conn.fetch(
                "SELECT * FROM ccpa_request_log WHERE user_id = $1 ORDER BY requested_at DESC, id DESC LIMIT $2",
                user_id, _MAX_LISTED)
            jobs = await conn.fetch(
                """
                SELECT job_id, type, status, requested_at, completed_at FROM gdpr_erasure_jobs
                WHERE user_id = $1 AND type = ANY($2::text[]) ORDER BY requested_at DESC LIMIT $3
                """,
                user_id, list(_DSAR_TYPES), _MAX_LISTED,
            )
        return PrivacyRightsResponse(
            user_id=user_id,
            opted_out_of_sale=attributes.get(OPT_OUT_OF_SALE_ATTRIBUTE) == ["true"],
            sensitive_limit=attributes.get(SENSITIVE_LIMIT_ATTRIBUTE) == ["true"],
            limited_purposes={p.value: bool(consent[p]) for p in LIMITED_PURPOSES},
            sensitive_categories=list(SENSITIVE_CATEGORIES),
            requests=[_record(r) for r in requests],
            dsar_requests=[DsarRecord(job_id=str(j["job_id"]), type=j["type"], status=j["status"],
                                      requested_at=j["requested_at"], completed_at=j["completed_at"])
                           for j in jobs],
        )

    # ── ccpa_request_log + audit ────────────────────────────────────────────

    async def _logged(self, user_id: str, request_type: CcpaRequestType, detail: dict[str, Any], run):
        row = await self._log_start(user_id, request_type, detail)
        try:
            resp, meta = await run()
        except _PartialFailure as partial:
            await self._log_finish(row["id"], CcpaRequestStatus.PARTIAL, partial.done)
            await self._audit(request_type, user_id, False, {**detail, **partial.done})
            raise partial.cause from None
        except Exception:
            await self._log_finish(row["id"], CcpaRequestStatus.FAILED)
            await self._audit(request_type, user_id, False, detail)
            raise
        await self._log_finish(row["id"], CcpaRequestStatus.COMPLETED)
        await self._audit(request_type, user_id, True, meta)
        return resp

    async def _audit(self, request_type: CcpaRequestType, user_id: str, ok: bool, metadata: dict[str, Any]) -> None:
        await self.audit.emit(privacy_event(_EVENT[request_type], user_id=user_id, action=request_type.value,
                                            ok=ok, requested_by=user_id, metadata=metadata))

    async def _log_start(self, user_id: str, request_type: CcpaRequestType, detail: dict[str, Any]) -> Any:
        async with self.pool.acquire() as conn:
            return await conn.fetchrow(
                "INSERT INTO ccpa_request_log (user_id, request_type, detail) VALUES ($1, $2, $3) RETURNING *",
                user_id, request_type.value, json.dumps(detail),
            )

    async def _log_finish(self, request_id: int, status: CcpaRequestStatus,
                          done: dict[str, Any] | None = None) -> Any:
        """completed_at only for a completed request -- the 45-day clock is answered.
        ``done``: for a partial failure, what had already committed, merged into detail."""
        try:
            async with self.pool.acquire() as conn:
                return await conn.fetchrow(
                    """
                    UPDATE ccpa_request_log SET status = $2,
                        completed_at = CASE WHEN $2 = 'completed' THEN now() END,
                        detail = detail || $3::jsonb
                    WHERE id = $1 RETURNING *
                    """,
                    request_id, status.value, json.dumps(done or {}),
                )
        except Exception as exc:  # noqa: BLE001 -- the request itself is done; a stale log row is logged, not raised
            logger.error("ccpa_request_log id=%s: could not record status %s: %s", request_id, status.value, exc)
            return None


def _record(row: Any) -> CcpaRequestRecord:
    detail = row["detail"]
    return CcpaRequestRecord(
        request_id=row["id"], request_type=row["request_type"], status=row["status"],
        requested_at=row["requested_at"], response_due_by=row["response_due_at"],
        completed_at=row["completed_at"], detail=json.loads(detail) if isinstance(detail, str) else (detail or {}),
    )
