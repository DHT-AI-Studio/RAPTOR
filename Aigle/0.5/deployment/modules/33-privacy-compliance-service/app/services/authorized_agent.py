"""PRIV-X2: CCPA authorized agents (Cal. Code Regs. tit. 11 § 7063).

A signed-in user acting for someone else (the data subject) asks for that
person's erasure or export: they give the subject's email and upload the
authorization the subject signed, as a PDF. Nothing runs until a gdpr-admin
reviews it, within agent_review_business_days (10). On approval the request
is made as if by the subject, recorded with agent_id, and the subject gets
the PRIV-X2 confirmation email -- unless the admin recorded a power of
attorney, which lets the agent act alone.

The answer to the agent is the same whether or not the email matches an
account, so the route can't be used to find out who has one; the admin sees
it and rejects a request that matches none.

The PDF goes to its own SeaweedFS bucket (agent_document_bucket), never the
exports bucket, and is kept with its request as a legal record for
agent_record_retention_days (3 years); purge_expired() deletes both after that.
The DPO is emailed each day the requests past their review deadline
(notify_overdue); an agent is emailed how their request was decided
(notify_agent) -- never the admin's note.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any, Protocol

import aioboto3
import asyncpg
import botocore.exceptions

from app.core.config import settings
from app.models.agent import (
    AgentRequest,
    AgentRequestReview,
    AgentRequestStatus,
)
from app.services.request_confirmation import Sender, _smtp_send

logger = logging.getLogger("privacy_compliance.authorized_agent")

# Applied at start-up (idempotent); 03-database's 012_gdpr_request_verification.sql
# carries the same for existing databases.
AUTHORIZED_AGENT_DDL = """
CREATE TABLE IF NOT EXISTS gdpr_authorized_agent_requests (
    id                UUID         PRIMARY KEY,
    agent_id          VARCHAR(255) NOT NULL,
    subject_email     VARCHAR(320) NOT NULL,
    subject_user_id   VARCHAR(255),
    request_type      VARCHAR(16)  NOT NULL CHECK (request_type IN ('erasure', 'export')),
    status            VARCHAR(16)  NOT NULL DEFAULT 'pending_review'
                      CHECK (status IN ('pending_review', 'approved', 'rejected')),
    document_key      TEXT         NOT NULL,
    document_sha256   CHAR(64)     NOT NULL,
    document_bytes    INTEGER      NOT NULL,
    submitted_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    review_due_at     TIMESTAMPTZ  NOT NULL,
    reviewed_at       TIMESTAMPTZ,
    reviewed_by       VARCHAR(255),
    review_note       TEXT,
    power_of_attorney BOOLEAN      NOT NULL DEFAULT false,
    job_id            UUID
);
CREATE INDEX IF NOT EXISTS idx_gdpr_agent_requests_review
    ON gdpr_authorized_agent_requests (status, review_due_at);
CREATE INDEX IF NOT EXISTS idx_gdpr_agent_requests_agent
    ON gdpr_authorized_agent_requests (agent_id, submitted_at DESC);
CREATE INDEX IF NOT EXISTS idx_gdpr_agent_requests_subject
    ON gdpr_authorized_agent_requests (subject_user_id);
"""

_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s.]+(\.[^@\s.]+)+$")
_PDF_MAGIC = b"%PDF-"


class AgentRequestError(Exception):
    """A request that can't be taken or reviewed -- carries the HTTP status."""

    def __init__(self, status_code: int, detail: str, code: str | None = None) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        # The gateway passes on only an error code, never the text: a gdpr-admin
        # needs to tell one refusal of a review from another.
        self.code = code


class DocumentStore(Protocol):
    async def put(self, key: str, data: bytes) -> None: ...
    async def get(self, key: str) -> bytes: ...
    async def delete(self, key: str) -> None: ...


class S3DocumentStore:
    """The signed authorizations, in their own SeaweedFS bucket."""

    def __init__(self) -> None:
        self.session = aioboto3.Session()
        self.bucket = settings.agent_document_bucket
        self._bucket_ready = False

    def _client(self):
        return self.session.client(
            "s3", endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.aws_access_key, aws_secret_access_key=settings.aws_secret_key,
        )

    async def _ensure_bucket(self, s3: Any) -> None:
        if self._bucket_ready:
            return
        try:
            await s3.head_bucket(Bucket=self.bucket)
        except botocore.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
                raise
            try:
                await s3.create_bucket(Bucket=self.bucket)
            except botocore.exceptions.ClientError as ce:
                if ce.response["Error"]["Code"] not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                    raise
        self._bucket_ready = True

    async def put(self, key: str, data: bytes) -> None:
        async with self._client() as s3:
            await self._ensure_bucket(s3)
            await s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType="application/pdf")

    async def get(self, key: str) -> bytes:
        async with self._client() as s3:
            resp = await s3.get_object(Bucket=self.bucket, Key=key)
            return await resp["Body"].read()

    async def delete(self, key: str) -> None:
        async with self._client() as s3:
            await s3.delete_object(Bucket=self.bucket, Key=key)


def add_business_days(start: datetime, days: int) -> datetime:
    """start plus `days` weekdays (Monday to Friday; public holidays are not counted out)."""
    due, added = start, 0
    while added < days:
        due += timedelta(days=1)
        if due.weekday() < 5:
            added += 1
    return due


def decode_document(document_base64: str) -> bytes:
    """The uploaded PDF: 413 past agent_document_max_bytes, 400 if it isn't one."""
    limit = settings.agent_document_max_bytes
    if len(document_base64) > 4 * ((limit + 2) // 3):
        raise AgentRequestError(413, f"The authorization document must be at most {limit} bytes")
    try:
        data = base64.b64decode(document_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AgentRequestError(400, "The authorization document is not valid base64") from exc
    if len(data) > limit:
        raise AgentRequestError(413, f"The authorization document must be at most {limit} bytes")
    if not data.startswith(_PDF_MAGIC):
        raise AgentRequestError(400, "The authorization document must be a PDF")
    return data


def _own_view(row: Any) -> AgentRequest:
    return AgentRequest(
        request_id=str(row["id"]), request_type=row["request_type"], subject_email=row["subject_email"],
        status=AgentRequestStatus(row["status"]), submitted_at=row["submitted_at"],
        review_due_at=row["review_due_at"], reviewed_at=row["reviewed_at"],
        job_id=str(row["job_id"]) if row["job_id"] else None,
    )


def review_view(row: Any, now: datetime | None = None) -> AgentRequestReview:
    now = now or datetime.now(timezone.utc)
    status = AgentRequestStatus(row["status"])
    return AgentRequestReview(
        **_own_view(row).model_dump(),
        agent_id=row["agent_id"], subject_user_id=row["subject_user_id"],
        subject_found=row["subject_user_id"] is not None,
        document_bytes=row["document_bytes"], document_sha256=row["document_sha256"].strip(),
        reviewed_by=row["reviewed_by"], review_note=row["review_note"],
        power_of_attorney=row["power_of_attorney"],
        overdue=status == AgentRequestStatus.PENDING_REVIEW and row["review_due_at"] < now,
    )


class AuthorizedAgentService:
    def __init__(self, pool: asyncpg.Pool, find_user: Callable[[str], Awaitable[str | None]],
                 documents: DocumentStore, user_email: Callable[[str], Awaitable[str | None]] | None = None,
                 send: Sender = _smtp_send) -> None:
        self.pool = pool
        self.find_user = find_user
        self.documents = documents
        self.user_email = user_email        # the agent's address, for telling them how the review went
        self.send = send

    # ── The agent ──────────────────────────────────────────────────────────

    async def submit(self, agent_id: str, subject_email: str, request_type: str, document: bytes) -> AgentRequest:
        email = subject_email.strip()
        if not _EMAIL.match(email):
            raise AgentRequestError(400, "subject_email is not an email address")
        subject_user_id = await self.find_user(email)       # Keycloak errors propagate (the router: 503)
        if subject_user_id is not None and subject_user_id == agent_id:
            raise AgentRequestError(400, "This is your own account: use POST /gdpr/erasure or POST /gdpr/export")

        request_id = str(uuid.uuid4())
        key = f"{request_id}.pdf"
        now = datetime.now(timezone.utc)
        await self.documents.put(key, document)
        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "INSERT INTO gdpr_authorized_agent_requests (id, agent_id, subject_email, subject_user_id, "
                    "request_type, status, document_key, document_sha256, document_bytes, submitted_at, "
                    "review_due_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11) RETURNING *",
                    request_id, agent_id, email, subject_user_id, request_type,
                    AgentRequestStatus.PENDING_REVIEW.value, key, hashlib.sha256(document).hexdigest(),
                    len(document), now, add_business_days(now, settings.agent_review_business_days),
                )
        except BaseException:
            await self._delete_document(key)               # no row, so nothing would ever delete it
            raise
        logger.info("authorized-agent request id=%s (%s) from agent=%s, subject %s",
                    request_id, request_type, agent_id, "found" if subject_user_id else "NOT found")
        return _own_view(row)

    async def list_own(self, agent_id: str, limit: int = 100) -> list[AgentRequest]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM gdpr_authorized_agent_requests WHERE agent_id = $1 "
                "ORDER BY submitted_at DESC LIMIT $2", agent_id, limit,
            )
        return [_own_view(r) for r in rows]

    async def get_own(self, agent_id: str, request_id: str) -> AgentRequest:
        row = await self._row(request_id)
        if row is None or row["agent_id"] != agent_id:
            raise AgentRequestError(404, "Authorized-agent request not found")
        return _own_view(row)

    # ── The gdpr-admin ─────────────────────────────────────────────────────

    async def list_for_review(self, status: AgentRequestStatus | None, limit: int) -> list[AgentRequestReview]:
        """Waiting requests, the soonest due first; reviewed ones, the latest first."""
        async with self.pool.acquire() as conn:
            if status == AgentRequestStatus.PENDING_REVIEW:
                rows = await conn.fetch(
                    "SELECT * FROM gdpr_authorized_agent_requests WHERE status = $1 "
                    "ORDER BY review_due_at LIMIT $2", status.value, limit,
                )
            elif status is not None:
                rows = await conn.fetch(
                    "SELECT * FROM gdpr_authorized_agent_requests WHERE status = $1 "
                    "ORDER BY reviewed_at DESC LIMIT $2", status.value, limit,
                )
            else:
                rows = await conn.fetch(
                    "SELECT * FROM gdpr_authorized_agent_requests ORDER BY submitted_at DESC LIMIT $1", limit,
                )
        now = datetime.now(timezone.utc)
        return [review_view(r, now) for r in rows]

    async def document(self, request_id: str) -> bytes:
        row = await self._row(request_id)
        if row is None:
            raise AgentRequestError(404, "Authorized-agent request not found")
        return await self.documents.get(row["document_key"])

    async def claim(self, request_id: str, admin_id: str, *, approve: bool, power_of_attorney: bool = False,
                    note: str | None = None) -> Any:
        """Decide a waiting request, once: a second reviewer gets 409. An
        approval is undone with release() if its job can't be started."""
        status = AgentRequestStatus.APPROVED if approve else AgentRequestStatus.REJECTED
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "UPDATE gdpr_authorized_agent_requests SET status = $2, reviewed_at = $3, reviewed_by = $4, "
                "review_note = $5, power_of_attorney = $6 "
                "WHERE id::text = $1 AND status = $7 AND agent_id <> $4 "
                "AND (subject_user_id IS NOT NULL OR $2 <> 'approved') RETURNING *",
                request_id, status.value, datetime.now(timezone.utc), admin_id, note,
                power_of_attorney and approve, AgentRequestStatus.PENDING_REVIEW.value,
            )
        if row is not None:
            logger.info("authorized-agent request id=%s %s by %s", request_id, status.value, admin_id)
            return row
        current = await self._row(request_id)
        if current is None:
            raise AgentRequestError(404, "Authorized-agent request not found")
        if current["status"] != AgentRequestStatus.PENDING_REVIEW.value:
            raise AgentRequestError(409, f"This request was already {current['status']}", "already_reviewed")
        if current["agent_id"] == admin_id:
            raise AgentRequestError(409, "You submitted this request as its agent; another gdpr-admin must review it",
                                    "own_request")
        raise AgentRequestError(409, "No account has this email address: reject the request", "no_matching_account")

    async def release(self, request_id: str) -> None:
        """Back to waiting: the approval's job could not be started."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE gdpr_authorized_agent_requests SET status = $2, reviewed_at = NULL, reviewed_by = NULL, "
                "review_note = NULL, power_of_attorney = false WHERE id::text = $1 AND job_id IS NULL",
                request_id, AgentRequestStatus.PENDING_REVIEW.value,
            )

    async def attach_job(self, request_id: str, job_id: str) -> Any:
        async with self.pool.acquire() as conn:
            return await conn.fetchrow(
                "UPDATE gdpr_authorized_agent_requests SET job_id = $2::uuid WHERE id::text = $1 RETURNING *",
                request_id, job_id,
            )

    async def notify_agent(self, row: Any, job_status: str | None = None) -> bool:
        """Email the agent how their request was decided: approved (and whether
        it now waits for the data subject) or not approved -- never the admin's
        note, which may say whether the email matched an account. The review
        stands either way; a failure is only logged. True when sent."""
        if not settings.smtp_host or self.user_email is None:
            return False
        request_id = str(row["id"])
        try:
            address = await self.user_email(row["agent_id"])
            if not address:
                logger.warning("agent of request id=%s has no email address: not told of the review", request_id)
                return False
            what = "erasure" if row["request_type"] == "erasure" else "data export"
            submitted = f"{row['submitted_at']:%Y-%m-%d}"
            if row["status"] == AgentRequestStatus.APPROVED.value:
                subject = "Your authorized-agent request was approved"
                if job_status == "pending_confirmation":
                    nxt = ("The data subject has been emailed a link to confirm it; nothing is carried out "
                           "until they do.")
                else:
                    nxt = "Follow its progress below."           # running, deferred or already done
                body = f"Your request of {submitted} for a {what} as an authorized agent was approved. {nxt}"
            else:
                subject = "Your authorized-agent request was not approved"
                body = (f"Your request of {submitted} for a {what} as an authorized agent was not approved. "
                        "You can submit a new request with a signed authorization.")
            msg = EmailMessage()
            msg["From"] = settings.smtp_from or settings.smtp_user
            msg["To"] = address
            msg["Subject"] = f"[RAPTOR] {subject}"
            msg.set_content(
                f"{body}\n\nRequest id: {request_id}\nFollow it at "
                f"GET /api/{settings.api_version}/gdpr/authorized-agent/requests/{request_id}\n"
            )
            await self.send(msg)
            return True
        except Exception as exc:  # noqa: BLE001 -- Keycloak lookup and SMTP errors alike; the review already stands
            logger.error("agent of request id=%s not told of the review: %s", request_id, exc)
            return False

    # ── Daily ──────────────────────────────────────────────────────────────

    async def run_daily(self) -> None:
        """The daily job: purge past retention, then remind the DPO of overdue reviews."""
        try:
            await self.purge_expired()
        except Exception as exc:  # noqa: BLE001 -- asyncpg and S3 errors alike; the reminder still goes out
            logger.error("authorized-agent purge failed: %s", exc)
        try:
            await self.notify_overdue()
        except Exception as exc:  # noqa: BLE001 -- asyncpg and SMTP errors alike; logged, tried again tomorrow
            logger.error("authorized-agent overdue reminder failed: %s", exc)

    async def notify_overdue(self) -> int:
        """Every request past its review deadline, emailed to GD_DPO_EMAIL as one
        list (ids, type, due date -- no emails or names). Logged only without
        GD_DPO_EMAIL or GD_SMTP_HOST. Sent again each day while any is overdue."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, request_type, review_due_at FROM gdpr_authorized_agent_requests "
                "WHERE status = $1 AND review_due_at < now() ORDER BY review_due_at",
                AgentRequestStatus.PENDING_REVIEW.value,
            )
        if not rows:
            return 0
        logger.warning("%d authorized-agent request(s) are past their %d-business-day review deadline",
                       len(rows), settings.agent_review_business_days)
        if not settings.dpo_email or not settings.smtp_host:
            logger.warning("GD_DPO_EMAIL/GD_SMTP_HOST not set: the DPO is not emailed about overdue reviews")
            return len(rows)
        now = datetime.now(timezone.utc)
        lines = [f"- {r['id']}  {r['request_type']:<7}  due {r['review_due_at']:%Y-%m-%d}  "
                 f"({(now - r['review_due_at']).days} day(s) overdue)" for r in rows]
        msg = EmailMessage()
        msg["From"] = settings.smtp_from or settings.smtp_user
        msg["To"] = settings.dpo_email
        msg["Subject"] = f"[RAPTOR GDPR] {len(rows)} authorized-agent request(s) past the review deadline"
        msg.set_content(
            f"These CCPA authorized-agent requests were not reviewed within "
            f"{settings.agent_review_business_days} business days:\n\n" + "\n".join(lines) +
            f"\n\nReview them at GET /api/{settings.api_version}/gdpr/admin/authorized-agents\n"
        )
        await self.send(msg)
        return len(rows)

    async def purge_expired(self) -> int:
        """Delete each request past agent_record_retention_days, and its PDF
        first: a PDF whose delete fails is kept, with its row, for the next run."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, document_key FROM gdpr_authorized_agent_requests "
                "WHERE submitted_at < now() - make_interval(days => $1)",
                settings.agent_record_retention_days,
            )
        deleted = 0
        for row in rows:
            if not await self._delete_document(row["document_key"]):
                continue
            async with self.pool.acquire() as conn:
                await conn.execute("DELETE FROM gdpr_authorized_agent_requests WHERE id = $1", row["id"])
            deleted += 1
        if deleted:
            logger.info("%d authorized-agent request(s) past retention deleted with their documents", deleted)
        return deleted

    async def _delete_document(self, key: str) -> bool:
        try:
            await self.documents.delete(key)
            return True
        except Exception as exc:  # noqa: BLE001 -- botocore ClientError / BotoCoreError / OSError alike; logged, retried next run
            logger.error("authorization document %s not deleted: %s", key, exc)
            return False

    async def _row(self, request_id: str) -> Any:
        try:
            uuid.UUID(request_id)
        except ValueError:
            return None
        async with self.pool.acquire() as conn:
            return await conn.fetchrow("SELECT * FROM gdpr_authorized_agent_requests WHERE id::text = $1", request_id)
